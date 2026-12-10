# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BigQuery DataFrame clients to interact with other cloud resources"""

from __future__ import annotations

import logging
import textwrap
import time
from typing import Any, cast

import google.api_core.exceptions
import google.api_core.retry
from google.cloud import bigquery_connection_v1, resourcemanager_v3, run_v2
from google.iam.v1 import policy_pb2

logger = logging.getLogger(__name__)


def get_canonical_bq_connection_id(
    connection_id: str, default_project: str, default_location: str
) -> str:
    """
    Retrieve the full connection id of the form
    <PROJECT_NUMBER/PROJECT_ID>.<LOCATION>.<CONNECTION_ID>.
    Use default project, location or connection_id when any of them are missing.
    """

    if "/" in connection_id:
        fields = connection_id.split("/")
        if (
            len(fields) == 6
            and fields[0] == "projects"
            and fields[2] == "locations"
            and fields[4] == "connections"
        ):
            return ".".join((fields[1], fields[3], fields[5]))
    else:
        if connection_id.count(".") == 2:
            return connection_id

        if connection_id.count(".") == 1:
            return f"{default_project}.{connection_id}"

        if connection_id.count(".") == 0:
            return f"{default_project}.{default_location}.{connection_id}"

    raise ValueError(
        textwrap.dedent(
            f"""
        Invalid connection id format: {connection_id}.
        Only the following formats are supported:
            <project-id>.<location>.<connection-id>,
            <location>.<connection-id>,
            <connection-id>,
            projects/<project-id>/locations/<location>/connections/<connection-id>
        """
        ).strip()
    )


def _normalize_iam_role(iam_role: str) -> str:
    """Return a canonical IAM role name prefixed with ``roles/``."""
    return iam_role if iam_role.startswith("roles/") else f"roles/{iam_role}"


def _has_policy_binding(
    policy: policy_pb2.Policy,
    role: str,
    member: str,
    *,
    unconditional_only: bool = False,
) -> bool:
    """Return True if ``policy`` already binds ``role`` to ``member``."""
    for binding in policy.bindings:
        if binding.role != role or member not in binding.members:
            continue
        if unconditional_only and binding.HasField("condition"):
            continue
        return True
    return False


def _add_member_to_policy(policy: policy_pb2.Policy, role: str, member: str) -> None:
    """Add ``member`` to an unconditional binding for ``role`` in ``policy``.

    Never mutates conditional bindings and ensures ``policy.version >= 3``
    whenever conditional bindings are present.
    """
    unconditional_binding = next(
        (
            binding
            for binding in policy.bindings
            if binding.role == role and not binding.HasField("condition")
        ),
        None,
    )
    if unconditional_binding is not None:
        unconditional_binding.members.append(member)
    else:
        policy.bindings.append(policy_pb2.Binding(role=role, members=[member]))

    if policy.version < 3 and any(
        binding.HasField("condition") for binding in policy.bindings
    ):
        policy.version = 3


class BqConnectionManager:
    """Manager to handle operations with BQ connections."""

    # Wait time (in seconds) for an IAM binding to take effect after creation
    _IAM_WAIT_SECONDS = 120

    def __init__(
        self,
        bq_connection_client: bigquery_connection_v1.ConnectionServiceClient,
        cloud_resource_manager_client: resourcemanager_v3.ProjectsClient,
        cloud_run_client: run_v2.ServicesClient | None = None,
    ) -> None:
        self._bq_connection_client = bq_connection_client
        self._cloud_resource_manager_client = cloud_resource_manager_client
        self._cloud_run_client = cloud_run_client

    def create_bq_connection(
        self,
        project_id: str,
        location: str,
        connection_id: str,
        iam_role: str | None = None,
    ) -> str:
        """Create the BQ connection if not exist. In addition, try to add the IAM role to the connection to ensure required permissions.

        Args:
            project_id:
                ID of the project.
            location:
                Location of the connection.
            connection_id:
                ID of the connection.
            iam_role:
                str of the IAM role that the service account of the created connection needs to acquire. E.g. 'aiplatform.user'

        Returns:
            Service account ID associated with the BigQuery connection.
        """
        # If the intended connection does not exist then create it
        service_account_id = self._get_service_account_if_connection_exists(
            project_id, location, connection_id
        )
        if service_account_id:
            logger.info(
                f"BQ connection {project_id}.{location}.{connection_id} already exists"
            )
        else:
            connection_name, service_account_id = self._create_bq_connection(
                project_id, location, connection_id
            )
            logger.info(
                f"Created BQ connection {connection_name} with service account id: {service_account_id}"
            )
        service_account_id = cast(str, service_account_id)

        # Ensure project-level IAM role on the BQ connection if requested
        if iam_role:
            try:
                self._ensure_iam_binding(project_id, service_account_id, iam_role)
            except google.api_core.exceptions.PermissionDenied as ex:
                ex.message = f"Failed ensuring IAM binding (role={iam_role}, service-account={service_account_id}). {ex.message}"
                raise

        return service_account_id

    def ensure_cloud_run_invoker(
        self,
        cloud_run_service: str,
        service_account_id: str,
    ) -> None:
        """Ensure the connection service account has roles/run.invoker on a specific Cloud Run service.

        https://cloud.google.com/bigquery/docs/reference/standard-sql/remote-functions#grant_permission_on_function
        """
        if self._cloud_run_client is None:
            raise RuntimeError(
                "Cloud Run client is not configured on BqConnectionManager."
            )
        try:
            self._ensure_resource_iam_binding(
                iam_client=self._cloud_run_client,
                resource=cloud_run_service,
                service_account_id=service_account_id,
                iam_role="run.invoker",
            )
        except google.api_core.exceptions.PermissionDenied as ex:
            project_resource = self._find_inherited_project_run_invoker(
                cloud_run_service, service_account_id
            )
            if project_resource is not None:
                logger.info(
                    "Unable to set service-level IAM on %s (%s), but "
                    "service account %s already has roles/run.invoker on %s.",
                    cloud_run_service,
                    ex.message,
                    service_account_id,
                    project_resource,
                )
                return

            ex.message = (
                "Failed ensuring IAM binding "
                f"(role=run.invoker, resource={cloud_run_service}, "
                f"service-account={service_account_id}). {ex.message}"
            )
            raise

    def _find_inherited_project_run_invoker(
        self,
        cloud_run_service: str,
        service_account_id: str,
    ) -> str | None:
        """Check (read-only) whether the owning project already grants roles/run.invoker.

        Supports backward compatibility when the caller cannot modify
        service-level IAM (e.g., only has roles/cloudfunctions.developer).
        BigFrames never grants roles/run.invoker at the project level.
        """
        parsed_service = run_v2.ServicesClient.parse_service_path(cloud_run_service)
        project_id = parsed_service.get("project")
        if not project_id:
            return None

        project_resource = f"projects/{project_id}"
        try:
            if self._has_unconditional_iam_binding(
                iam_client=self._cloud_resource_manager_client,
                resource=project_resource,
                service_account_id=service_account_id,
                iam_role="run.invoker",
            ):
                return project_resource
        except google.api_core.exceptions.GoogleAPIError:
            pass
        return None

    def _has_unconditional_iam_binding(
        self,
        iam_client: Any,
        resource: str,
        service_account_id: str,
        iam_role: str,
    ) -> bool:
        """Check (read-only) whether a resource policy unconditionally binds iam_role to service_account_id."""
        service_account = f"serviceAccount:{service_account_id}"
        role = _normalize_iam_role(iam_role)
        request: dict[str, Any] = {
            "resource": resource,
            "options": {"requested_policy_version": 3},
        }  # Use a dictionary to avoid problematic google.iam namespace package.
        policy = iam_client.get_iam_policy(request=request)
        return _has_policy_binding(
            policy,
            role,
            service_account,
            unconditional_only=True,
        )

    def _ensure_iam_binding(
        self, project_id: str, service_account_id: str, iam_role: str
    ) -> None:
        """Ensure necessary project-level IAM role is configured on a service account."""
        self._ensure_resource_iam_binding(
            iam_client=self._cloud_resource_manager_client,
            resource=f"projects/{project_id}",
            service_account_id=service_account_id,
            iam_role=iam_role,
        )

    # Introduce retries to accommodate transient errors like:
    # (1) Etag mismatch,
    #     which can be caused by concurrent operation on the same resource, and
    #     manifests with message like:
    #     google.api_core.exceptions.Aborted: 409 There were concurrent policy
    #     changes. Please retry the whole read-modify-write with exponential
    #     backoff. The request's ETag '\007\006\003,\264\304\337\272' did not
    #     match the current policy's ETag '\007\006\003,\3750&\363'.
    # (2) Connection creation,
    #     for which sometimes it takes a bit for its service account to reflect
    #     across APIs (e.g. b/397662004, b/386838767), before which, an attempt
    #     to set an IAM policy for the service account may throw an error like:
    #     google.api_core.exceptions.InvalidArgument: 400 Service account
    #     bqcx-*@gcp-sa-bigquery-condel.iam.gserviceaccount.com does not exist.
    @google.api_core.retry.Retry(
        predicate=google.api_core.retry.if_exception_type(
            google.api_core.exceptions.Aborted,
            google.api_core.exceptions.InvalidArgument,
        ),
        initial=10,
        maximum=20,
        multiplier=2,
        timeout=60,
    )
    def _ensure_resource_iam_binding(
        self,
        iam_client: Any,
        resource: str,
        service_account_id: str,
        iam_role: str,
    ) -> None:
        """Ensure necessary IAM role is configured on a resource for a service account."""
        service_account = f"serviceAccount:{service_account_id}"
        role = _normalize_iam_role(iam_role)
        request: dict[str, Any] = {
            "resource": resource,
            "options": {"requested_policy_version": 3},
        }  # Use a dictionary to avoid problematic google.iam namespace package.
        policy = iam_client.get_iam_policy(request=request)

        if _has_policy_binding(policy, role, service_account):
            return

        _add_member_to_policy(policy, role, service_account)
        set_request: dict[str, Any] = {
            "resource": resource,
            "policy": policy,
        }  # Use a dictionary to avoid problematic google.iam namespace package.
        iam_client.set_iam_policy(request=set_request)

        # We would wait for the IAM policy change to take effect
        # https://cloud.google.com/iam/docs/access-change-propagation
        logger.info(
            f"Waiting {self._IAM_WAIT_SECONDS} seconds for IAM to take effect.."
        )
        time.sleep(self._IAM_WAIT_SECONDS)

    def _create_bq_connection(self, project_id: str, location: str, connection_id: str):
        """Create the BigQuery Connection and returns corresponding service account id."""
        client = self._bq_connection_client
        connection = bigquery_connection_v1.Connection(
            cloud_resource=bigquery_connection_v1.CloudResourceProperties()
        )
        request = bigquery_connection_v1.CreateConnectionRequest(
            parent=client.common_location_path(project_id, location),
            connection_id=connection_id,
            connection=connection,
        )
        connection = client.create_connection(request)
        return connection.name, connection.cloud_resource.service_account_id

    def _get_service_account_if_connection_exists(
        self, project_id: str, location: str, connection_id: str
    ) -> str | None:
        """Check if the BigQuery Connection exists."""
        client = self._bq_connection_client
        request = bigquery_connection_v1.GetConnectionRequest(
            name=client.connection_path(project_id, location, connection_id)
        )

        service_account = None
        try:
            service_account = client.get_connection(
                request=request
            ).cloud_resource.service_account_id
        except google.api_core.exceptions.NotFound:
            pass

        return service_account
