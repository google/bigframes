# Copyright 2026 Google LLC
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

from __future__ import annotations

import dataclasses
import logging
import os
import secrets
import shutil
import sys
import tempfile
import threading
import types
from typing import cast

import google.api_core.exceptions
import google.api_core.retry
import requests
from google.cloud import functions_v2, resourcemanager_v3, run_v2

import bigframes.formatting_helpers as bf_formatting
from bigframes.functions import function_template as bff_template
from bigframes.functions import package_requirements
from bigframes.functions import specs as func_specs

logger = logging.getLogger(__name__)

# https://cloud.google.com/sdk/gcloud/reference/functions/deploy#--ingress-settings
_INGRESS_SETTINGS_MAP = types.MappingProxyType(
    {
        "all": functions_v2.ServiceConfig.IngressSettings.ALLOW_ALL,
        "internal-only": functions_v2.ServiceConfig.IngressSettings.ALLOW_INTERNAL_ONLY,
        "internal-and-gclb": functions_v2.ServiceConfig.IngressSettings.ALLOW_INTERNAL_AND_GCLB,
    }
)

# https://cloud.google.com/functions/docs/reference/rest/v2/projects.locations.functions#vpconnectoregresssettings
_VPC_EGRESS_SETTINGS_MAP = types.MappingProxyType(
    {
        "all": functions_v2.ServiceConfig.VpcConnectorEgressSettings.ALL_TRAFFIC,
        "private-ranges-only": functions_v2.ServiceConfig.VpcConnectorEgressSettings.PRIVATE_RANGES_ONLY,
        "unspecified": functions_v2.ServiceConfig.VpcConnectorEgressSettings.VPC_CONNECTOR_EGRESS_SETTINGS_UNSPECIFIED,
    }
)

# Label key used to distinguish client-side retries of our own create_function()
# RPC (b/437124912) from pre-existing Cloud Functions created by another actor.
_DEPLOY_NONCE_LABEL_KEY = "bigframes-deploy-nonce"


def _get_python_runtime_version() -> str:
    """Return the Cloud Run Functions Python runtime string (e.g., ``python311``)."""
    return f"python{sys.version_info.major}{sys.version_info.minor}"


def _has_deploy_nonce(function: functions_v2.Function, deploy_nonce: str) -> bool:
    """Return True if the Cloud Function carries our per-call deploy nonce."""
    return (function.labels or {}).get(_DEPLOY_NONCE_LABEL_KEY) == deploy_nonce


def _parse_project_number(project_name: str) -> str | None:
    """Extract the numeric project number from ``projects/<number>``, or return None."""
    parsed = resourcemanager_v3.ProjectsClient.parse_project_path(project_name)
    project_number = parsed.get("project", "")
    if project_number.isascii() and project_number.isdigit():
        return project_number
    return None


def _generate_cloud_function_code(
    code_def: func_specs.CodeDef,
    directory: str,
    *,
    udf_signature: func_specs.UdfSignature,
) -> str:
    """Generate the cloud function code for a given user defined function."""
    if code_def.package_requirements:
        package_requirements.validate(code_def.package_requirements)
        requirements_txt = os.path.join(directory, "requirements.txt")
        with open(requirements_txt, "w") as f:
            f.write("\n".join(code_def.package_requirements))

    return bff_template.generate_cloud_function_main_code(
        code_def,
        directory,
        udf_signature=udf_signature,
    )


@dataclasses.dataclass(frozen=True)
class DeployedCloudFunction:
    """Resolved runtime identifiers for a deployed Cloud Function v2."""

    uri: str
    cloud_run_service: str

    @classmethod
    def from_cloud_function(
        cls,
        function: functions_v2.Function | None,
        *,
        project_id: str,
        location: str,
        name: str,
    ) -> DeployedCloudFunction:
        """Extract URI and Cloud Run service path from a Cloud Function proto."""
        default_service = run_v2.ServicesClient.service_path(project_id, location, name)
        if function is None or function.service_config is None:
            return cls(uri="", cloud_run_service=default_service)

        return cls(
            uri=function.service_config.uri or "",
            cloud_run_service=function.service_config.service or default_service,
        )


class CloudFunctionClient:
    """Client for deploying, looking up, validating, and deleting Cloud Functions v2."""

    def __init__(
        self,
        gcp_project_id: str,
        cf_location: str,
        cloud_functions_client: functions_v2.FunctionServiceClient,
        cloud_resource_manager_client: resourcemanager_v3.ProjectsClient | None = None,
    ) -> None:
        self._gcp_project_id = gcp_project_id
        self._cf_location = cf_location
        self._cloud_functions_client = cloud_functions_client
        self._cloud_resource_manager_client = cloud_resource_manager_client
        self._project_number_lock = threading.Lock()
        self._gcp_project_number: str | None = None

    def get_cloud_function_fully_qualified_parent(self) -> str:
        """Get the fully qualified parent for a cloud function."""
        return self._cloud_functions_client.common_location_path(
            self._gcp_project_id, self._cf_location
        )

    def get_cloud_function_fully_qualified_name(self, name: str) -> str:
        """Get the fully qualified name for a cloud function."""
        return self._cloud_functions_client.function_path(
            self._gcp_project_id, self._cf_location, name
        )

    def _canonical_cloud_build_service_account(
        self, cloud_build_service_account: str
    ) -> str:
        return (
            cloud_build_service_account
            if "/" in cloud_build_service_account
            else f"projects/{self._gcp_project_id}/serviceAccounts/{cloud_build_service_account}"
        )

    def _matches_build_config(
        self,
        existing_config: functions_v2.BuildConfig,
        requested_config: func_specs.CloudRunFunctionConfig,
    ) -> bool:
        """Verify runtime and build-time fields on an existing BuildConfig."""
        if existing_config.runtime != _get_python_runtime_version():
            return False
        if requested_config.docker_repository is not None:
            if existing_config.docker_repository != requested_config.docker_repository:
                return False
        # Only verify the Cloud Build SA when explicitly requested. Unlike the
        # runtime SA, Cloud Build's server-side default is only used at build
        # time rather than during function execution.
        if requested_config.cloud_build_service_account is not None:
            expected_build_sa = self._canonical_cloud_build_service_account(
                requested_config.cloud_build_service_account
            )
            if existing_config.service_account != expected_build_sa:
                return False
        return True

    def _request_project_number(self) -> str:
        """Query Cloud Resource Manager for the numeric project number."""
        if self._cloud_resource_manager_client is None:
            raise bf_formatting.create_exception_with_feedback_link(
                RuntimeError,
                f"Failed to fetch project number for project '{self._gcp_project_id}' "
                "to verify the default Compute Engine service account on an existing "
                "Cloud Function: Cloud Resource Manager client is not configured. "
                "Specify an explicit cloud_function_service_account email or pass "
                "reuse=False to deploy a new Cloud Function.",
            )

        project_path = resourcemanager_v3.ProjectsClient.project_path(
            self._gcp_project_id
        )
        try:
            project = self._cloud_resource_manager_client.get_project(name=project_path)
        except Exception as exc:
            raise bf_formatting.create_exception_with_feedback_link(
                RuntimeError,
                f"Failed to fetch project number for project '{self._gcp_project_id}' "
                "to verify that the existing Cloud Function uses the project's default "
                "Compute Engine service account. "
                "Ensure the Cloud Resource Manager API "
                "(cloudresourcemanager.googleapis.com) is enabled and you have the "
                "'resourcemanager.projects.get' IAM permission, or specify an explicit "
                "cloud_function_service_account email or pass reuse=False. "
                f"Original error: {exc}",
            ) from exc

        project_number = _parse_project_number(project.name)
        if project_number is None:
            raise bf_formatting.create_exception_with_feedback_link(
                RuntimeError,
                f"Failed to parse project number from Cloud Resource Manager response "
                f"name {project.name!r} for project '{self._gcp_project_id}' while "
                "verifying the default Compute Engine service account. "
                "Specify an explicit cloud_function_service_account email or pass "
                "reuse=False.",
            )
        return project_number

    def _get_project_number(self) -> str:
        """Fetch and cache the numeric GCP project number for ``self._gcp_project_id``."""
        with self._project_number_lock:
            if self._gcp_project_number is None:
                self._gcp_project_number = self._request_project_number()
            return self._gcp_project_number

    def _matches_service_config(
        self,
        existing_config: functions_v2.ServiceConfig,
        requested_config: func_specs.CloudRunFunctionConfig,
    ) -> bool:
        """Verify security-critical runtime fields on an existing ServiceConfig."""
        expected_ingress = _INGRESS_SETTINGS_MAP.get(requested_config.ingress_settings)
        if (
            expected_ingress is None
            or existing_config.ingress_settings != expected_ingress
        ):
            return False

        if requested_config.vpc_connector is not None:
            if existing_config.vpc_connector != requested_config.vpc_connector:
                return False
            expected_egress = _VPC_EGRESS_SETTINGS_MAP.get(
                requested_config.vpc_connector_egress_settings
            )
            if (
                expected_egress is None
                or existing_config.vpc_connector_egress_settings != expected_egress
            ):
                return False
        elif existing_config.vpc_connector:
            return False

        if requested_config.cloud_run_service_account is not None:
            if (
                existing_config.service_account_email
                != requested_config.cloud_run_service_account
            ):
                return False
        elif existing_config.service_account_email:
            # The user uses "default" for cloud_run_service_account, but the
            # existing function's service account email is not empty. Therefore,
            # we fetch the project number to deduce the default service account
            # email and validate.
            expected_sa = (
                f"{self._get_project_number()}-compute@developer.gserviceaccount.com"
            )
            if existing_config.service_account_email != expected_sa:
                return False

        return True

    def _matches_cloud_function_config(
        self,
        existing_function: functions_v2.Function,
        requested_config: func_specs.CloudRunFunctionConfig,
    ) -> bool:
        """Verify security-critical and runtime fields on an existing Cloud Function."""
        if (
            existing_function.service_config is None
            or existing_function.build_config is None
        ):
            return False
        if (existing_function.kms_key_name or None) != (
            requested_config.kms_key_name or None
        ):
            return False
        return self._matches_build_config(
            existing_function.build_config, requested_config
        ) and self._matches_service_config(
            existing_function.service_config, requested_config
        )

    def get_cloud_function(self, name: str) -> functions_v2.Function | None:
        """Fetch a Cloud Function resource if it exists, otherwise return None."""
        fully_qualified_name = self.get_cloud_function_fully_qualified_name(name)
        try:
            return self._cloud_functions_client.get_function(name=fully_qualified_name)
        except google.api_core.exceptions.NotFound:
            return None

    @google.api_core.retry.Retry(
        predicate=google.api_core.retry.if_exception_type(ValueError),
        initial=1.0,
        maximum=10.0,
        multiplier=2.0,
        deadline=300.0,  # Wait up to 5 minutes for propagation
    )
    def _get_deployed_cloud_function_with_retry(
        self, name: str
    ) -> DeployedCloudFunction:
        deployed = DeployedCloudFunction.from_cloud_function(
            self.get_cloud_function(name),
            project_id=self._gcp_project_id,
            location=self._cf_location,
            name=name,
        )
        if not deployed.uri:
            # Raising ValueError triggers the retry predicate
            raise ValueError(f"Endpoint for {name} not yet available.")
        return deployed

    def _validate_reusable_cloud_function(
        self,
        name: str,
        existing: functions_v2.Function,
        expected_config: func_specs.CloudRunFunctionConfig,
    ) -> None:
        """Raise ValueError if an existing Cloud Function is not safe to reuse."""
        if not self._matches_cloud_function_config(existing, expected_config):
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                f"Existing cloud function '{name}' does not match the "
                "requested configuration. Pass reuse=False to deploy a new "
                "cloud function.",
            )

    def find_reusable_cloud_function(
        self,
        name: str,
        expected_config: func_specs.CloudRunFunctionConfig,
    ) -> DeployedCloudFunction | None:
        """Return runtime info for an existing reusable Cloud Function, or None.

        Verifies that the existing Cloud Function matches security-critical
        configuration before reusing it, and waits for URL propagation if the
        function exists with an empty URI.
        """
        # Validate requested service_config eagerly before issuing a get_function RPC.
        self._build_cloud_function_service_config(expected_config)
        existing = self.get_cloud_function(name)
        if existing is None:
            return None

        self._validate_reusable_cloud_function(name, existing, expected_config)
        deployed = DeployedCloudFunction.from_cloud_function(
            existing,
            project_id=self._gcp_project_id,
            location=self._cf_location,
            name=name,
        )
        if not deployed.uri:
            return self._get_deployed_cloud_function_with_retry(name)
        return deployed

    def _upload_cloud_function_source(
        self, config: func_specs.CloudRunFunctionConfig
    ) -> tuple[str, functions_v2.StorageSource]:
        """Generate, zip, and upload Cloud Function source code to GCS."""
        with tempfile.TemporaryDirectory() as scratch_dir:
            # Keep the generated sources in a subdirectory so the archive can be
            # written inside the 0700 TemporaryDirectory. shutil.make_archive
            # appends ".zip" to base_name, so archiving `directory` into itself
            # would leave a world-readable copy of the (pickled) user code as a
            # sibling of the temp dir that also survives the cleanup.
            directory = os.path.join(scratch_dir, "src")
            os.mkdir(directory)
            entry_point = _generate_cloud_function_code(
                config.code,
                directory,
                udf_signature=config.signature,
            )
            archive_path = shutil.make_archive(
                os.path.join(scratch_dir, "source"), "zip", directory
            )

            upload_url_request = functions_v2.GenerateUploadUrlRequest(
                kms_key_name=config.kms_key_name
            )
            upload_url_request.parent = self.get_cloud_function_fully_qualified_parent()
            upload_url_response = self._cloud_functions_client.generate_upload_url(
                request=upload_url_request
            )

            with open(archive_path, "rb") as f:
                response = requests.put(
                    upload_url_response.upload_url,
                    data=f,
                    headers={"content-type": "application/zip"},
                    # (connect, read) socket timeout in seconds; 60s matches
                    # google-cloud-storage's default per-read wait.
                    timeout=(10, 60),
                )
                if response.status_code != 200:
                    raise bf_formatting.create_exception_with_feedback_link(
                        RuntimeError,
                        f"Failed to upload user code. code={response.status_code}, reason={response.reason}, text={response.text}",
                    )

        return entry_point, upload_url_response.storage_source

    def _build_cloud_function_build_config(
        self,
        config: func_specs.CloudRunFunctionConfig,
        *,
        entry_point: str,
        storage_source: functions_v2.StorageSource,
    ) -> functions_v2.BuildConfig:
        """Build the Cloud Functions v2 BuildConfig proto."""
        # We are creating cloud function source code from the currently running
        # python version. Use the same version to deploy. This is necessary
        # because cloudpickle serialization done in one python version and
        # deserialization done in another python version doesn't work.
        # TODO(shobs): Figure out how to achieve version compatibility, specially
        # when pickle (internally used by cloudpickle) guarantees that:
        # https://docs.python.org/3/library/pickle.html#:~:text=The%20pickle%20serialization%20format%20is,unique%20breaking%20change%20language%20boundary.
        build_config = functions_v2.BuildConfig()
        build_config.runtime = _get_python_runtime_version()
        build_config.entry_point = entry_point
        build_config.source = functions_v2.Source()
        build_config.source.storage_source = functions_v2.StorageSource()
        build_config.source.storage_source.bucket = storage_source.bucket
        build_config.source.storage_source.object_ = storage_source.object_
        if config.docker_repository is not None:
            build_config.docker_repository = config.docker_repository
        if config.cloud_build_service_account is not None:
            build_config.service_account = self._canonical_cloud_build_service_account(
                config.cloud_build_service_account
            )
        return build_config

    def _build_cloud_function_service_config(
        self, config: func_specs.CloudRunFunctionConfig
    ) -> functions_v2.ServiceConfig:
        """Build and validate the Cloud Functions v2 ServiceConfig proto."""
        service_config = functions_v2.ServiceConfig()
        if config.memory_mib is not None:
            service_config.available_memory = f"{config.memory_mib}Mi"
        if config.cpus is not None:
            service_config.available_cpu = str(config.cpus)
        if config.timeout_seconds is not None:
            if config.timeout_seconds > 1200:
                raise bf_formatting.create_exception_with_feedback_link(
                    ValueError,
                    "BigQuery remote function can wait only up to 20 minutes"
                    ", see for more details "
                    "https://cloud.google.com/bigquery/quotas#remote_function_limits.",
                )
            service_config.timeout_seconds = config.timeout_seconds
        if config.max_instance_count is not None:
            service_config.max_instance_count = config.max_instance_count
        if config.vpc_connector is not None:
            service_config.vpc_connector = config.vpc_connector
            egress_setting = config.vpc_connector_egress_settings
            if egress_setting not in _VPC_EGRESS_SETTINGS_MAP:
                raise bf_formatting.create_exception_with_feedback_link(
                    ValueError,
                    f"'{egress_setting}' is not one of the supported vpc egress settings values: {list(_VPC_EGRESS_SETTINGS_MAP)}",
                )
            service_config.vpc_connector_egress_settings = cast(
                functions_v2.ServiceConfig.VpcConnectorEgressSettings,
                _VPC_EGRESS_SETTINGS_MAP[egress_setting],
            )
        if config.cloud_run_service_account:
            service_config.service_account_email = config.cloud_run_service_account
        if config.concurrency:
            service_config.max_instance_request_concurrency = config.concurrency

        # Functions framework use environment variables to pass config to gunicorn
        # See https://github.com/GoogleCloudPlatform/functions-framework-python/issues/241
        # Code: https://github.com/GoogleCloudPlatform/functions-framework-python/blob/v3.10.1/src/functions_framework/_http/gunicorn.py#L37-L43
        env_vars = {}
        if config.workers:
            env_vars["WORKERS"] = str(config.workers)
        if config.threads:
            env_vars["THREADS"] = str(config.threads)
        if env_vars:
            service_config.environment_variables = env_vars

        if config.ingress_settings not in _INGRESS_SETTINGS_MAP:
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                f"'{config.ingress_settings}' not one of the supported ingress settings values: {list(_INGRESS_SETTINGS_MAP)}",
            )
        service_config.ingress_settings = cast(
            functions_v2.ServiceConfig.IngressSettings,
            _INGRESS_SETTINGS_MAP[config.ingress_settings],
        )
        return service_config

    def _build_create_function_request(
        self,
        name: str,
        config: func_specs.CloudRunFunctionConfig,
        *,
        build_config: functions_v2.BuildConfig,
        service_config: functions_v2.ServiceConfig,
        deploy_nonce: str,
    ) -> functions_v2.CreateFunctionRequest:
        """Assemble a Cloud Functions v2 CreateFunctionRequest."""
        function = functions_v2.Function()
        function.name = self.get_cloud_function_fully_qualified_name(name)
        function.build_config = build_config
        function.service_config = service_config
        if config.kms_key_name:
            function.kms_key_name = config.kms_key_name
        function.labels = {_DEPLOY_NONCE_LABEL_KEY: deploy_nonce}

        request = functions_v2.CreateFunctionRequest()
        request.parent = self.get_cloud_function_fully_qualified_parent()
        request.function_id = name
        request.function = function
        return request

    def _resolve_existing_cloud_function(
        self,
        name: str,
        config: func_specs.CloudRunFunctionConfig,
        *,
        deploy_nonce: str,
        maybe_reuse: bool,
    ) -> DeployedCloudFunction | None:
        """Return deployed function info (URI may be empty if propagating) if reusable, else None."""
        existing = self.get_cloud_function(name)
        if existing is None:
            return None

        if _has_deploy_nonce(existing, deploy_nonce) or (
            maybe_reuse and self._matches_cloud_function_config(existing, config)
        ):
            # b/437124912: Client retry after attempt #1 succeeded, or concurrent
            # reuse=True deployment with matching config.
            return DeployedCloudFunction.from_cloud_function(
                existing,
                project_id=self._gcp_project_id,
                location=self._cf_location,
                name=name,
            )
        return None

    def _deploy_cloud_function(
        self,
        name: str,
        func_def: func_specs.CloudRunFunctionConfig,
        request: functions_v2.CreateFunctionRequest,
        *,
        deploy_nonce: str,
        maybe_reuse: bool,
    ) -> DeployedCloudFunction:
        """Create the Cloud Function or adopt an eligible existing one on conflict."""
        try:
            operation = self._cloud_functions_client.create_function(request=request)
            # operation.result() returns the Function object upon completion
            function_obj = operation.result()
            return DeployedCloudFunction.from_cloud_function(
                function_obj,
                project_id=self._gcp_project_id,
                location=self._cf_location,
                name=name,
            )
        except google.api_core.exceptions.AlreadyExists:
            resolved = self._resolve_existing_cloud_function(
                name,
                func_def,
                deploy_nonce=deploy_nonce,
                maybe_reuse=maybe_reuse,
            )
            if resolved is None:
                raise
            return resolved

    def _wait_for_cloud_function_uri(
        self, name: str, deployed: DeployedCloudFunction
    ) -> DeployedCloudFunction:
        """Return ``deployed`` once its HTTP URI has propagated."""
        if deployed.uri:
            return deployed
        try:
            return self._get_deployed_cloud_function_with_retry(name)
        except Exception as e:
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError, f"Couldn't fetch the http endpoint: {e}"
            )

    def create_cloud_function(
        self,
        name: str,
        func_def: func_specs.CloudRunFunctionConfig,
        *,
        maybe_reuse: bool = False,
    ) -> DeployedCloudFunction:
        """Create a cloud function from the given user defined function."""
        # Validate and build service_config before uploading source to GCS so
        # invalid settings fail fast.
        service_config = self._build_cloud_function_service_config(func_def)
        entry_point, storage_source = self._upload_cloud_function_source(func_def)
        build_config = self._build_cloud_function_build_config(
            func_def,
            entry_point=entry_point,
            storage_source=storage_source,
        )

        # Tag this creation attempt with a per-call nonce so that if
        # create_function() retries after succeeding on the server
        # (b/437124912), we can verify the AlreadyExists resource is ours
        # rather than a pre-existing function created by another actor.
        deploy_nonce = secrets.token_hex(16)
        create_function_request = self._build_create_function_request(
            name,
            func_def,
            build_config=build_config,
            service_config=service_config,
            deploy_nonce=deploy_nonce,
        )
        deployed = self._deploy_cloud_function(
            name,
            func_def,
            create_function_request,
            deploy_nonce=deploy_nonce,
            maybe_reuse=maybe_reuse,
        )
        deployed = self._wait_for_cloud_function_uri(name, deployed)

        logger.info(
            f"Successfully created cloud function {name} with uri ({deployed.uri})"
        )
        return deployed

    def delete_cloud_function(self, cloud_function_name: str) -> None:
        try:
            self._cloud_functions_client.delete_function(
                name=self.get_cloud_function_fully_qualified_name(cloud_function_name)
            )
        except google.api_core.exceptions.NotFound:
            # The cloud function may have already been deleted.
            pass
