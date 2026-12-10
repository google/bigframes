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

from unittest import mock

import google.api_core.exceptions
import pytest
from google.cloud import bigquery_connection_v1, resourcemanager_v3, run_v2
from google.iam.v1 import policy_pb2

from bigframes import clients


def test_get_canonical_bq_connection_id_connection_id_only():
    connection_id = clients.get_canonical_bq_connection_id(
        "connection-id", default_project="default-project", default_location="us"
    )
    assert connection_id == "default-project.us.connection-id"


def test_get_canonical_bq_connection_id_location_and_connection_id():
    connection_id = clients.get_canonical_bq_connection_id(
        "eu.connection-id", default_project="default-project", default_location="us"
    )
    assert connection_id == "default-project.eu.connection-id"


def test_get_canonical_bq_connection_id_already_canonical():
    connection_id = clients.get_canonical_bq_connection_id(
        "my-project.eu.connection-id",
        default_project="default-project",
        default_location="us",
    )
    assert connection_id == "my-project.eu.connection-id"


def test_get_canonical_bq_connection_id_invalid():
    with pytest.raises(ValueError, match="Invalid connection id format"):
        clients.get_canonical_bq_connection_id(
            "my-project.eu.connection-id.extra_field",
            default_project="default-project",
            default_location="us",
        )


def test_get_canonical_bq_connection_id_valid_path():
    connection_id = clients.get_canonical_bq_connection_id(
        "projects/project_id/locations/northamerica-northeast1/connections/connection-id",
        default_project="default-project",
        default_location="us",
    )
    assert connection_id == "project_id.northamerica-northeast1.connection-id"


def test_get_canonical_bq_connection_id_invalid_path():
    with pytest.raises(ValueError, match="Invalid connection id format"):
        clients.get_canonical_bq_connection_id(
            "/projects/project_id/locations/northamerica-northeast1/connections/connection-id",
            default_project="default-project",
            default_location="us",
        )


def test_ensure_iam_binding():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=1,
        etag=b"etag-1",
        bindings=[
            policy_pb2.Binding(
                role="roles/test.role1", members=["serviceAccount:serviceAccount1"]
            )
        ],
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0  # no need to wait in test

    bq_connection_manager._ensure_iam_binding(
        "test-project", "serviceAccount2", "roles/test.role2"
    )

    resource_manager_client.get_iam_policy.assert_called_once_with(
        request={
            "resource": "projects/test-project",
            "options": {"requested_policy_version": 3},
        }
    )
    resource_manager_client.set_iam_policy.assert_called_once()
    set_request = resource_manager_client.set_iam_policy.call_args.kwargs["request"]
    assert set_request["resource"] == "projects/test-project"
    assert set_request["policy"].version == 1
    assert set_request["policy"].etag == b"etag-1"
    assert any(
        b.role == "roles/test.role2" and "serviceAccount:serviceAccount2" in b.members
        for b in set_request["policy"].bindings
    )


def test_ensure_iam_binding_preserves_v3_conditional_bindings():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    cond_other_role = {
        "title": "bucket-only",
        "description": "Restrict to one bucket",
        "expression": 'resource.name.startsWith("projects/_/buckets/my-bucket")',
    }
    cond_same_role = {
        "title": "temp-access",
        "expression": 'request.time < timestamp("2027-01-01T00:00:00Z")',
    }
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3,
        etag=b"etag-v3",
        bindings=[
            policy_pb2.Binding(
                role="roles/storage.objectViewer",
                members=["user:alice@example.com"],
                condition=cond_other_role,
            ),
            policy_pb2.Binding(
                role="roles/aiplatform.user",
                members=["user:bob@example.com"],
                condition=cond_same_role,
            ),
        ],
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0

    bq_connection_manager._ensure_iam_binding(
        "test-project", "conn-sa@gcp-sa.iam.gserviceaccount.com", "aiplatform.user"
    )

    resource_manager_client.get_iam_policy.assert_called_once_with(
        request={
            "resource": "projects/test-project",
            "options": {"requested_policy_version": 3},
        }
    )
    resource_manager_client.set_iam_policy.assert_called_once()
    updated_policy = resource_manager_client.set_iam_policy.call_args.kwargs["request"][
        "policy"
    ]
    assert updated_policy.version == 3
    assert updated_policy.etag == b"etag-v3"
    assert len(updated_policy.bindings) == 3
    assert updated_policy.bindings[0].condition.title == cond_other_role["title"]
    assert (
        updated_policy.bindings[0].condition.expression == cond_other_role["expression"]
    )
    assert list(updated_policy.bindings[1].members) == ["user:bob@example.com"]
    assert updated_policy.bindings[1].condition.title == cond_same_role["title"]
    assert (
        updated_policy.bindings[1].condition.expression == cond_same_role["expression"]
    )
    assert updated_policy.bindings[2].role == "roles/aiplatform.user"
    assert list(updated_policy.bindings[2].members) == [
        "serviceAccount:conn-sa@gcp-sa.iam.gserviceaccount.com"
    ]
    assert not updated_policy.bindings[2].HasField("condition")


def test_ensure_iam_binding_upgrades_version_if_conditions_present():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=1,
        bindings=[
            policy_pb2.Binding(
                role="roles/viewer",
                members=["user:alice@example.com"],
                condition={"title": "t", "expression": "true"},
            )
        ],
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0

    bq_connection_manager._ensure_iam_binding(
        "test-project", "conn-sa@gcp-sa.iam.gserviceaccount.com", "aiplatform.user"
    )

    updated_policy = resource_manager_client.set_iam_policy.call_args.kwargs["request"][
        "policy"
    ]
    assert updated_policy.version == 3


def test_ensure_iam_binding_appends_to_existing_unconditional_binding():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3,
        bindings=[
            policy_pb2.Binding(
                role="roles/aiplatform.user",
                members=["user:bob@example.com"],
                condition={"title": "cond", "expression": "true"},
            ),
            policy_pb2.Binding(
                role="roles/aiplatform.user",
                members=["user:carol@example.com"],
            ),
        ],
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0

    bq_connection_manager._ensure_iam_binding(
        "test-project", "conn-sa@gcp-sa.iam.gserviceaccount.com", "aiplatform.user"
    )

    updated_policy = resource_manager_client.set_iam_policy.call_args.kwargs["request"][
        "policy"
    ]
    assert len(updated_policy.bindings) == 2
    assert list(updated_policy.bindings[0].members) == ["user:bob@example.com"]
    assert list(updated_policy.bindings[1].members) == [
        "user:carol@example.com",
        "serviceAccount:conn-sa@gcp-sa.iam.gserviceaccount.com",
    ]


@pytest.mark.parametrize(
    "existing_binding",
    [
        pytest.param(
            policy_pb2.Binding(
                role="roles/aiplatform.user",
                members=["serviceAccount:conn-sa@gcp-sa.iam.gserviceaccount.com"],
            ),
            id="unconditional",
        ),
        pytest.param(
            policy_pb2.Binding(
                role="roles/aiplatform.user",
                members=["serviceAccount:conn-sa@gcp-sa.iam.gserviceaccount.com"],
                condition={
                    "title": "scoped",
                    "expression": "resource.name.startsWith('foo')",
                },
            ),
            id="conditional",
        ),
    ],
)
def test_ensure_iam_binding_skips_when_member_already_bound(existing_binding):
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3, bindings=[existing_binding]
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0

    bq_connection_manager._ensure_iam_binding(
        "test-project", "conn-sa@gcp-sa.iam.gserviceaccount.com", "aiplatform.user"
    )

    resource_manager_client.set_iam_policy.assert_not_called()


def test_create_bq_connection_returns_service_account_without_project_iam():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    bq_connection_client.connection_path.return_value = (
        "projects/test-project/locations/us/connections/my-conn"
    )
    existing_conn = bigquery_connection_v1.Connection(
        cloud_resource=bigquery_connection_v1.CloudResourceProperties(
            service_account_id="bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
        )
    )
    bq_connection_client.get_connection.return_value = existing_conn
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )

    sa_id = bq_connection_manager.create_bq_connection("test-project", "us", "my-conn")

    assert sa_id == "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    resource_manager_client.get_iam_policy.assert_not_called()
    resource_manager_client.set_iam_policy.assert_not_called()


def test_ensure_cloud_run_invoker_scopes_binding_to_service():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    cloud_run_client = mock.create_autospec(run_v2.ServicesClient, instance=True)
    cond = {"title": "other", "expression": "true"}
    cloud_run_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3,
        etag=b"svc-etag",
        bindings=[
            policy_pb2.Binding(
                role="roles/run.viewer",
                members=["user:alice@example.com"],
                condition=cond,
            )
        ],
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client,
        resource_manager_client,
        cloud_run_client=cloud_run_client,
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0
    service_resource = "projects/test-project/locations/us-central1/services/my-fn"

    bq_connection_manager.ensure_cloud_run_invoker(
        service_resource, "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    )

    resource_manager_client.get_iam_policy.assert_not_called()
    resource_manager_client.set_iam_policy.assert_not_called()
    cloud_run_client.get_iam_policy.assert_called_once_with(
        request={
            "resource": service_resource,
            "options": {"requested_policy_version": 3},
        }
    )
    cloud_run_client.set_iam_policy.assert_called_once()
    set_request = cloud_run_client.set_iam_policy.call_args.kwargs["request"]
    assert set_request["resource"] == service_resource
    assert set_request["policy"].version == 3
    assert set_request["policy"].etag == b"svc-etag"
    assert set_request["policy"].bindings[0].condition.title == cond["title"]
    assert set_request["policy"].bindings[0].condition.expression == cond["expression"]
    assert set_request["policy"].bindings[1].role == "roles/run.invoker"
    assert list(set_request["policy"].bindings[1].members) == [
        "serviceAccount:bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    ]


def test_ensure_cloud_run_invoker_permission_denied_includes_service():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy()
    cloud_run_client = mock.create_autospec(run_v2.ServicesClient, instance=True)
    cloud_run_client.get_iam_policy.side_effect = (
        google.api_core.exceptions.PermissionDenied("denied")
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client,
        resource_manager_client,
        cloud_run_client=cloud_run_client,
    )
    service_resource = "projects/test-project/locations/us-central1/services/my-fn"

    with pytest.raises(
        google.api_core.exceptions.PermissionDenied,
        match=f"resource={service_resource}",
    ):
        bq_connection_manager.ensure_cloud_run_invoker(
            service_resource, "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
        )

    resource_manager_client.set_iam_policy.assert_not_called()


def test_ensure_cloud_run_invoker_allows_existing_project_binding_readonly():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3,
        bindings=[
            policy_pb2.Binding(
                role="roles/run.invoker",
                members=[
                    "serviceAccount:bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
                ],
            )
        ],
    )
    cloud_run_client = mock.create_autospec(run_v2.ServicesClient, instance=True)
    cloud_run_client.get_iam_policy.return_value = policy_pb2.Policy()
    cloud_run_client.set_iam_policy.side_effect = (
        google.api_core.exceptions.PermissionDenied("run.services.setIamPolicy denied")
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client,
        resource_manager_client,
        cloud_run_client=cloud_run_client,
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0
    service_resource = "projects/test-project/locations/us-central1/services/my-fn"

    bq_connection_manager.ensure_cloud_run_invoker(
        service_resource, "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    )

    resource_manager_client.get_iam_policy.assert_called_once_with(
        request={
            "resource": "projects/test-project",
            "options": {"requested_policy_version": 3},
        }
    )
    resource_manager_client.set_iam_policy.assert_not_called()


def test_ensure_cloud_run_invoker_ignores_conditional_project_binding():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.return_value = policy_pb2.Policy(
        version=3,
        bindings=[
            policy_pb2.Binding(
                role="roles/run.invoker",
                members=[
                    "serviceAccount:bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
                ],
                condition={
                    "title": "other-service-only",
                    "expression": 'resource.name.endsWith("/services/other-fn")',
                },
            )
        ],
    )
    cloud_run_client = mock.create_autospec(run_v2.ServicesClient, instance=True)
    cloud_run_client.get_iam_policy.return_value = policy_pb2.Policy()
    cloud_run_client.set_iam_policy.side_effect = (
        google.api_core.exceptions.PermissionDenied("run.services.setIamPolicy denied")
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client,
        resource_manager_client,
        cloud_run_client=cloud_run_client,
    )
    bq_connection_manager._IAM_WAIT_SECONDS = 0
    service_resource = "projects/test-project/locations/us-central1/services/my-fn"

    with pytest.raises(
        google.api_core.exceptions.PermissionDenied,
        match=f"resource={service_resource}",
    ):
        bq_connection_manager.ensure_cloud_run_invoker(
            service_resource, "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
        )

    resource_manager_client.set_iam_policy.assert_not_called()


def test_ensure_cloud_run_invoker_reraises_when_project_policy_check_also_denied():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    resource_manager_client.get_iam_policy.side_effect = (
        google.api_core.exceptions.PermissionDenied("project getIamPolicy denied")
    )
    cloud_run_client = mock.create_autospec(run_v2.ServicesClient, instance=True)
    cloud_run_client.get_iam_policy.side_effect = (
        google.api_core.exceptions.PermissionDenied("run.services.getIamPolicy denied")
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client,
        resource_manager_client,
        cloud_run_client=cloud_run_client,
    )
    service_resource = "projects/test-project/locations/us-central1/services/my-fn"

    with pytest.raises(
        google.api_core.exceptions.PermissionDenied,
        match=f"resource={service_resource}",
    ):
        bq_connection_manager.ensure_cloud_run_invoker(
            service_resource, "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
        )

    resource_manager_client.set_iam_policy.assert_not_called()


def test_ensure_cloud_run_invoker_without_client_raises():
    bq_connection_client = mock.create_autospec(
        bigquery_connection_v1.ConnectionServiceClient, instance=True
    )
    resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    bq_connection_manager = clients.BqConnectionManager(
        bq_connection_client, resource_manager_client
    )

    with pytest.raises(RuntimeError, match="Cloud Run client is not configured"):
        bq_connection_manager.ensure_cloud_run_invoker(
            "projects/test-project/locations/us-central1/services/my-fn",
            "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com",
        )
