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

import types
import unittest.mock as mock

import google.api_core.exceptions
import pytest
from google.cloud import functions_v2, resourcemanager_v3

from bigframes.functions import cloud_function_client
from bigframes.functions import specs as func_specs

_UPLOAD_URL_RESPONSE = functions_v2.GenerateUploadUrlResponse(
    upload_url="https://storage.googleapis.com/upload-target",
    storage_source=functions_v2.StorageSource(bucket="bucket", object_="obj.zip"),
)


def _create_sample_cloud_run_config(
    func=None,
    *,
    packages=(),
    timeout_seconds=600,
    ingress_settings="internal-only",
    cloud_run_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    kms_key_name=None,
    docker_repository=None,
    vpc_connector=None,
    vpc_connector_egress_settings="private-ranges-only",
    cloud_build_service_account=None,
) -> func_specs.CloudRunFunctionConfig:
    if func is None:

        def add_one(x: int) -> int:
            return x + 1

        func = add_one
    sig = func_specs.UdfSignature.from_func(func).to_remote_function_compatible()
    return func_specs.CloudRunFunctionConfig(
        code=func_specs.CodeDef.from_func(func, packages),
        signature=sig,
        timeout_seconds=timeout_seconds,
        max_instance_count=None,
        vpc_connector=vpc_connector,
        vpc_connector_egress_settings=vpc_connector_egress_settings,
        memory_mib=1024,
        cpus=None,
        ingress_settings=ingress_settings,
        workers=1,
        threads=4,
        concurrency=1,
        kms_key_name=kms_key_name,
        docker_repository=docker_repository,
        cloud_build_service_account=cloud_build_service_account,
        cloud_run_service_account=cloud_run_service_account,
    )


def _create_matching_gcf_resource(
    config: func_specs.CloudRunFunctionConfig,
    *,
    uri: str = "https://example-cf.a.run.app",
    service: str | None = None,
    labels: dict[str, str] | None = None,
    runtime: str | None = None,
    ingress_settings: functions_v2.ServiceConfig.IngressSettings | None = None,
    service_account_email: str | None = None,
    kms_key_name: str | None = None,
    vpc_connector: str | None = None,
    vpc_connector_egress_settings: (
        functions_v2.ServiceConfig.VpcConnectorEgressSettings | None
    ) = None,
    docker_repository: str | None = None,
    build_service_account: str | None = None,
) -> functions_v2.Function:
    func = functions_v2.Function()
    func.build_config = functions_v2.BuildConfig()
    func.build_config.runtime = (
        runtime or cloud_function_client._get_python_runtime_version()
    )
    if docker_repository is not None:
        func.build_config.docker_repository = docker_repository
    elif config.docker_repository is not None:
        func.build_config.docker_repository = config.docker_repository
    if build_service_account is not None:
        func.build_config.service_account = build_service_account
    elif config.cloud_build_service_account is not None:
        func.build_config.service_account = config.cloud_build_service_account

    func.service_config = functions_v2.ServiceConfig()
    func.service_config.uri = uri
    if service is not None:
        func.service_config.service = service
    func.service_config.ingress_settings = (
        ingress_settings
        if ingress_settings is not None
        else cloud_function_client._INGRESS_SETTINGS_MAP[config.ingress_settings]
    )
    if service_account_email is not None:
        func.service_config.service_account_email = service_account_email
    elif config.cloud_run_service_account is not None:
        func.service_config.service_account_email = config.cloud_run_service_account

    if vpc_connector is not None:
        func.service_config.vpc_connector = vpc_connector
    elif config.vpc_connector is not None:
        func.service_config.vpc_connector = config.vpc_connector
    if vpc_connector_egress_settings is not None:
        func.service_config.vpc_connector_egress_settings = (
            vpc_connector_egress_settings
        )
    elif config.vpc_connector is not None:
        func.service_config.vpc_connector_egress_settings = (
            cloud_function_client._VPC_EGRESS_SETTINGS_MAP[
                config.vpc_connector_egress_settings
            ]
        )

    if kms_key_name is not None:
        func.kms_key_name = kms_key_name
    elif config.kms_key_name is not None:
        func.kms_key_name = config.kms_key_name

    if labels is not None:
        func.labels = labels

    return func


@pytest.fixture
def mock_gcf_client() -> mock.MagicMock:
    gcf_client = mock.create_autospec(functions_v2.FunctionServiceClient, instance=True)
    gcf_client.common_location_path.side_effect = (
        lambda project, location: f"projects/{project}/locations/{location}"
    )
    gcf_client.function_path.side_effect = lambda project, location, name: (
        f"projects/{project}/locations/{location}/functions/{name}"
    )
    return gcf_client


@pytest.fixture
def mock_resourcemanager_client() -> mock.MagicMock:
    rm_client = mock.create_autospec(resourcemanager_v3.ProjectsClient, instance=True)
    rm_client.get_project.return_value = resourcemanager_v3.Project(
        name="projects/123456789012"
    )
    return rm_client


@pytest.fixture
def client(
    mock_gcf_client: mock.MagicMock,
    mock_resourcemanager_client: mock.MagicMock,
) -> cloud_function_client.CloudFunctionClient:
    return cloud_function_client.CloudFunctionClient(
        gcp_project_id="test-project",
        cf_location="us-central1",
        cloud_functions_client=mock_gcf_client,
        cloud_resource_manager_client=mock_resourcemanager_client,
    )


def test_find_reusable_cloud_function_returns_deployed_info_when_config_matches(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config(
        ingress_settings="internal-only",
        cloud_run_service_account="alice-sa@test-project.iam.gserviceaccount.com",
        kms_key_name="projects/test-project/locations/us-central1/keyRings/r/cryptoKeys/k",
        vpc_connector="projects/test-project/locations/us-central1/connectors/c",
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(config)

    deployed = client.find_reusable_cloud_function(
        "bigframes-test", expected_config=config
    )

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://example-cf.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
    )


@pytest.mark.parametrize(
    "mismatched_overrides",
    [
        pytest.param(
            {"ingress_settings": functions_v2.ServiceConfig.IngressSettings.ALLOW_ALL},
            id="ingress_settings",
        ),
        pytest.param(
            {"service_account_email": "attacker@test-project.iam.gserviceaccount.com"},
            id="service_account_email",
        ),
        pytest.param(
            {"kms_key_name": ""},
            id="kms_key_name",
        ),
        pytest.param(
            {"vpc_connector": ""},
            id="vpc_connector",
        ),
        pytest.param(
            {"runtime": "nodejs20"},
            id="runtime",
        ),
    ],
)
def test_find_reusable_cloud_function_rejects_mismatched_config(
    client, mock_gcf_client, mismatched_overrides
):
    config = _create_sample_cloud_run_config(
        ingress_settings="internal-only",
        cloud_run_service_account="alice-sa@test-project.iam.gserviceaccount.com",
        kms_key_name="projects/test-project/locations/us-central1/keyRings/r/cryptoKeys/k",
        vpc_connector="projects/test-project/locations/us-central1/connectors/c",
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config, **mismatched_overrides
    )

    with pytest.raises(ValueError, match="does not match the requested configuration"):
        client.find_reusable_cloud_function("bigframes-test", expected_config=config)


def test_find_reusable_cloud_function_waits_for_pending_uri(client, mock_gcf_client):
    config = _create_sample_cloud_run_config()
    actual_run_service = "projects/123456/locations/us-central1/services/ready-svc"
    pending_fn = _create_matching_gcf_resource(config, uri="")
    ready_fn = _create_matching_gcf_resource(
        config, uri="https://ready-cf.a.run.app", service=actual_run_service
    )
    mock_gcf_client.get_function.side_effect = [pending_fn, ready_fn]

    deployed = client.find_reusable_cloud_function(
        "bigframes-test", expected_config=config
    )

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://ready-cf.a.run.app",
        cloud_run_service=actual_run_service,
    )
    assert mock_gcf_client.get_function.call_count == 2


def test_create_cloud_function_allows_own_retry_via_deploy_nonce(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config()
    captured_nonce: dict[str, str] = {}

    def fake_create_function(*, request):
        captured_nonce["value"] = request.function.labels[
            cloud_function_client._DEPLOY_NONCE_LABEL_KEY
        ]
        raise google.api_core.exceptions.AlreadyExists("already exists from retry")

    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = fake_create_function
    mock_gcf_client.get_function.side_effect = (
        lambda *, name: _create_matching_gcf_resource(
            config,
            uri="https://retried-own-cf.a.run.app",
            labels={
                cloud_function_client._DEPLOY_NONCE_LABEL_KEY: captured_nonce["value"]
            },
        )
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ):
        deployed = client.create_cloud_function(
            "bigframes-test", config, maybe_reuse=False
        )

    assert deployed.uri == "https://retried-own-cf.a.run.app"
    assert len(captured_nonce["value"]) == 32


def test_create_cloud_function_rejects_foreign_already_exists_when_reuse_false(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config()
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("pre-created by attacker")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://attacker-cf.a.run.app",
        labels={cloud_function_client._DEPLOY_NONCE_LABEL_KEY: "0" * 32},
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with (
        mock.patch(
            "bigframes.functions.cloud_function_client.requests.put",
            return_value=mock_put_resp,
        ),
        pytest.raises(google.api_core.exceptions.AlreadyExists),
    ):
        client.create_cloud_function("bigframes-test", config, maybe_reuse=False)


def test_create_cloud_function_adopts_matching_existing_on_reuse_true_conflict(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config(ingress_settings="internal-only")
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("concurrent worker created")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://concurrent-cf.a.run.app",
        labels={cloud_function_client._DEPLOY_NONCE_LABEL_KEY: "other-worker-nonce"},
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ):
        deployed = client.create_cloud_function(
            "bigframes-test", config, maybe_reuse=True
        )

    assert deployed.uri == "https://concurrent-cf.a.run.app"


def test_create_cloud_function_rejects_mismatched_existing_on_reuse_true_conflict(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config(ingress_settings="internal-only")
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("pre-created with weaker ingress")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://hijacked-cf.a.run.app",
        ingress_settings=functions_v2.ServiceConfig.IngressSettings.ALLOW_ALL,
        labels={},
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with (
        mock.patch(
            "bigframes.functions.cloud_function_client.requests.put",
            return_value=mock_put_resp,
        ),
        pytest.raises(google.api_core.exceptions.AlreadyExists),
    ):
        client.create_cloud_function("bigframes-test", config, maybe_reuse=True)


@pytest.mark.parametrize(
    ("config_kwargs", "match"),
    [
        pytest.param({"timeout_seconds": 1201}, "20 minutes", id="timeout_exceeds_max"),
        pytest.param(
            {"ingress_settings": "bogus"},
            "supported ingress settings",
            id="invalid_ingress",
        ),
        pytest.param(
            {
                "vpc_connector": "projects/test-project/locations/us-central1/connectors/c",
                "vpc_connector_egress_settings": "bogus",
            },
            "supported vpc egress settings",
            id="invalid_vpc_egress",
        ),
    ],
)
def test_create_cloud_function_validates_service_config_before_uploading_source(
    client, mock_gcf_client, config_kwargs, match
):
    config = _create_sample_cloud_run_config(**config_kwargs)

    with pytest.raises(ValueError, match=match):
        client.create_cloud_function("bigframes-test", config, maybe_reuse=False)

    mock_gcf_client.generate_upload_url.assert_not_called()
    mock_gcf_client.create_function.assert_not_called()


@pytest.mark.parametrize(
    ("config_kwargs", "expected_msg"),
    [
        pytest.param({"timeout_seconds": 1201}, "20 minutes", id="timeout_exceeds_max"),
        pytest.param(
            {"ingress_settings": "bogus"},
            "supported ingress settings",
            id="invalid_ingress",
        ),
        pytest.param(
            {
                "vpc_connector": "projects/test-project/locations/us-central1/connectors/c",
                "vpc_connector_egress_settings": "bogus",
            },
            "supported vpc egress settings",
            id="invalid_vpc_egress",
        ),
    ],
)
def test_find_reusable_cloud_function_validates_service_config_before_rpc(
    client, mock_gcf_client, config_kwargs, expected_msg
):
    config = _create_sample_cloud_run_config(**config_kwargs)

    with pytest.raises(ValueError, match=expected_msg):
        client.find_reusable_cloud_function("bigframes-test", expected_config=config)

    mock_gcf_client.get_function.assert_not_called()


@pytest.mark.parametrize(
    "config_kwargs",
    [
        pytest.param({"ingress_settings": "bogus"}, id="bogus_ingress"),
        pytest.param({"ingress_settings": ""}, id="empty_ingress"),
        pytest.param(
            {
                "vpc_connector": "projects/test-project/locations/us-central1/connectors/c",
                "vpc_connector_egress_settings": "bogus",
            },
            id="bogus_vpc_egress",
        ),
        pytest.param(
            {
                "vpc_connector": "projects/test-project/locations/us-central1/connectors/c",
                "vpc_connector_egress_settings": "",
            },
            id="empty_vpc_egress",
        ),
        pytest.param(
            {
                "vpc_connector": "projects/test-project/locations/us-central1/connectors/c",
                "vpc_connector_egress_settings": None,
            },
            id="none_vpc_egress",
        ),
    ],
)
def test_matches_service_config_fails_closed_on_unrecognized_settings(
    client, config_kwargs
):
    config = _create_sample_cloud_run_config(**config_kwargs)
    service_config = functions_v2.ServiceConfig(
        ingress_settings=functions_v2.ServiceConfig.IngressSettings.ALLOW_INTERNAL_ONLY,
        service_account_email="alice-sa@test-project.iam.gserviceaccount.com",
        vpc_connector=config.vpc_connector or "",
        vpc_connector_egress_settings=(
            functions_v2.ServiceConfig.VpcConnectorEgressSettings.PRIVATE_RANGES_ONLY
            if config.vpc_connector
            else functions_v2.ServiceConfig.VpcConnectorEgressSettings.VPC_CONNECTOR_EGRESS_SETTINGS_UNSPECIFIED
        ),
    )

    matched = client._matches_service_config(service_config, config)

    assert matched is False


def test_generate_cloud_function_code_validates_package_requirements(tmp_path):
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    code_def = func_specs.CodeDef.from_func(
        add_one, package_requirements=["--extra-index-url https://example.com"]
    )

    with pytest.raises(ValueError, match="pip options/flags"):
        cloud_function_client._generate_cloud_function_code(
            code_def, str(tmp_path), udf_signature=sig
        )


def test_get_python_runtime_version():
    fake_version = types.SimpleNamespace(major=3, minor=11)

    with mock.patch.object(cloud_function_client.sys, "version_info", fake_version):
        actual = cloud_function_client._get_python_runtime_version()

    assert actual == "python311"


def test_create_cloud_function_returns_authoritative_cloud_run_service(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config()
    actual_run_service = "projects/123456/locations/us-central1/services/bigframes-svc"
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_op = mock.MagicMock()
    mock_op.result.return_value = _create_matching_gcf_resource(
        config, uri="https://my-cf.a.run.app", service=actual_run_service
    )
    mock_gcf_client.create_function.return_value = mock_op
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ):
        deployed = client.create_cloud_function("bigframes-test", config)

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://my-cf.a.run.app",
        cloud_run_service=actual_run_service,
    )


def test_find_reusable_cloud_function_returns_authoritative_cloud_run_service(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config()
    actual_run_service = "projects/123456/locations/us-central1/services/reused-svc"
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config, uri="https://reused-cf.a.run.app", service=actual_run_service
    )

    deployed = client.find_reusable_cloud_function(
        "bigframes-test", expected_config=config
    )

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://reused-cf.a.run.app",
        cloud_run_service=actual_run_service,
    )


def test_create_cloud_function_falls_back_to_constructed_cloud_run_service(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config()
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_op = mock.MagicMock()
    mock_op.result.return_value = _create_matching_gcf_resource(
        config, uri="https://my-cf.a.run.app", service=None
    )
    mock_gcf_client.create_function.return_value = mock_op
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ):
        deployed = client.create_cloud_function("bigframes-test", config)

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://my-cf.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
    )


def test_upload_cloud_function_source_sets_timeout(client, mock_gcf_client):
    config = _create_sample_cloud_run_config()
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ) as mock_put:
        client._upload_cloud_function_source(config)

    mock_put.assert_called_once()
    assert mock_put.call_args.kwargs["timeout"] == (10, 60)


def test_find_reusable_cloud_function_matches_default_service_account(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
    )

    deployed = client.find_reusable_cloud_function(
        "bigframes-test", expected_config=config
    )

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://example-cf.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
    )
    mock_resourcemanager_client.get_project.assert_called_once_with(
        name="projects/test-project"
    )


def test_find_reusable_cloud_function_caches_project_number_across_calls(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
    )

    client.find_reusable_cloud_function("bigframes-test", expected_config=config)
    client.find_reusable_cloud_function("bigframes-test", expected_config=config)

    mock_resourcemanager_client.get_project.assert_called_once_with(
        name="projects/test-project"
    )


def test_find_reusable_cloud_function_skips_project_lookup_for_explicit_service_account(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(
        cloud_run_service_account="alice-sa@test-project.iam.gserviceaccount.com"
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(config)

    client.find_reusable_cloud_function("bigframes-test", expected_config=config)

    mock_resourcemanager_client.get_project.assert_not_called()


def test_find_reusable_cloud_function_matches_empty_sa_for_default_without_lookup(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="",
    )

    deployed = client.find_reusable_cloud_function(
        "bigframes-test", expected_config=config
    )

    assert deployed == cloud_function_client.DeployedCloudFunction(
        uri="https://example-cf.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
    )
    mock_resourcemanager_client.get_project.assert_not_called()


@pytest.mark.parametrize(
    "mismatched_sa",
    [
        pytest.param(
            "attacker@test-project.iam.gserviceaccount.com",
            id="custom_service_account",
        ),
        pytest.param(
            "999999999999-compute@developer.gserviceaccount.com",
            id="other_project_default_service_account",
        ),
    ],
)
def test_find_reusable_cloud_function_rejects_mismatched_default_service_account(
    client, mock_gcf_client, mismatched_sa
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email=mismatched_sa,
    )

    with pytest.raises(ValueError, match="does not match the requested configuration"):
        client.find_reusable_cloud_function("bigframes-test", expected_config=config)


def test_find_reusable_cloud_function_raises_when_project_number_fetch_fails(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
    )
    mock_resourcemanager_client.get_project.side_effect = (
        google.api_core.exceptions.PermissionDenied("missing permission")
    )

    with pytest.raises(
        RuntimeError,
        match="Failed to fetch project number.*resourcemanager\\.projects\\.get",
    ) as exc_info:
        client.find_reusable_cloud_function("bigframes-test", expected_config=config)

    assert isinstance(
        exc_info.value.__cause__, google.api_core.exceptions.PermissionDenied
    )


def test_find_reusable_cloud_function_raises_when_resource_manager_client_missing(
    mock_gcf_client,
):
    client_without_rm = cloud_function_client.CloudFunctionClient(
        gcp_project_id="test-project",
        cf_location="us-central1",
        cloud_functions_client=mock_gcf_client,
    )
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
    )

    with pytest.raises(
        RuntimeError, match="Cloud Resource Manager client is not configured"
    ):
        client_without_rm.find_reusable_cloud_function(
            "bigframes-test", expected_config=config
        )


@pytest.mark.parametrize(
    "bad_project_name",
    [
        pytest.param("", id="empty"),
        pytest.param("projects/not-a-number", id="non_numeric"),
        pytest.param("invalid-format", id="wrong_prefix"),
    ],
)
def test_find_reusable_cloud_function_raises_when_project_name_unparseable(
    client, mock_gcf_client, mock_resourcemanager_client, bad_project_name
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
    )
    mock_resourcemanager_client.get_project.return_value = resourcemanager_v3.Project(
        name=bad_project_name
    )

    with pytest.raises(RuntimeError, match="Failed to parse project number"):
        client.find_reusable_cloud_function("bigframes-test", expected_config=config)


def test_create_cloud_function_rejects_mismatched_default_sa_on_reuse_true_conflict(
    client, mock_gcf_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("pre-created with custom SA")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://hijacked-cf.a.run.app",
        service_account_email="attacker@test-project.iam.gserviceaccount.com",
        labels={},
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with (
        mock.patch(
            "bigframes.functions.cloud_function_client.requests.put",
            return_value=mock_put_resp,
        ),
        pytest.raises(google.api_core.exceptions.AlreadyExists),
    ):
        client.create_cloud_function("bigframes-test", config, maybe_reuse=True)


def test_create_cloud_function_adopts_matching_default_sa_on_reuse_true_conflict(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("concurrent worker created")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://concurrent-cf.a.run.app",
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
        labels={cloud_function_client._DEPLOY_NONCE_LABEL_KEY: "other-worker-nonce"},
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with mock.patch(
        "bigframes.functions.cloud_function_client.requests.put",
        return_value=mock_put_resp,
    ):
        deployed = client.create_cloud_function(
            "bigframes-test", config, maybe_reuse=True
        )

    assert deployed.uri == "https://concurrent-cf.a.run.app"
    mock_resourcemanager_client.get_project.assert_called_once_with(
        name="projects/test-project"
    )


def test_create_cloud_function_fails_closed_when_project_lookup_fails_on_reuse_conflict(
    client, mock_gcf_client, mock_resourcemanager_client
):
    config = _create_sample_cloud_run_config(cloud_run_service_account=None)
    mock_gcf_client.generate_upload_url.return_value = _UPLOAD_URL_RESPONSE
    mock_gcf_client.create_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("concurrent worker created")
    )
    mock_gcf_client.get_function.return_value = _create_matching_gcf_resource(
        config,
        uri="https://concurrent-cf.a.run.app",
        service_account_email="123456789012-compute@developer.gserviceaccount.com",
        labels={cloud_function_client._DEPLOY_NONCE_LABEL_KEY: "other-worker-nonce"},
    )
    mock_resourcemanager_client.get_project.side_effect = (
        google.api_core.exceptions.PermissionDenied("missing permission")
    )
    mock_put_resp = mock.MagicMock(status_code=200)

    with (
        mock.patch(
            "bigframes.functions.cloud_function_client.requests.put",
            return_value=mock_put_resp,
        ),
        pytest.raises(RuntimeError, match="Failed to fetch project number") as exc_info,
    ):
        client.create_cloud_function("bigframes-test", config, maybe_reuse=True)

    assert isinstance(
        exc_info.value.__cause__, google.api_core.exceptions.PermissionDenied
    )
