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

import random
import unittest.mock as mock
from collections.abc import Iterator

import bigframes_vendored.sqlglot.expressions as sge
import google.api_core.exceptions
import pytest
from google.cloud import bigquery, functions_v2, resourcemanager_v3

import bigframes.operations as ops
from bigframes.core.compile.sqlglot import sql as sg_sql
from bigframes.core.compile.sqlglot.expressions import generic_ops
from bigframes.functions import (
    bigquery_routine_client,
    cloud_function_client,
    function_session,
)
from bigframes.functions import specs as func_specs
from bigframes.testing import mocks


@pytest.fixture
def mock_bq_client() -> mock.MagicMock:
    return mock.create_autospec(
        bigquery_routine_client.BigQueryRoutineClient, instance=True
    )


@pytest.fixture
def mock_cf_client() -> mock.MagicMock:
    client = mock.create_autospec(
        cloud_function_client.CloudFunctionClient, instance=True
    )
    client.get_cloud_function_fully_qualified_name.side_effect = (
        lambda name: f"projects/test-project/locations/us-central1/functions/{name}"
    )
    return client


@pytest.fixture
def func_session(
    mock_bq_client: mock.MagicMock, mock_cf_client: mock.MagicMock
) -> Iterator[function_session.FunctionSession]:
    session = mocks.create_bigquery_session()
    mock_bq_client.bq_client = session.bqclient
    session._function_session._bq_routine_client = mock_bq_client
    session._function_session._cloud_function_client = mock_cf_client
    # Yield so the parent Session stays alive for the test's lifetime; otherwise
    # cyclic GC can invoke Session.__del__ -> clean_up() mid-test and clear
    # _temp_cloud_functions.
    yield session._function_session


def test_missing_input_types(func_session):
    remote_function_decorator = func_session.remote_function(
        cloud_function_service_account="default"
    )

    def missing_param_annotation(myparam) -> str:
        return str(myparam)

    with pytest.raises(
        ValueError,
        match="'input_types' was not set .* 'myparam' is missing a type annotation",
    ):
        remote_function_decorator(missing_param_annotation)

    assert missing_param_annotation(42) == "42"


def test_missing_output_type(func_session):
    remote_function_decorator = func_session.remote_function(
        cloud_function_service_account="default"
    )

    def missing_return_annotation(myparam: int):
        return str(myparam)

    with pytest.raises(
        ValueError,
        match="'output_type' was not set .* missing a return type annotation",
    ):
        remote_function_decorator(missing_return_annotation)

    assert missing_return_annotation(42) == "42"


def test_deploy_udf():
    session = mocks.create_bigquery_session()

    def double(x: int) -> int:
        return x * 2

    deployed = session.deploy_udf(double)

    assert deployed.udf_def is not None


def test_deploy_udf_with_name():
    session = mocks.create_bigquery_session()

    def double(x: int) -> int:
        return x * 2

    deployed = session.deploy_udf(double, name="my_custom_name")

    assert "my_custom_name" in deployed.bigframes_bigquery_function


def test_function_session_init_converts_bq_location_for_cloud_function_client():
    bq_client = mock.create_autospec(bigquery.Client, instance=True)
    bq_connection_manager = mock.MagicMock()
    cloud_functions_client = mock.create_autospec(
        functions_v2.FunctionServiceClient, instance=True
    )
    publisher = mock.MagicMock()
    dataset_manager = mock.MagicMock()

    func_session = function_session.FunctionSession(
        gcp_project_id="test-project",
        location="US",
        bq_client=bq_client,
        bq_connection_manager=bq_connection_manager,
        cloud_functions_client=cloud_functions_client,
        publisher=publisher,
        dataset_manager=dataset_manager,
        default_connection="bigframes-default-connection",
        session_id="session123",
        manage_connections=True,
    )

    assert func_session._cloud_function_client._cf_location == "us-central1"
    assert func_session._bq_routine_client._bq_location == "US"


def test_function_session_init_forwards_cloud_resource_manager_client():
    bq_client = mock.create_autospec(bigquery.Client, instance=True)
    bq_connection_manager = mock.MagicMock()
    cloud_functions_client = mock.create_autospec(
        functions_v2.FunctionServiceClient, instance=True
    )
    cloud_resource_manager_client = mock.create_autospec(
        resourcemanager_v3.ProjectsClient, instance=True
    )
    publisher = mock.MagicMock()
    dataset_manager = mock.MagicMock()

    func_session = function_session.FunctionSession(
        gcp_project_id="test-project",
        location="US",
        bq_client=bq_client,
        bq_connection_manager=bq_connection_manager,
        cloud_functions_client=cloud_functions_client,
        cloud_resource_manager_client=cloud_resource_manager_client,
        publisher=publisher,
        dataset_manager=dataset_manager,
        default_connection="bigframes-default-connection",
        session_id="session123",
        manage_connections=True,
    )

    assert (
        func_session._cloud_function_client._cloud_resource_manager_client
        is cloud_resource_manager_client
    )


def test_session_wires_resourcemanager_client_to_cloud_function_client():
    session = mocks.create_bigquery_session()

    assert (
        session._function_session._cloud_function_client._cloud_resource_manager_client
        is session.resourcemanagerclient
    )


def test_remote_function_reuse_false_skips_endpoint_lookup(
    func_session, mock_cf_client
):
    mock_cf_client.create_cloud_function.side_effect = (
        lambda cf_name, spec, *, maybe_reuse=False: (
            cloud_function_client.DeployedCloudFunction(
                uri=f"https://{cf_name}.a.run.app",
                cloud_run_service=f"projects/test-project/locations/us-central1/services/{cf_name}",
            )
        )
    )

    def double(x: int) -> int:
        return x * 2

    func_session.remote_function(
        reuse=False,
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(double)

    mock_cf_client.find_reusable_cloud_function.assert_not_called()
    mock_cf_client.create_cloud_function.assert_called_once()
    _, kwargs = mock_cf_client.create_cloud_function.call_args
    assert kwargs["maybe_reuse"] is False


def test_remote_function_reuse_false_retries_with_new_suffix_on_already_exists(
    func_session, mock_cf_client
):
    created_names: list[str] = []

    def fake_create(cf_name, spec, *, maybe_reuse=False):
        created_names.append(cf_name)
        if len(created_names) == 1:
            raise google.api_core.exceptions.AlreadyExists("colliding foreign fn")
        return cloud_function_client.DeployedCloudFunction(
            uri=f"https://{cf_name}.a.run.app",
            cloud_run_service=f"projects/test-project/locations/us-central1/services/{cf_name}",
        )

    mock_cf_client.create_cloud_function.side_effect = fake_create

    def double(x: int) -> int:
        return x * 2

    wrapped = func_session.remote_function(
        reuse=False,
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(double)

    assert len(created_names) == 2
    assert created_names[0] != created_names[1]
    assert created_names[0] not in func_session._temp_cloud_functions
    assert created_names[1] in func_session._temp_cloud_functions
    assert wrapped.bigframes_cloud_function.endswith(f"/{created_names[1]}")


def test_remote_function_reuse_false_raises_after_exhausting_conflict_retries(
    func_session, mock_cf_client
):
    mock_cf_client.create_cloud_function.side_effect = (
        google.api_core.exceptions.AlreadyExists("persistent conflict")
    )

    def double(x: int) -> int:
        return x * 2

    with pytest.raises(google.api_core.exceptions.AlreadyExists):
        func_session.remote_function(
            reuse=False,
            cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
        )(double)

    assert (
        mock_cf_client.create_cloud_function.call_count
        == function_session._MAX_CLOUD_FUNCTION_CREATE_ATTEMPTS
    )
    assert len(func_session._temp_cloud_functions) == 0


def test_remote_function_reuse_false_not_deterministic_under_random_seed(
    func_session, mock_cf_client
):
    mock_cf_client.create_cloud_function.side_effect = (
        lambda cf_name, spec, *, maybe_reuse=False: (
            cloud_function_client.DeployedCloudFunction(
                uri=f"https://{cf_name}.a.run.app",
                cloud_run_service=f"projects/test-project/locations/us-central1/services/{cf_name}",
            )
        )
    )
    generated = set()

    def add_five(x: int) -> int:
        return x + 5

    for _ in range(5):
        random.seed(12345)
        wrapped = func_session.remote_function(
            reuse=False,
            name="named_fn",
            cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
        )(add_five)
        generated.add(wrapped.bigframes_cloud_function)

    assert len(generated) > 1


def test_remote_function_reuse_true_passes_expected_config(
    func_session, mock_cf_client
):
    mock_cf_client.find_reusable_cloud_function.return_value = cloud_function_client.DeployedCloudFunction(
        uri="https://existing.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/existing",
    )

    def add_one(x: int) -> int:
        return x + 1

    func_session.remote_function(
        reuse=True,
        name="reused_fn",
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(add_one)

    mock_cf_client.find_reusable_cloud_function.assert_called_once()
    _, kwargs = mock_cf_client.find_reusable_cloud_function.call_args
    assert isinstance(kwargs["expected_config"], func_specs.CloudRunFunctionConfig)
    mock_cf_client.create_cloud_function.assert_not_called()


@pytest.mark.parametrize(
    "bad_packages",
    [
        ["--extra-index-url https://example.com"],
        ["pandas\n--extra-index-url https://example.com"],
        ["requests @ https://example.com/pkg.whl"],
        ["requests @ https://example.com/a\n--extra-index-url=https://example.com"],
    ],
)
def test_udf_and_remote_function_reject_invalid_packages(func_session, bad_packages):
    with pytest.raises(ValueError):
        func_session.udf(packages=bad_packages)
    with pytest.raises(ValueError):
        func_session.remote_function(
            packages=bad_packages,
            cloud_function_service_account="default",
        )


def test_remote_function_and_udf_validate_name_eagerly_before_provisioning(
    func_session, mock_bq_client, mock_cf_client
):
    with pytest.raises(ValueError, match="Routine ID can contain only"):
        func_session.remote_function(
            name="bad_name\n",
            cloud_function_service_account="default",
        )
    with pytest.raises(ValueError, match="Routine ID can contain only"):
        func_session.udf(name="bad_name\n")

    mock_cf_client.create_cloud_function.assert_not_called()
    mock_bq_client.create_bq_remote_function.assert_not_called()


def test_remote_function_rejects_none_service_account(func_session):
    with pytest.raises(ValueError, match="cloud_function_service_account"):
        func_session.remote_function(cloud_function_service_account=None)


def test_remote_function_rejects_kms_without_docker_repo(func_session):
    with pytest.raises(
        ValueError, match="cloud_function_docker_repository must be specified"
    ):
        func_session.remote_function(
            cloud_function_service_account="default",
            cloud_function_kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
            cloud_function_docker_repository=None,
        )


def test_remote_function_rejects_vpc_egress_without_connector(func_session):
    with pytest.raises(
        ValueError, match="cloud_function_vpc_connector must be specified"
    ):
        func_session.remote_function(
            cloud_function_service_account="default",
            cloud_function_vpc_connector=None,
            cloud_function_vpc_connector_egress_settings="all",
        )


def test_remote_function_defaults_none_ingress_with_warning(
    func_session, mock_cf_client
):
    mock_cf_client.find_reusable_cloud_function.return_value = cloud_function_client.DeployedCloudFunction(
        uri="https://existing.a.run.app",
        cloud_run_service="projects/test-project/locations/us-central1/services/existing",
    )

    def add_one(x: int) -> int:
        return x + 1

    with pytest.warns(UserWarning, match="internal-only"):
        func_session.remote_function(
            cloud_function_service_account="default",
            cloud_function_ingress_settings=None,
        )(add_one)

    _, kwargs = mock_cf_client.find_reusable_cloud_function.call_args
    assert kwargs["expected_config"].ingress_settings == "internal-only"


@pytest.mark.parametrize(
    ("memory_mib", "cpus", "expected_workers", "expected_concurrency"),
    [
        pytest.param(None, None, 1, 1, id="default_1024Mi_sub_1_vcpu"),
        pytest.param(2048, None, 1, 4, id="2048Mi_1_vcpu"),
        pytest.param(1024, 2.0, 2, 8, id="explicit_2_vcpus"),
    ],
)
def test_build_cloud_run_function_config_computes_sizing_and_service_account(
    memory_mib, cpus, expected_workers, expected_concurrency
):
    def add_one(x: int) -> int:
        return x + 1

    udf_sig = function_session._resolve_callable_signature(
        add_one, None, None, remote_function_compatible=True
    )

    config = function_session._build_cloud_run_function_config(
        add_one,
        udf_sig,
        packages=None,
        cloud_function_service_account="default",
        cloud_function_kms_key_name=None,
        cloud_function_docker_repository=None,
        cloud_function_timeout=600,
        cloud_function_max_instances=None,
        cloud_function_vpc_connector=None,
        cloud_function_vpc_connector_egress_settings=None,
        cloud_function_memory_mib=memory_mib,
        cloud_function_cpus=cpus,
        cloud_function_ingress_settings="internal-only",
        cloud_build_service_account=None,
    )

    assert config.workers == expected_workers
    assert config.threads == function_session._DEFAULT_THREADS_PER_WORKER
    assert config.concurrency == expected_concurrency
    assert config.cloud_run_service_account is None


def test_resolve_callable_signature_rejects_non_callable():
    with pytest.raises(TypeError, match="func must be a callable"):
        function_session._resolve_callable_signature("not_callable", None, None)


def test_resolve_callable_signature_virtualizes_list_output_for_remote_function():
    def return_list(x: int) -> list[int]:
        return [x]

    managed_sig = function_session._resolve_callable_signature(
        return_list, None, None, remote_function_compatible=False
    )
    remote_sig = function_session._resolve_callable_signature(
        return_list, None, None, remote_function_compatible=True
    )

    assert isinstance(managed_sig.output, func_specs.DirectScalarType)
    assert isinstance(remote_sig.output, func_specs.VirtualListTypeV1)


@pytest.mark.parametrize(
    ("input_location", "expected_cf_region"),
    [
        ("us", "us-central1"),
        ("eu", "europe-west1"),
        ("US-east4", "us-east4"),
    ],
)
def test_gcf_location_from_bq_location(input_location, expected_cf_region):
    gcf_location = function_session.gcf_location_from_bq_location(input_location)

    assert gcf_location == expected_cf_region


def test_sqlglot_remote_function_op_escapes_routine_ref():
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one)
    routine_ref = bigquery.DatasetReference(
        "my-proj", "ds` ; DROP TABLE t; --"
    ).routine("fn")
    op = ops.RemoteFunctionOp(
        function_def=func_specs.BigqueryUdf(routine_ref=routine_ref, signature=sig)
    )

    fn_name = generic_ops._get_remote_function_name(op)
    compiled = sg_sql.to_sql(sge.func(fn_name, sg_sql.literal(1)))

    assert compiled == r"`my-proj`.`ds\` ; DROP TABLE t; --`.`fn`(1)"


def test_remote_function_passes_cloud_run_service_and_created_false_when_reusing_cf(
    func_session, mock_bq_client, mock_cf_client
):
    service_path = "projects/123456/locations/us-central1/services/reused-svc"
    mock_cf_client.find_reusable_cloud_function.return_value = (
        cloud_function_client.DeployedCloudFunction(
            uri="https://existing.a.run.app",
            cloud_run_service=service_path,
        )
    )

    def my_fn(x: int) -> int:
        return x + 1

    func_session.remote_function(
        reuse=True,
        name="reused_fn",
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(my_fn)

    _, kwargs = mock_bq_client.create_bq_remote_function.call_args
    assert kwargs["cloud_run_service"] == service_path
    assert kwargs["cloud_function_created"] is False


def test_remote_function_passes_cloud_run_service_and_created_true_when_recreating_cf(
    func_session, mock_bq_client, mock_cf_client
):
    service_path = "projects/123456/locations/us-central1/services/recreated-svc"
    mock_cf_client.find_reusable_cloud_function.return_value = None
    mock_cf_client.create_cloud_function.return_value = (
        cloud_function_client.DeployedCloudFunction(
            uri="https://recreated.a.run.app",
            cloud_run_service=service_path,
        )
    )

    def my_fn(x: int) -> int:
        return x + 1

    func_session.remote_function(
        reuse=True,
        name="reused_fn",
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(my_fn)

    _, kwargs = mock_bq_client.create_bq_remote_function.call_args
    assert kwargs["cloud_run_service"] == service_path
    assert kwargs["cloud_function_created"] is True


def test_remote_function_passes_cloud_run_service_and_created_true_when_reuse_false(
    func_session, mock_bq_client, mock_cf_client
):
    service_path = "projects/123456/locations/us-central1/services/fresh-svc"
    mock_cf_client.create_cloud_function.return_value = (
        cloud_function_client.DeployedCloudFunction(
            uri="https://fresh.a.run.app",
            cloud_run_service=service_path,
        )
    )

    def my_fn(x: int) -> int:
        return x + 1

    func_session.remote_function(
        reuse=False,
        name="fresh_fn",
        cloud_function_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    )(my_fn)

    _, kwargs = mock_bq_client.create_bq_remote_function.call_args
    assert kwargs["cloud_run_service"] == service_path
    assert kwargs["cloud_function_created"] is True
