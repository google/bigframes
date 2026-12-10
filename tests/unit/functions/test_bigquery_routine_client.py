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

import bigframes_vendored.sqlglot as sg
import pytest
from google.cloud import bigquery

from bigframes.functions import (
    bigquery_routine_client,
    function_template,
)
from bigframes.functions import specs as func_specs


@pytest.fixture
def mock_bq_client() -> mock.MagicMock:
    return mock.create_autospec(bigquery.Client, instance=True)


@pytest.fixture
def mock_bq_connection_manager() -> mock.MagicMock:
    return mock.MagicMock()


@pytest.fixture
def client(
    mock_bq_client: mock.MagicMock, mock_bq_connection_manager: mock.MagicMock
) -> bigquery_routine_client.BigQueryRoutineClient:
    return bigquery_routine_client.BigQueryRoutineClient(
        bq_location="us",
        bq_client=mock_bq_client,
        bq_connection_manager=mock_bq_connection_manager,
        publisher=mock.MagicMock(),
    )


def test_provision_bq_managed_function_validates_routine_name(client):
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one)
    config = func_specs.ManagedFunctionConfig(
        code=func_specs.CodeDef.from_func(add_one),
        signature=sig,
        max_batching_rows=None,
        container_cpu=None,
        container_memory=None,
        bq_connection_id=None,
        capture_references=False,
    )
    bad_ref = bigquery.DatasetReference("test-project", "test_ds").routine(
        "bad`name; DROP TABLE x; --"
    )

    with pytest.raises(ValueError, match="Routine ID can contain only"):
        client.provision_bq_managed_function(bad_ref, config)


def test_provision_bq_managed_function_escapes_identifiers_options_and_code(client):
    captured_ddls = []
    client._create_bq_function = captured_ddls.append  # type: ignore[method-assign]
    client._ensure_dataset_exists = lambda _ref: None  # type: ignore[method-assign]

    def fn_with_triple_quotes(x: str) -> str:
        '''Triple single-quote docstring with \' and \\ and __UDF_PLACE_HOLDER__.'''  # fmt: skip
        return x + "'''" + """double triple""" + r"\n"

    sig = func_specs.UdfSignature.from_func(fn_with_triple_quotes)
    config = func_specs.ManagedFunctionConfig(
        code=func_specs.CodeDef.from_func(
            fn_with_triple_quotes, package_requirements=["tabulate>=0.9"]
        ),
        signature=sig,
        max_batching_rows=100,
        container_cpu=0.5,
        container_memory="512Mi'); DROP TABLE t; --\\",
        bq_connection_id="conn`bad\\id",
        capture_references=False,
    )
    routine_ref = bigquery.DatasetReference("my-project", "ds`name").routine("valid_fn")
    expected_code = function_template.generate_managed_function_code(
        config.code, config.signature, config.capture_references
    )

    client.provision_bq_managed_function(routine_ref, config)

    assert len(captured_ddls) == 1
    ddl = captured_ddls[0]
    assert (
        r"CREATE OR REPLACE FUNCTION `my-project`.`ds\`name`.`valid_fn`(`x` STRING)"
        in ddl
    )
    assert r"WITH CONNECTION `my-project`.`us`.`conn\`bad\\id`" in ddl
    assert r"container_memory='512Mi\'); DROP TABLE t; --\\'" in ddl
    assert "packages=['tabulate>=0.9']" in ddl
    assert "AS r'''" not in ddl
    assert r"\'\'\'" in ddl
    assert "__UDF_PLACE_HOLDER__" in ddl
    assert '# Packages: ["tabulate>=0.9"]' in ddl
    as_literal = ddl.split("\nAS ", maxsplit=1)[1]
    parsed_literal = sg.parse_one(as_literal, dialect="bigquery")
    assert parsed_literal.this == expected_code


def test_create_bq_remote_function_escapes_identifiers_and_options(client):
    captured_ddls = []
    client._create_bq_function = captured_ddls.append  # type: ignore[method-assign]
    client._ensure_dataset_exists = lambda _ref: None  # type: ignore[method-assign]

    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://example.a.run.app/path?q='quoted'",
        signature=sig,
        connection_id="conn`id",
        max_batching_rows=500,
        bq_metadata='{"value": {"k": "v\'1"}}',
    )
    routine_ref = bigquery.DatasetReference("my-project", "my`ds").routine("remote_fn")

    client.create_bq_remote_function(
        routine_ref,
        rf_config,
        maybe_reuse=False,
        try_create_connection=False,
    )

    assert len(captured_ddls) == 1
    ddl = captured_ddls[0]
    assert r"CREATE OR REPLACE FUNCTION `my-project`.`my\`ds`.`remote_fn`(" in ddl
    assert r"REMOTE WITH CONNECTION `my-project`.`us`.`conn\`id`" in ddl
    assert r"endpoint='https://example.a.run.app/path?q=\'quoted\''" in ddl
    assert r"""description='{"value": {"k": "v\'1"}}'""" in ddl


@pytest.mark.parametrize("bad_name", ["", "my_fn\n", "1starts_with_digit", "bad`name"])
def test_validate_routine_name_rejects_invalid_names(bad_name):
    with pytest.raises(ValueError, match="Routine ID can contain only"):
        bigquery_routine_client._validate_routine_name(bad_name)


def test_create_bq_remote_function_validates_routine_name_before_creating_connection(
    client, mock_bq_connection_manager
):
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://example.a.run.app",
        signature=sig,
        connection_id="conn_id",
        max_batching_rows=500,
    )
    bad_ref = bigquery.DatasetReference("my-project", "my_ds").routine("bad_fn\n")

    with pytest.raises(ValueError, match="Routine ID can contain only"):
        client.create_bq_remote_function(
            bad_ref,
            rf_config,
            maybe_reuse=False,
            try_create_connection=True,
        )

    mock_bq_connection_manager.create_bq_connection.assert_not_called()


def test_get_python_runtime_version():
    fake_version = types.SimpleNamespace(major=3, minor=11)

    with mock.patch.object(bigquery_routine_client.sys, "version_info", fake_version):
        actual = bigquery_routine_client._get_python_runtime_version()

    assert actual == "python-3.11"


def test_create_bq_remote_function_scopes_run_invoker_to_cloud_run_service(
    client, mock_bq_connection_manager
):
    client._create_bq_function = mock.MagicMock()  # type: ignore[method-assign]
    client._ensure_dataset_exists = mock.MagicMock()  # type: ignore[method-assign]
    mock_bq_connection_manager.create_bq_connection.return_value = (
        "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    )

    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://my-cf.a.run.app",
        signature=sig,
        connection_id="bigframes-default-connection",
        max_batching_rows=500,
    )
    routine_ref = bigquery.DatasetReference("test-project", "my_ds").routine("my_fn")
    actual_run_service = "projects/123456/locations/us-central1/services/bigframes-svc"

    client.create_bq_remote_function(
        routine_ref,
        rf_config,
        maybe_reuse=False,
        try_create_connection=True,
        cloud_run_service=actual_run_service,
        cloud_function_created=True,
    )

    mock_bq_connection_manager.create_bq_connection.assert_called_once_with(
        "test-project",
        "us",
        "bigframes-default-connection",
    )
    mock_bq_connection_manager.ensure_cloud_run_invoker.assert_called_once_with(
        cloud_run_service=actual_run_service,
        service_account_id="bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com",
    )
    client._create_bq_function.assert_called_once()


def test_create_bq_remote_function_rebinds_invoker_when_recreated_cf_reuses_routine(
    client, mock_bq_connection_manager
):
    client._create_bq_function = mock.MagicMock()  # type: ignore[method-assign]
    mock_bq_connection_manager.create_bq_connection.return_value = (
        "bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    )

    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://my-cf.a.run.app",
        signature=sig,
        connection_id="bigframes-default-connection",
        max_batching_rows=500,
    )
    client.get_remote_function_specs = mock.MagicMock(return_value=rf_config)  # type: ignore[method-assign]
    routine_ref = bigquery.DatasetReference("test-project", "my_ds").routine("my_fn")
    service_path = "projects/test-project/locations/us-central1/services/bigframes-test"

    client.create_bq_remote_function(
        routine_ref,
        rf_config,
        maybe_reuse=True,
        try_create_connection=True,
        cloud_run_service=service_path,
        cloud_function_created=True,
    )

    mock_bq_connection_manager.create_bq_connection.assert_called_once_with(
        "test-project",
        "us",
        "bigframes-default-connection",
    )
    mock_bq_connection_manager.ensure_cloud_run_invoker.assert_called_once_with(
        cloud_run_service=service_path,
        service_account_id="bqcx-123@gcp-sa-bigquery-condel.iam.gserviceaccount.com",
    )
    client._create_bq_function.assert_not_called()


def test_create_bq_remote_function_skips_iam_when_reusing_both_cf_and_routine(
    client, mock_bq_connection_manager
):
    client._create_bq_function = mock.MagicMock()  # type: ignore[method-assign]

    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://my-cf.a.run.app",
        signature=sig,
        connection_id="bigframes-default-connection",
        max_batching_rows=500,
    )
    client.get_remote_function_specs = mock.MagicMock(return_value=rf_config)  # type: ignore[method-assign]
    routine_ref = bigquery.DatasetReference("test-project", "my_ds").routine("my_fn")

    client.create_bq_remote_function(
        routine_ref,
        rf_config,
        maybe_reuse=True,
        try_create_connection=True,
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
        cloud_function_created=False,
    )

    mock_bq_connection_manager.create_bq_connection.assert_not_called()
    mock_bq_connection_manager.ensure_cloud_run_invoker.assert_not_called()
    client._create_bq_function.assert_not_called()


def test_create_bq_remote_function_skips_iam_when_try_create_connection_false(
    client, mock_bq_connection_manager
):
    client._create_bq_function = mock.MagicMock()  # type: ignore[method-assign]
    client._ensure_dataset_exists = mock.MagicMock()  # type: ignore[method-assign]

    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    rf_config = func_specs.RemoteFunctionConfig(
        endpoint="https://my-cf.a.run.app",
        signature=sig,
        connection_id="bigframes-default-connection",
        max_batching_rows=500,
    )
    routine_ref = bigquery.DatasetReference("test-project", "my_ds").routine("my_fn")

    client.create_bq_remote_function(
        routine_ref,
        rf_config,
        maybe_reuse=False,
        try_create_connection=False,
        cloud_run_service="projects/test-project/locations/us-central1/services/bigframes-test",
        cloud_function_created=True,
    )

    mock_bq_connection_manager.create_bq_connection.assert_not_called()
    mock_bq_connection_manager.ensure_cloud_run_invoker.assert_not_called()
    client._create_bq_function.assert_called_once()
