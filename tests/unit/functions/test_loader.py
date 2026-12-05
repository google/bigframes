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

import unittest.mock as mock

import google.api_core.exceptions
import pytest
from google.cloud import bigquery

import bigframes.dtypes
from bigframes.functions import loader, routines


@pytest.fixture
def mock_bq_client() -> mock.MagicMock:
    client = mock.create_autospec(bigquery.Client, instance=True)
    client.project = "test-project"
    return client


@pytest.fixture
def mock_session(mock_bq_client: mock.MagicMock) -> mock.MagicMock:
    session = mock.MagicMock()
    session.bqclient = mock_bq_client
    session._anonymous_dataset = bigquery.DatasetReference("test-project", "anon_ds")
    return session


def _create_scalar_routine(
    routine_id: str = "test-project.test_ds.my_fn",
    *,
    arg_type: bigquery.StandardSqlTypeNames = bigquery.StandardSqlTypeNames.INT64,
    return_type: bigquery.StandardSqlTypeNames | None = (
        bigquery.StandardSqlTypeNames.STRING
    ),
    remote_function_options: bigquery.RemoteFunctionOptions | None = None,
) -> bigquery.Routine:
    return bigquery.Routine(
        routine_id,
        type_="SCALAR_FUNCTION",
        arguments=[
            bigquery.RoutineArgument(
                name="x",
                data_type=bigquery.StandardSqlDataType(type_kind=arg_type),
            )
        ],
        return_type=(
            bigquery.StandardSqlDataType(type_kind=return_type)
            if return_type is not None
            else None
        ),
        remote_function_options=remote_function_options,
    )


@pytest.mark.parametrize(
    ("function_name", "expected_ref"),
    [
        pytest.param(
            "other-project.other_ds.my_fn",
            bigquery.RoutineReference.from_string("other-project.other_ds.my_fn"),
            id="fully_qualified",
        ),
        pytest.param(
            "custom_ds.my_fn",
            bigquery.RoutineReference.from_string("test-project.custom_ds.my_fn"),
            id="dataset_and_routine",
        ),
        pytest.param(
            "my_fn",
            bigquery.RoutineReference.from_string("test-project.anon_ds.my_fn"),
            id="routine_name_only",
        ),
    ],
)
def test_read_gbq_function_resolves_routine_reference(
    mock_bq_client: mock.MagicMock,
    mock_session: mock.MagicMock,
    function_name: str,
    expected_ref: bigquery.RoutineReference,
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(str(expected_ref))

    loaded = loader.read_gbq_function(function_name, session=mock_session)

    mock_bq_client.get_routine.assert_called_once_with(expected_ref)
    assert loaded.bigframes_bigquery_function == str(expected_ref)


def test_read_gbq_function_loads_managed_routine(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.managed_fn",
        arg_type=bigquery.StandardSqlTypeNames.INT64,
        return_type=bigquery.StandardSqlTypeNames.STRING,
        remote_function_options=None,
    )

    loaded = loader.read_gbq_function(
        "test-project.test_ds.managed_fn", session=mock_session
    )

    assert isinstance(loaded, routines.BigqueryCallableRoutine)
    assert loaded.bigframes_bigquery_function == "test-project.test_ds.managed_fn"
    assert loaded.bigframes_remote_function is None
    assert loaded.is_row_processor is False
    assert loaded.input_dtypes == (bigframes.dtypes.INT_DTYPE,)
    assert loaded.output_dtype == bigframes.dtypes.STRING_DTYPE


def test_read_gbq_function_loads_remote_function_routine(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.remote_fn",
        remote_function_options=bigquery.RemoteFunctionOptions(
            endpoint="https://example.a.run.app"
        ),
    )

    loaded = loader.read_gbq_function(
        "test-project.test_ds.remote_fn", session=mock_session
    )

    assert isinstance(loaded, routines.BigqueryCallableRoutine)
    assert loaded.bigframes_bigquery_function == "test-project.test_ds.remote_fn"
    assert loaded.bigframes_remote_function == "test-project.test_ds.remote_fn"


def test_read_gbq_function_loads_row_processor_routine(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.row_fn",
        arg_type=bigquery.StandardSqlTypeNames.STRING,
        return_type=bigquery.StandardSqlTypeNames.INT64,
    )

    loaded = loader.read_gbq_function(
        "test-project.test_ds.row_fn",
        session=mock_session,
        is_row_processor=True,
    )

    assert loaded.is_row_processor is True


def test_read_gbq_function_rejects_non_string_row_processor_first_arg(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.bad_row_fn",
        arg_type=bigquery.StandardSqlTypeNames.INT64,
    )

    with pytest.raises(
        ValueError,
        match="Row processor functions must have STRING input type as first argument.",
    ):
        loader.read_gbq_function(
            "test-project.test_ds.bad_row_fn",
            session=mock_session,
            is_row_processor=True,
        )


def test_read_gbq_function_raises_value_error_when_not_found(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.side_effect = google.api_core.exceptions.NotFound(
        "not found"
    )

    with pytest.raises(
        ValueError, match="Unknown function 'test-project.test_ds.missing_fn'."
    ):
        loader.read_gbq_function(
            "test-project.test_ds.missing_fn", session=mock_session
        )


def test_read_gbq_function_raises_value_error_when_return_type_missing(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.no_return_fn",
        return_type=None,
    )

    with pytest.raises(ValueError, match="Function return type must be specified."):
        loader.read_gbq_function(
            "test-project.test_ds.no_return_fn", session=mock_session
        )


def test_read_gbq_function_raises_value_error_on_unsupported_bq_type(
    mock_bq_client: mock.MagicMock, mock_session: mock.MagicMock
):
    mock_bq_client.get_routine.return_value = _create_scalar_routine(
        "test-project.test_ds.numeric_fn",
        arg_type=bigquery.StandardSqlTypeNames.NUMERIC,
    )

    with pytest.raises(ValueError, match="Cannot handle .* in remote function"):
        loader.read_gbq_function(
            "test-project.test_ds.numeric_fn", session=mock_session
        )
