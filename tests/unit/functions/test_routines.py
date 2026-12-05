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

import pyarrow as pa
import pytest
from google.cloud import bigquery

import bigframes.dtypes
from bigframes.functions import routines
from bigframes.functions import specs as func_specs


@pytest.fixture
def mock_bq_client() -> mock.MagicMock:
    return mock.create_autospec(bigquery.Client, instance=True)


def _create_sample_bigquery_udf(
    routine_id: str = "test-project.test_ds.add_one",
    *,
    output: func_specs.DirectScalarType | func_specs.VirtualListTypeV1 | None = None,
    inputs: tuple[func_specs.UdfArg, ...] | None = None,
) -> func_specs.BigqueryUdf:
    return func_specs.BigqueryUdf(
        routine_ref=bigquery.RoutineReference.from_string(routine_id),
        signature=func_specs.UdfSignature(
            inputs=inputs
            if inputs is not None
            else (func_specs.UdfArg("x", func_specs.DirectScalarType(int)),),
            output=output if output is not None else func_specs.DirectScalarType(int),
        ),
    )


def test_bigquery_callable_routine_satisfies_udf_protocol(
    mock_bq_client: mock.MagicMock,
):
    callable_routine = routines.BigqueryCallableRoutine(
        _create_sample_bigquery_udf(),
        mock_bq_client,
    )

    assert isinstance(callable_routine, routines.Udf)


def test_udf_routine_satisfies_udf_protocol():
    def add_one(x: int) -> int:
        return x + 1

    python_udf = func_specs.PythonUdf(
        signature=func_specs.UdfSignature(
            inputs=(func_specs.UdfArg("x", func_specs.DirectScalarType(int)),),
            output=func_specs.DirectScalarType(int),
        ),
        code=func_specs.CodeDef.from_func(add_one),
    )
    udf_routine = routines.UdfRoutine(func=add_one, _udf_def=python_udf)

    assert isinstance(udf_routine, routines.Udf)


def test_plain_function_does_not_satisfy_udf_protocol():
    def add_one(x: int) -> int:
        return x + 1

    assert not isinstance(add_one, routines.Udf)


def test_bigquery_callable_routine_exposes_remote_function_properties(
    mock_bq_client: mock.MagicMock,
):
    bq_udf = _create_sample_bigquery_udf("my-project.my_ds.remote_fn")
    cloud_fn_ref = "projects/my-project/locations/us-central1/functions/cf_fn"
    callable_routine = routines.BigqueryCallableRoutine(
        bq_udf,
        mock_bq_client,
        cloud_function_ref=cloud_fn_ref,
        is_managed=False,
    )

    assert callable_routine.udf_def is bq_udf
    assert callable_routine.bigframes_bigquery_function == "my-project.my_ds.remote_fn"
    assert callable_routine.bigframes_remote_function == "my-project.my_ds.remote_fn"
    assert callable_routine.bigframes_cloud_function == cloud_fn_ref
    assert callable_routine.is_row_processor is False
    assert callable_routine.input_dtypes == (bigframes.dtypes.INT_DTYPE,)
    assert callable_routine.output_dtype == bigframes.dtypes.INT_DTYPE
    assert (
        callable_routine.bigframes_bigquery_function_output_dtype
        == bigframes.dtypes.INT_DTYPE
    )


def test_bigquery_callable_routine_exposes_managed_function_properties(
    mock_bq_client: mock.MagicMock,
):
    bq_udf = _create_sample_bigquery_udf("my-project.my_ds.managed_fn")
    callable_routine = routines.BigqueryCallableRoutine(
        bq_udf,
        mock_bq_client,
        is_managed=True,
    )

    assert callable_routine.bigframes_bigquery_function == "my-project.my_ds.managed_fn"
    assert callable_routine.bigframes_remote_function is None
    assert callable_routine.bigframes_cloud_function is None


def test_bigquery_callable_routine_exposes_emulated_dtype_for_virtual_list_output(
    mock_bq_client: mock.MagicMock,
):
    bq_udf = _create_sample_bigquery_udf(
        output=func_specs.VirtualListTypeV1(func_specs.DirectScalarType(int))
    )
    callable_routine = routines.BigqueryCallableRoutine(bq_udf, mock_bq_client)

    assert callable_routine.output_dtype == bigframes.dtypes.list_type(
        bigframes.dtypes.INT_DTYPE
    )
    assert (
        callable_routine.bigframes_bigquery_function_output_dtype
        == bigframes.dtypes.STRING_DTYPE
    )


def test_bigquery_callable_routine_reports_row_processor(
    mock_bq_client: mock.MagicMock,
):
    bq_udf = _create_sample_bigquery_udf(
        inputs=(func_specs.UdfArg("row", func_specs.RowSeriesInputFieldV1()),)
    )
    callable_routine = routines.BigqueryCallableRoutine(bq_udf, mock_bq_client)

    assert callable_routine.is_row_processor is True


def test_bigquery_callable_routine_call_uses_local_func_when_present(
    mock_bq_client: mock.MagicMock,
):
    def add_offset(x: int, *, offset: int = 1) -> int:
        return x + offset

    callable_routine = routines.BigqueryCallableRoutine(
        _create_sample_bigquery_udf(),
        mock_bq_client,
        local_func=add_offset,
    )

    with mock.patch(
        "bigframes.session._io.bigquery.start_query_job_optional"
    ) as mock_start_query:
        result = callable_routine(41, offset=2)

    assert result == 43
    mock_start_query.assert_not_called()


def test_bigquery_callable_routine_call_queries_bigquery_when_no_local_func(
    mock_bq_client: mock.MagicMock,
):
    bq_udf = func_specs.BigqueryUdf(
        routine_ref=bigquery.DatasetReference("my-proj", "my`ds").routine("echo_fn"),
        signature=func_specs.UdfSignature(
            inputs=(
                func_specs.UdfArg("x", func_specs.DirectScalarType(int)),
                func_specs.UdfArg("label", func_specs.DirectScalarType(str)),
            ),
            output=func_specs.DirectScalarType(str),
        ),
    )
    callable_routine = routines.BigqueryCallableRoutine(bq_udf, mock_bq_client)
    mock_row_iterator = mock.MagicMock()
    mock_row_iterator.to_arrow.return_value = pa.table({"f0_": ["ok"]})

    with mock.patch(
        "bigframes.session._io.bigquery.start_query_job_optional",
        return_value=mock_row_iterator,
    ) as mock_start_query:
        result = callable_routine(7, "it's")

    assert result == "ok"
    mock_start_query.assert_called_once()
    args, kwargs = mock_start_query.call_args
    assert args[0] is mock_bq_client
    assert kwargs["sql"] == r"SELECT `my-proj`.`my\`ds`.`echo_fn`(7, 'it\'s')"


def test_udf_routine_call_delegates_to_wrapped_func():
    def multiply(x: int, factor: int = 2) -> int:
        return x * factor

    python_udf = func_specs.PythonUdf(
        signature=func_specs.UdfSignature(
            inputs=(func_specs.UdfArg("x", func_specs.DirectScalarType(int)),),
            output=func_specs.DirectScalarType(int),
        ),
        code=func_specs.CodeDef.from_func(multiply),
    )
    udf_routine = routines.UdfRoutine(func=multiply, _udf_def=python_udf)

    result = udf_routine(6, factor=3)

    assert result == 18
    assert udf_routine.udf_def is python_udf
