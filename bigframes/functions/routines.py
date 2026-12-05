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
from typing import Callable, Protocol, runtime_checkable

from google.cloud import bigquery

from bigframes.functions import specs as func_specs


@runtime_checkable
class Udf(Protocol):
    """
    Protocol for all BigFrames user-defined functions.

    Has @runtime_checkable so functions like df.apply() can dispatch UDFs with isinstance() checks.
    """

    @property
    def udf_def(self) -> func_specs.BigqueryUdf | func_specs.PythonUdf: ...


class BigqueryCallableRoutine:
    """
    A reference to a routine in the context of a session.

    Can be used both directly as a callable, or as an input to dataframe ops that take a callable.
    """

    def __init__(
        self,
        udf_def: func_specs.BigqueryUdf,
        bq_client: bigquery.Client,
        *,
        local_func: Callable | None = None,
        cloud_function_ref: str | None = None,
        is_managed: bool = False,
    ):
        self._udf_def = udf_def
        self._bq_client = bq_client
        self._local_fun = local_func
        self._cloud_function = cloud_function_ref
        self._is_managed = is_managed

    def __call__(self, *args, **kwargs):
        if self._local_fun:
            return self._local_fun(*args, **kwargs)
        # avoid circular imports
        import bigframes.session._io.bigquery as bf_io_bigquery
        from bigframes.core.compile.sqlglot import sql as sg_sql

        args_string = ", ".join([sg_sql.to_sql(sg_sql.literal(v)) for v in args])
        routine_ref = self._udf_def.routine_ref
        routine_sql = sg_sql.to_sql(
            sg_sql.qualified_identifier(
                routine_ref.project, routine_ref.dataset_id, routine_ref.routine_id
            )
        )
        sql = f"SELECT {routine_sql}({args_string})"
        row_iterator = bf_io_bigquery.start_query_job_optional(
            self._bq_client,
            sql=sql,
            job_config=bigquery.QueryJobConfig(),
        )  # type: ignore
        return list(row_iterator.to_arrow().to_pydict().values())[0][0]

    @property
    def bigframes_bigquery_function(self) -> str:
        return str(self._udf_def.routine_ref)

    @property
    def bigframes_remote_function(self):
        return None if self._is_managed else str(self._udf_def.routine_ref)

    @property
    def is_row_processor(self) -> bool:
        return self.udf_def.signature.is_row_processor

    @property
    def udf_def(self) -> func_specs.BigqueryUdf:
        return self._udf_def

    @property
    def bigframes_cloud_function(self) -> str | None:
        return self._cloud_function

    @property
    def input_dtypes(self):
        return tuple(arg.bf_type for arg in self.udf_def.signature.inputs)

    @property
    def output_dtype(self):
        return self.udf_def.signature.output.bf_type

    @property
    def bigframes_bigquery_function_output_dtype(self):
        return self.udf_def.signature.output.emulating_type.bf_type


@dataclasses.dataclass(frozen=True)
class UdfRoutine:
    func: Callable
    # Try not to depend on this, bq managed function creation will be deferred later
    # And this ref will be replaced with requirements rather to support lazy creation
    _udf_def: func_specs.BigqueryUdf | func_specs.PythonUdf

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    @property
    def udf_def(self) -> func_specs.BigqueryUdf | func_specs.PythonUdf:
        return self._udf_def
