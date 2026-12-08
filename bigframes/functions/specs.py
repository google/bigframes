# Copyright 2025 Google LLC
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
import functools
import hashlib
import inspect
import io
import os
import textwrap
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Optional, Type, cast, get_args, get_origin

import cloudpickle
import pandas as pd
from google.cloud import bigquery

import bigframes.dtypes
import bigframes.exceptions as bfe
import bigframes.formatting_helpers as bf_formatting
from bigframes.functions import constants, function_typing

# 128-bit (32 hex chars) SHA-256 prefix: cryptographically collision-resistant
# while keeping generated Cloud Function names within GCP's 63-character limit.
_STABLE_HASH_DIGEST_SIZE = 16


def _format_function_artifact_name(
    stable_hash: bytes,
    *,
    separator: str,
    session_id: str | None = None,
    unique_suffix: str | None = None,
) -> str:
    parts = [constants.BIGFRAMES_FUNCTION_PREFIX]
    if session_id:
        parts.append(session_id)
    parts.append(stable_hash.hex())
    if unique_suffix:
        parts.append(unique_suffix)
    return separator.join(parts)


def _update_hash_bytes(hash_val: "hashlib._Hash", data: bytes) -> None:
    # Length-prefix each field so adjacent values cannot collide via concatenation.
    hash_val.update(len(data).to_bytes(8, "big"))
    hash_val.update(data)


def _update_hash_field(hash_val: "hashlib._Hash", value: object | None) -> None:
    # Use a 1-byte presence tag (0x00 for None, 0x01 for non-None) to distinguish
    # None from the literal string "None" and preserve field positions.
    if value is None:
        hash_val.update(b"\x00")
    else:
        hash_val.update(b"\x01")
        _update_hash_bytes(hash_val, str(value).encode("utf-8"))


class ReturnTypeMissingError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class UdfArg:
    name: str = dataclasses.field()
    dtype: DirectScalarType | RowSeriesInputFieldV1

    def __post_init__(self):
        assert isinstance(self.name, str)
        assert isinstance(self.dtype, (DirectScalarType, RowSeriesInputFieldV1))

    @classmethod
    def from_py_param(cls, param: inspect.Parameter) -> UdfArg:
        if param.annotation == pd.Series:
            return cls(param.name, RowSeriesInputFieldV1())
        return cls(param.name, DirectScalarType(param.annotation))

    @classmethod
    def from_sdk(cls, arg: bigquery.RoutineArgument) -> UdfArg:
        assert arg.name is not None

        if arg.data_type is None:
            msg = bfe.format_message(
                "The function has one or more missing input data types. BigQuery DataFrames "
                f"will assume default data type {function_typing.DEFAULT_RF_TYPE} for them."
            )
            warnings.warn(msg, category=bfe.UnknownDataTypeWarning)
            sdk_type = function_typing.DEFAULT_RF_TYPE
        else:
            sdk_type = arg.data_type
        return cls(arg.name, DirectScalarType.from_sdk_type(sdk_type))

    @property
    def py_type(self) -> type:
        return self.dtype.py_type

    @property
    def bf_type(self) -> bigframes.dtypes.Dtype:
        return self.dtype.bf_type

    @property
    def sql_type(self) -> str:
        return self.dtype.sql_type

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self.name.encode("utf-8"))
        _update_hash_bytes(hash_val, self.dtype.stable_hash())
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]


@dataclasses.dataclass(frozen=True)
class DirectScalarType:
    """
    Represents a scalar value that is passed directly to the remote function.

    For these values, BigQuery handles the serialization and deserialization without any additional processing.
    """

    _py_type: type

    @property
    def py_type(self) -> type:
        return self._py_type

    @property
    def bf_type(self) -> bigframes.dtypes.Dtype:
        return function_typing.sdk_type_to_bf_type(
            function_typing.sdk_type_from_python_type(self._py_type)
        )

    @property
    def sql_type(self) -> str:
        sdk_type = function_typing.sdk_type_from_python_type(self._py_type)
        return function_typing.sdk_type_to_sql_string(sdk_type)

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self._py_type.__name__.encode("utf-8"))
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    @classmethod
    def from_sdk_type(cls, sdk_type: bigquery.StandardSqlDataType) -> DirectScalarType:
        return cls(function_typing.sdk_type_to_py_type(sdk_type))

    @property
    def emulating_type(self) -> DirectScalarType:
        return self


@dataclasses.dataclass(frozen=True)
class VirtualListTypeV1:
    """
    Represents a list of scalar values that is emulated as a JSON array string in the remote function.

    Only works as output paramter right now where array -> string in function runtime, and then string -> array in SQL post-processing (defined in out_expr()).
    """

    _PROTOCOL_ID = "virtual_list_v1"

    inner_dtype: DirectScalarType

    @property
    def py_type(self) -> Type[list[Any]]:
        return list[self.inner_dtype.py_type]  # type: ignore

    @property
    def bf_type(self) -> bigframes.dtypes.Dtype:
        return bigframes.dtypes.list_type(self.inner_dtype.bf_type)

    @property
    def emulating_type(self) -> DirectScalarType:
        # Regardless of list inner type, string is used to emulate the list in the remote function.
        return DirectScalarType(str)

    def out_expr(
        self, expr: bigframes.core.expression.Expression
    ) -> bigframes.core.expression.Expression:
        # essentially we are undoing json.dumps in sql
        # Deferred import to avoid circular dependency
        import bigframes.operations as ops

        as_str_list = ops.JSONValueArray(json_path="$").as_expr(expr)
        if self.inner_dtype.py_type is str:
            return as_str_list
        elif self.inner_dtype.py_type is bool:
            # hack so we don't need to make ArrayMap support general expressions yet
            # with b/495513753 we can map the equality operator instead
            return ops.ArrayMapOp(ops.IsInOp(values=("true",))).as_expr(as_str_list)
        else:
            return ops.ArrayMapOp(ops.AsTypeOp(self.inner_dtype.bf_type)).as_expr(
                as_str_list
            )

    @property
    def sql_type(self) -> str:
        return f"ARRAY<{self.inner_dtype.sql_type}>"

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self._PROTOCOL_ID.encode("utf-8"))
        _update_hash_bytes(hash_val, self.inner_dtype.stable_hash())
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]


@dataclasses.dataclass(frozen=True)
class RowSeriesInputFieldV1:
    """
    Used to handle functions that logically take a series as an input, but handled via a string protocol in the remote function.

    For these, the serialization is dependent on index metadata, which must be provided by the caller.
    """

    _PROTOCOL_ID = "row_series_input_v1"

    @property
    def py_type(self) -> type:
        return pd.Series

    @property
    def bf_type(self) -> bigframes.dtypes.Dtype:
        # Code paths shouldn't hit this.
        raise ValueError("Series does not have a corresponding BigFrames type.")

    @property
    def sql_type(self) -> str:
        return "STRING"

    @property
    def emulating_type(self) -> DirectScalarType:
        # Regardless of list inner type, string is used to emulate the list in the remote function.
        return DirectScalarType(str)

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self._PROTOCOL_ID.encode("utf-8"))
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]


def _has_conflict_input_type(
    signature: inspect.Signature,
    input_types: Sequence[Any],
) -> bool:
    """Check if the parameters have any conflict with the input_types."""
    params = list(signature.parameters.values())

    if len(params) != len(input_types):
        return True

    # Check for conflicting type hints.
    for i, param in enumerate(params):
        if param.annotation is not inspect.Parameter.empty:
            if param.annotation != input_types[i]:
                return True

    # No conflicts were found after checking all parameters.
    return False


def _has_conflict_output_type(
    signature: inspect.Signature,
    output_type: Any,
) -> bool:
    """Check if the return type annotation conflicts with the output_type."""
    return_annotation = signature.return_annotation

    if return_annotation is inspect.Parameter.empty:
        return False

    return return_annotation != output_type


def _resolve_signature(
    py_sig: inspect.Signature,
    input_types: type | Sequence[type] | None = None,
    output_type: type | None = None,
) -> inspect.Signature:
    if input_types is not None:
        if not isinstance(input_types, Sequence):
            input_types = [input_types]
        if _has_conflict_input_type(py_sig, input_types):
            msg = bfe.format_message(
                "Conflicting input types detected, using the one from the decorator."
            )
            warnings.warn(msg, category=bfe.FunctionConflictTypeHintWarning)
        py_sig = py_sig.replace(
            parameters=[
                par.replace(annotation=itype)
                for par, itype in zip(py_sig.parameters.values(), input_types)
            ]
        )
    if output_type:
        if _has_conflict_output_type(py_sig, output_type):
            msg = bfe.format_message(
                "Conflicting return type detected, using the one from the decorator."
            )
            warnings.warn(msg, category=bfe.FunctionConflictTypeHintWarning)
        py_sig = py_sig.replace(return_annotation=output_type)

    return py_sig


@dataclasses.dataclass(frozen=True)
class UdfSignature:
    """
    Represents the mapping of input types from bigframes to sql to python and back.
    """

    inputs: tuple[UdfArg, ...] = dataclasses.field()
    output: DirectScalarType | VirtualListTypeV1

    def __post_init__(self):
        # Validate inputs and outputs are of the correct types.
        assert all(isinstance(arg, UdfArg) for arg in self.inputs)
        assert isinstance(self.output, (DirectScalarType, VirtualListTypeV1))

    def to_sql_input_signature(self) -> str:
        # Deferred import to avoid circular dependency
        from bigframes.core.compile.sqlglot import sql as sg_sql

        return ",".join(
            f"{sg_sql.to_sql(sg_sql.identifier(field.name))} {field.sql_type}"
            for field in self.with_devirtualize().inputs
        )

    @property
    def protocol_metadata(self) -> str | None:
        if isinstance(self.output, VirtualListTypeV1):
            return function_typing.get_bigframes_metadata(
                python_output_type=self.output.py_type
            )
        return None

    @property
    def is_virtual(self) -> bool:
        dtypes = (self.output,) + tuple(arg.dtype for arg in self.inputs)
        return not all(isinstance(dtype, DirectScalarType) for dtype in dtypes)

    @property
    def is_row_processor(self) -> bool:
        return any(isinstance(arg.dtype, RowSeriesInputFieldV1) for arg in self.inputs)

    def with_devirtualize(self) -> UdfSignature:
        return UdfSignature(
            inputs=tuple(
                UdfArg(arg.name, arg.dtype.emulating_type) for arg in self.inputs
            ),
            output=self.output.emulating_type,
        )

    # TODO(493293086): Deprecate is_row_processor.
    @classmethod
    def from_routine(
        cls, routine: bigquery.Routine, is_row_processor: bool = False
    ) -> UdfSignature:
        ## Handle return type
        if routine.return_type is None:
            raise ReturnTypeMissingError(
                f"Routine {routine} has no return type. Routine properties: {routine._properties}"
            )

        bq_return_type = cast(bigquery.StandardSqlDataType, routine.return_type)

        return_type: DirectScalarType | VirtualListTypeV1 = (
            DirectScalarType.from_sdk_type(bq_return_type)
        )
        if (
            python_output_type
            := function_typing.get_python_output_type_from_bigframes_metadata(
                routine.description
            )
        ):
            if bq_return_type.type_kind != "STRING":
                raise bf_formatting.create_exception_with_feedback_link(
                    TypeError,
                    "An explicit output_type should be provided only for a BigQuery function with STRING output.",
                )

            if get_origin(python_output_type) is list:
                inner_type = get_args(python_output_type)[0]
                return_type = VirtualListTypeV1(DirectScalarType(inner_type))
            else:
                raise bf_formatting.create_exception_with_feedback_link(
                    TypeError,
                    "Currently only list of a type is supported as python output type.",
                )

        ## Handle input types
        udf_fields = []

        for i, argument in enumerate(routine.arguments):
            if is_row_processor and i == 0:
                if argument.data_type.type_kind == "STRING":
                    udf_fields.append(UdfArg(argument.name, RowSeriesInputFieldV1()))
                else:
                    raise ValueError(
                        "Row processor functions must have STRING input type as first argument."
                    )
            udf_fields.append(UdfArg.from_sdk(argument))

        return cls(
            inputs=tuple(udf_fields),
            output=return_type,
        )

    @classmethod
    def from_func(
        cls,
        func: Callable[..., Any],
        input_types: type | Sequence[type] | None = None,
        output_type: type | None = None,
    ) -> UdfSignature:
        # Add `eval_str = True` so that deferred annotations are turned into their
        # corresponding type objects.
        # https://docs.python.org/3/library/inspect.html#inspect.signature
        py_sig = _resolve_signature(
            inspect.signature(func, eval_str=True),
            input_types,
            output_type,
        )
        return cls.from_py_signature(py_sig)

    @classmethod
    def from_py_signature(cls, signature: inspect.Signature) -> UdfSignature:
        # Deferred import to avoid circular dependency with bigframes.series.
        import bigframes.series

        input_types: list[UdfArg] = []
        for parameter in signature.parameters.values():
            if parameter.annotation is inspect.Signature.empty:
                raise bf_formatting.create_exception_with_feedback_link(
                    ValueError,
                    "'input_types' was not set and parameter "
                    f"'{parameter.name}' is missing a type annotation. "
                    "Types are required to use udfs.",
                )
            if parameter.annotation is bigframes.series.Series:
                raise TypeError(
                    "Argument type hint must be Pandas Series, not BigFrames Series."
                )

            input_types.append(UdfArg.from_py_param(parameter))

        if signature.return_annotation is inspect.Signature.empty:
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                "'output_type' was not set and function is missing a "
                "return type annotation. Types are required to use "
                "udfs.",
            )

        output_type = DirectScalarType(signature.return_annotation)
        return cls(tuple(input_types), output_type)

    def to_remote_function_compatible(self) -> UdfSignature:
        # need to virtualize list outputs
        if isinstance(self.output, DirectScalarType):
            if get_origin(self.output.py_type) is list:
                inner_py_type = get_args(self.output.py_type)[0]
                return UdfSignature(
                    inputs=self.inputs,
                    output=VirtualListTypeV1(DirectScalarType(inner_py_type)),
                )
        return self

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, len(self.inputs).to_bytes(8, "big"))
        for input_type in self.inputs:
            _update_hash_bytes(hash_val, input_type.stable_hash())
        _update_hash_bytes(hash_val, self.output.stable_hash())
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]


@dataclasses.dataclass(frozen=True)
class RuntimeRequirements:
    container_cpu: Optional[float] = None
    container_memory: Optional[str] = None
    bq_connection_id: Optional[str] = None
    max_batching_rows: Optional[int] = None
    packages: tuple[str, ...] = ()

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_field(hash_val, self.container_cpu)
        _update_hash_field(hash_val, self.container_memory)
        _update_hash_field(hash_val, self.bq_connection_id)
        _update_hash_field(hash_val, self.max_batching_rows)
        sorted_packages = sorted(self.packages)
        _update_hash_bytes(hash_val, len(sorted_packages).to_bytes(8, "big"))
        for p in sorted_packages:
            _update_hash_bytes(hash_val, p.encode("utf-8"))
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]


@dataclasses.dataclass(frozen=True)
class BigqueryUdf:
    """
    Represents the information needed to call a BigQuery remote function - not a full spec.
    """

    routine_ref: bigquery.RoutineReference = dataclasses.field()
    signature: UdfSignature

    def with_devirtualize(self) -> BigqueryUdf:
        if not self.signature.is_virtual:
            return self
        return BigqueryUdf(
            routine_ref=self.routine_ref,
            signature=self.signature.with_devirtualize(),
        )

    @classmethod
    def from_routine(
        cls, routine: bigquery.Routine, is_row_processor: bool = False
    ) -> BigqueryUdf:
        signature = UdfSignature.from_routine(
            routine, is_row_processor=is_row_processor
        )
        return cls(routine.reference, signature=signature)


@dataclasses.dataclass(frozen=True)
class PythonUdf:
    """
    Represents user-requested Python UDF semantics, including the code and runtime requirements.
    """

    signature: UdfSignature
    code: CodeDef
    requirements: RuntimeRequirements = dataclasses.field(
        default_factory=RuntimeRequirements
    )

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self.code.stable_hash())
        _update_hash_bytes(hash_val, self.signature.stable_hash())
        _update_hash_bytes(hash_val, self.requirements.stable_hash())
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    def to_managed_function_config(self) -> ManagedFunctionConfig:
        return ManagedFunctionConfig(
            code=self.code,
            signature=self.signature,
            max_batching_rows=self.requirements.max_batching_rows,
            container_cpu=self.requirements.container_cpu,
            container_memory=self.requirements.container_memory,
            bq_connection_id=self.requirements.bq_connection_id,
            capture_references=False,
        )


@dataclasses.dataclass(frozen=True)
class CodeDef:
    # Produced by cloudpickle, not compatible across python versions
    pickled_code: bytes
    # This is just the function itself, and does not include referenced objects/functions/modules
    function_source: Optional[str]
    entry_point: Optional[str]
    package_requirements: tuple[str, ...]

    @classmethod
    def from_func(cls, func, package_requirements: Sequence[str] | None = None):
        bytes_io = io.BytesIO()
        cloudpickle.dump(func, bytes_io, protocol=constants.PICKLE_PROTOCOL_VERSION)
        source = None
        entry_point = None
        try:
            # dedent is hacky, but works for some nested functions
            source = textwrap.dedent(inspect.getsource(func))
            entry_point = func.__name__
        except OSError:
            pass
        return cls(
            pickled_code=bytes_io.getvalue(),
            function_source=source,
            entry_point=entry_point,
            package_requirements=tuple(package_requirements or []),
        )

    @functools.cache
    def stable_hash(self) -> bytes:
        # There is a known cell-id sensitivity of the cloudpickle serialization in
        # notebooks https://github.com/cloudpipe/cloudpickle/issues/538. Because of
        # this, if a cell contains a udf decorated with @remote_function, a unique
        # cloudpickle code is generated every time the cell is run, creating new
        # cloud artifacts every time. This is slow and wasteful.
        # A workaround of the same can be achieved by replacing the filename in the
        # code object to a static value
        # https://github.com/cloudpipe/cloudpickle/issues/120#issuecomment-338510661.
        #
        # To respect the user code/environment let's make this modification on a
        # copy of the udf, not on the original udf itself.
        def_copy = cloudpickle.loads(self.pickled_code)
        def_copy.__code__ = def_copy.__code__.replace(
            co_filename="bigframes_place_holder_filename"
        )

        normalized_pickled_code = cloudpickle.dumps(
            def_copy, protocol=constants.PICKLE_PROTOCOL_VERSION
        )

        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, normalized_pickled_code)

        sorted_packages = sorted(self.package_requirements)
        _update_hash_bytes(hash_val, len(sorted_packages).to_bytes(8, "big"))
        for p in sorted_packages:
            _update_hash_bytes(hash_val, p.encode("utf-8"))

        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    def to_callable(self):
        """
        Reconstructs the python callable from the pickled code.

        Assumption: package_requirements match local environment
        """
        return cloudpickle.loads(self.pickled_code)


@dataclasses.dataclass(frozen=True)
class ManagedFunctionConfig:
    code: CodeDef
    signature: UdfSignature
    max_batching_rows: Optional[int]
    container_cpu: Optional[float]
    container_memory: Optional[str]
    bq_connection_id: Optional[str]
    # capture_refernces=True -> deploy as cloudpickle
    # capture_references=False -> deploy as source
    capture_references: bool = False

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self.code.stable_hash())
        _update_hash_bytes(hash_val, self.signature.stable_hash())
        _update_hash_field(hash_val, self.max_batching_rows)
        _update_hash_field(hash_val, self.container_cpu)
        _update_hash_field(hash_val, self.container_memory)
        _update_hash_field(hash_val, self.bq_connection_id)
        _update_hash_field(hash_val, self.capture_references)
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    def get_name(self, session_id: str | None = None) -> str:
        """Get a BigQuery managed function name for this config."""
        return _format_function_artifact_name(
            self.stable_hash(),
            separator=constants.BQ_FUNCTION_NAME_SEPARATOR,
            session_id=session_id,
        )


@dataclasses.dataclass(frozen=True)
class CloudRunFunctionConfig:
    code: CodeDef
    signature: UdfSignature
    timeout_seconds: int | None
    max_instance_count: int | None
    vpc_connector: str | None
    vpc_connector_egress_settings: str
    memory_mib: int | None
    cpus: float | None
    ingress_settings: str
    workers: int | None
    threads: int | None
    concurrency: int | None
    kms_key_name: str | None
    docker_repository: str | None
    cloud_build_service_account: str | None
    cloud_run_service_account: str | None

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self.code.stable_hash())
        _update_hash_bytes(hash_val, self.signature.stable_hash())
        _update_hash_field(hash_val, self.timeout_seconds)
        _update_hash_field(hash_val, self.max_instance_count)
        _update_hash_field(hash_val, self.vpc_connector)
        _update_hash_field(hash_val, self.vpc_connector_egress_settings)
        _update_hash_field(hash_val, self.memory_mib)
        _update_hash_field(hash_val, self.cpus)
        _update_hash_field(hash_val, self.ingress_settings)
        _update_hash_field(hash_val, self.workers)
        _update_hash_field(hash_val, self.threads)
        _update_hash_field(hash_val, self.concurrency)
        _update_hash_field(hash_val, self.kms_key_name)
        _update_hash_field(hash_val, self.docker_repository)
        _update_hash_field(hash_val, self.cloud_build_service_account)
        _update_hash_field(hash_val, self.cloud_run_service_account)
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    def get_name(
        self,
        session_id: str | None = None,
        unique_suffix: str | None = None,
    ) -> str:
        """Get a Cloud Function name for this config, optionally with a unique suffix."""
        return _format_function_artifact_name(
            self.stable_hash(),
            separator=constants.GCF_FUNCTION_NAME_SEPARATOR,
            session_id=session_id,
            unique_suffix=unique_suffix,
        )


@dataclasses.dataclass(frozen=True)
class RemoteFunctionConfig:
    """
    Represents the information needed to create a BigQuery remote function.
    """

    endpoint: str
    signature: UdfSignature
    connection_id: str
    max_batching_rows: int
    bq_metadata: str | None = None

    @classmethod
    def from_bq_routine(cls, routine: bigquery.Routine) -> RemoteFunctionConfig:
        return cls(
            endpoint=routine.remote_function_options.endpoint,
            connection_id=os.path.basename(routine.remote_function_options.connection),
            signature=UdfSignature.from_routine(routine),
            max_batching_rows=routine.remote_function_options.max_batching_rows,
            bq_metadata=routine.description,
        )

    def stable_hash(self) -> bytes:
        hash_val = hashlib.sha256()
        _update_hash_bytes(hash_val, self.endpoint.encode("utf-8"))
        _update_hash_bytes(hash_val, self.signature.stable_hash())
        _update_hash_bytes(hash_val, self.connection_id.encode("utf-8"))
        _update_hash_field(hash_val, self.max_batching_rows)
        _update_hash_field(hash_val, self.bq_metadata)
        return hash_val.digest()[:_STABLE_HASH_DIGEST_SIZE]

    def get_name(
        self,
        session_id: str,
        unique_suffix: str | None = None,
    ) -> str:
        """Get a BigQuery remote function name for this config."""
        return _format_function_artifact_name(
            self.stable_hash(),
            separator=constants.BQ_FUNCTION_NAME_SEPARATOR,
            session_id=session_id,
            unique_suffix=unique_suffix,
        )
