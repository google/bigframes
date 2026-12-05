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


import collections
import hashlib
import inspect
import json
import sys
import typing
import warnings
from typing import Any, Optional, Sequence

import cloudpickle
import numpy
import pandas
import pyarrow
from google.cloud import bigquery
from packaging.requirements import InvalidRequirement, Requirement

import bigframes.exceptions as bfe
import bigframes.formatting_helpers as bf_formatting
from bigframes.functions import constants, function_typing
from bigframes.functions import specs as func_specs


def gcf_location_from_bq_location(bq_location: str) -> str:
    """Get the cloud functions region that corresponds to a BQ location."""
    bq_location = bq_location.lower()

    # BigQuery has multi region but cloud functions does not.
    # Any region in the multi region that supports cloud functions should work
    # https://cloud.google.com/functions/docs/locations
    if bq_location == "us":
        return "us-central1"
    elif bq_location == "eu":
        return "europe-west1"

    return bq_location


def _validate_package_requirements(
    package_requirements: Sequence[str],
) -> None:
    """Validate that each package requirement is a safe PEP 508 specifier without URLs, flags, or newlines."""
    if isinstance(package_requirements, (str, bytes)):
        raise TypeError(
            "package_requirements must be a sequence of strings, not a single string or bytes."
        )
    for req in package_requirements:
        if not isinstance(req, str):
            raise ValueError(
                f"Package requirement must be a string, got {type(req).__name__}."
            )
        if not req:
            raise ValueError(
                "Invalid package requirement: empty string is not allowed."
            )
        if "\x00" in req or req.splitlines() != [req]:
            raise ValueError(
                f"Invalid package requirement {req!r}: line breaks and null bytes are not allowed."
            )
        if req.lstrip().startswith("-"):
            raise ValueError(
                f"Invalid package requirement {req!r}: pip options/flags are not allowed."
            )
        try:
            parsed = Requirement(req)
        except (InvalidRequirement, SyntaxError) as exc:
            raise ValueError(f"Invalid package requirement {req!r}: {exc}") from exc
        if parsed.url is not None:
            raise ValueError(
                f"Invalid package requirement {req!r}: direct URL references are not allowed."
            )


def _package_existed(package_requirements: list[str], package: str) -> bool:
    """Checks if a package (regardless of version) exists in a given list."""
    if not package_requirements:
        return False

    return Requirement(package).name in {
        Requirement(req).name for req in package_requirements
    }


def get_updated_package_requirements(
    package_requirements: Sequence[str] = (),
    is_row_processor: bool = False,
    capture_references: bool = True,
    ignore_package_version: bool = False,
) -> Sequence[str]:
    _validate_package_requirements(package_requirements)
    result = list(package_requirements)

    requirements: list[str] = []
    if capture_references:
        requirements.append(f"cloudpickle=={cloudpickle.__version__}")

    if is_row_processor:
        if ignore_package_version:
            # TODO(jialuo): Add back the version after b/410924784 is resolved.
            # Due to current limitations on the packages version in Python UDFs,
            # we use `ignore_package_version` to optionally omit the version for
            # managed functions only.
            msg = bfe.format_message(
                "numpy, pandas, and pyarrow versions in the function execution"
                " environment may not precisely match your local environment."
            )
            warnings.warn(msg, category=bfe.FunctionPackageVersionWarning)
            requirements.append("pandas")
            requirements.append("pyarrow")
            requirements.append("numpy")
        else:
            # bigframes function will send an entire row of data as json, which
            # would be converted to a pandas series and processed Ensure numpy
            # versions match to avoid unpickling problems. See internal issue
            # b/347934471.
            requirements.append(f"pandas=={pandas.__version__}")
            requirements.append(f"pyarrow=={pyarrow.__version__}")
            requirements.append(f"numpy=={numpy.__version__}")

    if not requirements:
        return result

    for package in requirements:
        if not _package_existed(result, package):
            result.append(package)

    return sorted(result)


def routine_ref_to_string_for_query(routine_ref: bigquery.RoutineReference) -> str:
    # Deferred import to avoid circular dependency
    from bigframes.core.compile.sqlglot import sql as sg_sql

    return sg_sql.to_sql(
        sg_sql.qualified_identifier(
            routine_ref.project, routine_ref.dataset_id, routine_ref.routine_id
        )
    )


# Deprecated: Use CodeDef.stable_hash() instead.
def get_hash(def_, package_requirements=None):
    "Get hash (32 digits alphanumeric) of a function."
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
    def_copy = cloudpickle.loads(cloudpickle.dumps(def_))
    def_copy.__code__ = def_copy.__code__.replace(
        co_filename="bigframes_place_holder_filename"
    )

    def_repr = cloudpickle.dumps(def_copy, protocol=constants.PICKLE_PROTOCOL_VERSION)
    if package_requirements:
        for p in sorted(package_requirements):
            def_repr += p.encode()
    return hashlib.md5(def_repr).hexdigest()


def get_python_output_type_str_from_bigframes_metadata(
    metadata_text: str,
) -> Optional[str]:
    try:
        metadata_dict = json.loads(metadata_text)
    except (TypeError, json.decoder.JSONDecodeError):
        return None
    try:
        return metadata_dict["value"]["python_array_output_type"]
    except KeyError:
        return None


def get_python_output_type_from_bigframes_metadata(
    metadata_text: str,
) -> Optional[type]:
    output_type_str = get_python_output_type_str_from_bigframes_metadata(metadata_text)

    for (
        python_output_array_type
    ) in function_typing.RF_SUPPORTED_ARRAY_OUTPUT_PYTHON_TYPES:
        if python_output_array_type.__name__ == output_type_str:
            return list[python_output_array_type]  # type: ignore

    return None


def get_bigframes_metadata(*, python_output_type: Optional[type] = None) -> str:
    # Let's keep the actual metadata inside one level of nesting so that in
    # future we can use a top level key "version" (parallel to "value"), based
    # on which "value" can be interpreted according to the "version". The
    # absence of "version" should be interpreted as default version.
    inner_metadata = {}
    if typing.get_origin(python_output_type) is list:
        python_output_array_type = typing.get_args(python_output_type)[0]
        if (
            python_output_array_type
            in function_typing.RF_SUPPORTED_ARRAY_OUTPUT_PYTHON_TYPES
        ):
            inner_metadata["python_array_output_type"] = (
                python_output_array_type.__name__
            )

    metadata = {"value": inner_metadata}
    metadata_ser = json.dumps(metadata)

    # let's make sure the serialized value is deserializable
    if (
        get_python_output_type_from_bigframes_metadata(metadata_ser)
        != python_output_type
    ):
        raise bf_formatting.create_exception_with_feedback_link(
            ValueError, f"python_output_type {python_output_type} is not serializable."
        )

    return metadata_ser


def get_python_version(is_compat: bool = False) -> str:
    # Cloud Run functions use the 'compat' format (e.g., python311, see more
    # from https://cloud.google.com/functions/docs/runtime-support#python),
    # while managed functions use the standard format (e.g., python-3.11).
    major = sys.version_info.major
    minor = sys.version_info.minor
    return f"python{major}{minor}" if is_compat else f"python-{major}.{minor}"


def has_conflict_input_type(
    signature: inspect.Signature,
    input_types: Sequence[Any],
) -> bool:
    """Checks if the parameters have any conflict with the input_types."""
    params = list(signature.parameters.values())

    if len(params) != len(input_types):
        return True

    # Check for conflicts type hints.
    for i, param in enumerate(params):
        if param.annotation is not inspect.Parameter.empty:
            if param.annotation != input_types[i]:
                return True

    # No conflicts were found after checking all parameters.
    return False


def has_conflict_output_type(
    signature: inspect.Signature,
    output_type: Any,
) -> bool:
    """Checks if the return type annotation conflicts with the output_type."""
    return_annotation = signature.return_annotation

    if return_annotation is inspect.Parameter.empty:
        return False

    return return_annotation != output_type


def get_func_signature(
    func,
    input_types: type | Sequence[type] | None = None,
    output_type: type | None = None,
) -> func_specs.UdfSignature:
    # Add `eval_str = True` so that deferred annotations are turned into their
    # corresponding type objects.
    # https://docs.python.org/3/library/inspect.html#inspect.signature
    py_sig = resolve_signature(
        inspect.signature(func, eval_str=True),
        input_types,
        output_type,
    )
    return func_specs.UdfSignature.from_py_signature(py_sig)


def resolve_signature(
    py_sig: inspect.Signature,
    input_types: type | Sequence[type] | None = None,
    output_type: type | None = None,
) -> inspect.Signature:
    if input_types is not None:
        if not isinstance(input_types, collections.abc.Sequence):
            input_types = [input_types]
        if has_conflict_input_type(py_sig, input_types):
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
        if has_conflict_output_type(py_sig, output_type):
            msg = bfe.format_message(
                "Conflicting return type detected, using the one from the decorator."
            )
            warnings.warn(msg, category=bfe.FunctionConflictTypeHintWarning)
        py_sig = py_sig.replace(return_annotation=output_type)

    return py_sig
