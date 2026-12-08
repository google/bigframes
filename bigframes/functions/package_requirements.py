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

import warnings
from collections.abc import Sequence

import cloudpickle
import numpy
import pandas
import pyarrow
from packaging import requirements as pkg_reqs
from packaging import utils as pkg_utils

import bigframes.exceptions as bfe


def validate(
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
            parsed = pkg_reqs.Requirement(req)
        except (pkg_reqs.InvalidRequirement, SyntaxError) as exc:
            raise ValueError(f"Invalid package requirement {req!r}: {exc}") from exc
        if parsed.url is not None:
            raise ValueError(
                f"Invalid package requirement {req!r}: direct URL references are not allowed."
            )


def _package_exists(package_requirements: Sequence[str], package: str) -> bool:
    """Check if a package (regardless of version) exists in a given list."""
    if not package_requirements:
        return False

    return pkg_utils.canonicalize_name(pkg_reqs.Requirement(package).name) in {
        pkg_utils.canonicalize_name(pkg_reqs.Requirement(req).name)
        for req in package_requirements
    }


def resolve(
    package_requirements: Sequence[str] = (),
    is_row_processor: bool = False,
    capture_references: bool = True,
    ignore_package_version: bool = False,
) -> list[str]:
    validate(package_requirements)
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
        if not _package_exists(result, package):
            result.append(package)

    return sorted(result)
