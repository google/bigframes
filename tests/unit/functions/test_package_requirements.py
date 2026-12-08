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

from unittest.mock import patch

import pytest

import bigframes.exceptions as bfe
from bigframes.functions import package_requirements


@patch("bigframes.functions.package_requirements.numpy.__version__", "1.24.4")
@patch("bigframes.functions.package_requirements.pyarrow.__version__", "14.0.1")
@patch("bigframes.functions.package_requirements.pandas.__version__", "2.0.3")
@patch("bigframes.functions.package_requirements.cloudpickle.__version__", "2.2.1")
def test_resolve_is_row_processor_with_versions():
    result = package_requirements.resolve(is_row_processor=True)

    assert result == [
        "cloudpickle==2.2.1",
        "numpy==1.24.4",
        "pandas==2.0.3",
        "pyarrow==14.0.1",
    ]


@patch("bigframes.functions.package_requirements.cloudpickle.__version__", "2.2.1")
def test_resolve_ignore_version_warns():
    with pytest.warns(bfe.FunctionPackageVersionWarning):
        result = package_requirements.resolve(
            is_row_processor=True, ignore_package_version=True
        )

    assert result == ["cloudpickle==2.2.1", "numpy", "pandas", "pyarrow"]


def test_resolve_capture_references_false_returns_empty():
    result = package_requirements.resolve(capture_references=False)

    assert result == []


@patch("bigframes.functions.package_requirements.numpy.__version__", "1.24.4")
@patch("bigframes.functions.package_requirements.pyarrow.__version__", "14.0.1")
@patch("bigframes.functions.package_requirements.pandas.__version__", "2.0.3")
def test_resolve_row_processor_without_capture_references():
    result = package_requirements.resolve(
        is_row_processor=True, capture_references=False
    )

    assert result == ["numpy==1.24.4", "pandas==2.0.3", "pyarrow==14.0.1"]


@patch("bigframes.functions.package_requirements.numpy.__version__", "1.24.4")
@patch("bigframes.functions.package_requirements.pyarrow.__version__", "14.0.1")
@patch("bigframes.functions.package_requirements.pandas.__version__", "2.0.3")
@patch("bigframes.functions.package_requirements.cloudpickle.__version__", "2.2.1")
def test_resolve_non_overlapping_packages():
    initial_packages = ["scikit-learn==1.3.0", "xgboost"]

    result = package_requirements.resolve(
        package_requirements=initial_packages, is_row_processor=True
    )

    assert result == [
        "cloudpickle==2.2.1",
        "numpy==1.24.4",
        "pandas==2.0.3",
        "pyarrow==14.0.1",
        "scikit-learn==1.3.0",
        "xgboost",
    ]


@patch("bigframes.functions.package_requirements.numpy.__version__", "1.24.4")
@patch("bigframes.functions.package_requirements.pyarrow.__version__", "14.0.1")
@patch("bigframes.functions.package_requirements.pandas.__version__", "2.0.3")
@patch("bigframes.functions.package_requirements.cloudpickle.__version__", "2.2.1")
def test_resolve_preserves_overlapping_packages():
    initial_packages = ["pandas==1.5.3", "numpy"]

    result = package_requirements.resolve(
        package_requirements=initial_packages, is_row_processor=True
    )

    assert result == [
        "cloudpickle==2.2.1",
        "numpy",
        "pandas==1.5.3",
        "pyarrow==14.0.1",
    ]


@patch("bigframes.functions.package_requirements.cloudpickle.__version__", "2.2.1")
def test_resolve_preserves_existing_cloudpickle():
    initial_packages = ["cloudpickle==2.0.0"]

    result = package_requirements.resolve(package_requirements=initial_packages)

    assert result == ["cloudpickle==2.0.0"]


@pytest.mark.parametrize(
    ("existing_reqs", "candidate", "expected"),
    [
        pytest.param(["pandas==1.0", "numpy"], "pandas==1.0", True, id="exact_match"),
        pytest.param(
            ["pandas==1.0", "numpy"], "pandas==2.0", True, id="different_version"
        ),
        pytest.param(["pandas==1.0", "numpy"], "numpy", True, id="unpinned_match"),
        pytest.param(["Pandas==1.0"], "pandas", True, id="case_insensitive"),
        pytest.param(
            ["scikit_learn==1.3.0"], "scikit-learn", True, id="separator_normalization"
        ),
        pytest.param(["pandas==1.0", "numpy"], "xgboost", False, id="not_present"),
        pytest.param([], "pandas", False, id="empty_list"),
    ],
)
def test_package_exists(existing_reqs: list[str], candidate: str, expected: bool):
    actual = package_requirements._package_exists(existing_reqs, candidate)

    assert actual is expected


@pytest.mark.parametrize(
    "valid_reqs",
    [
        pytest.param(["pandas"], id="bare_package"),
        pytest.param(["pandas>=2.0.0,<3.0"], id="version_range"),
        pytest.param(["scikit-learn==1.3.0", "xgboost"], id="multiple_packages"),
        pytest.param(
            ['requests[security]>=2.28; python_version >= "3.10"'],
            id="extras_and_marker",
        ),
    ],
)
def test_validate_accepts_valid_pep508(valid_reqs: list[str]):
    result = package_requirements.validate(valid_reqs)

    assert result is None


@pytest.mark.parametrize(
    ("bad_req", "match"),
    [
        pytest.param("", "empty string", id="empty"),
        pytest.param(
            "--extra-index-url https://example.com", "pip options/flags", id="pip_flag"
        ),
        pytest.param(
            "  -r requirements.txt", "pip options/flags", id="leading_space_flag"
        ),
        pytest.param(
            "pandas\n--extra-index-url https://example.com",
            "line breaks",
            id="newline",
        ),
        pytest.param("pandas\r\nnumpy", "line breaks", id="crlf"),
        pytest.param(
            "pandas; extra == 'a\u2028--extra-index-url=https://example.com\u2028b'",
            "line breaks",
            id="unicode_line_separator",
        ),
        pytest.param(
            "pandas; extra == 'a\u2029--extra-index-url=https://example.com\u2029b'",
            "line breaks",
            id="unicode_paragraph_separator",
        ),
        pytest.param(
            "pandas; extra == 'a\x0b--extra-index-url=https://example.com\x0bb'",
            "line breaks",
            id="vertical_tab",
        ),
        pytest.param(
            "pandas; extra == 'a\x85--extra-index-url=https://example.com\x85b'",
            "line breaks",
            id="nel",
        ),
        pytest.param(
            "pandas; extra == 'a\x00b'",
            "null bytes",
            id="null_byte",
        ),
        pytest.param(
            "pandas; extra == 'a\\'",
            "Invalid package requirement",
            id="unterminated_marker_escape",
        ),
        pytest.param(
            "requests @ https://example.com/pkg.whl",
            "direct URL",
            id="direct_url",
        ),
        pytest.param(
            "requests @ https://example.com/a\n--extra-index-url=https://example.com",
            "line breaks",
            id="direct_url_with_newline",
        ),
        pytest.param(
            "pandas''' ; DROP TABLE t; --",
            "Invalid package requirement",
            id="sql_payload",
        ),
    ],
)
def test_validate_rejects_unsafe_entries(bad_req: str, match: str):
    with pytest.raises(ValueError, match=match):
        package_requirements.validate([bad_req])


@pytest.mark.parametrize(
    "bare_input",
    [
        pytest.param("pandas", id="string"),
        pytest.param(b"pandas", id="bytes"),
    ],
)
def test_validate_rejects_bare_string_or_bytes(
    bare_input: str | bytes,
):
    with pytest.raises(TypeError, match="sequence of strings"):
        package_requirements.validate(bare_input)  # type: ignore[arg-type]


def test_resolve_validates_when_capture_references_false():
    with pytest.raises(ValueError, match="pip options/flags"):
        package_requirements.resolve(
            package_requirements=["--extra-index-url https://example.com"],
            is_row_processor=False,
            capture_references=False,
        )
