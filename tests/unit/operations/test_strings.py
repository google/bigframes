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

import re
from typing import Generator

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pandas.api import extensions as pd_ext

import bigframes
import bigframes.dataframe as bfd
import bigframes.series as bfs
from bigframes.testing.utils import assert_frame_equal, assert_series_equal


@pytest.fixture(scope="module")
def session() -> Generator[bigframes.Session, None, None]:
    pytest.importorskip("polars")
    from bigframes.testing import polars_session

    session = polars_session.TestSession()
    with bigframes.core.global_session._GlobalSessionContext(session):
        yield session


@pytest.mark.parametrize(
    ("na", "expected_na"),
    [
        (False, False),
        (True, True),
        (np.bool_(False), False),
        (pa.scalar(False), False),
        (pa.scalar(True), True),
        (None, pd.NA),
        (pd.NA, pd.NA),
        (pd_ext.no_default, pd.NA),
        (np.nan, pd.NA),
        (np.float32("nan"), pd.NA),
        (pa.scalar(None), pd.NA),
    ],
)
def test_series_str_contains_na(session: bigframes.Session, na, expected_na):
    pd_s = pd.Series(
        ["python|pandas", "java|spring", None, ""],
        name="tags",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_s = bfs.Series(pd_s, session=session)
    expected = pd.Series(
        [True, False, expected_na, False],
        name="tags",
        dtype=pd.BooleanDtype(),
    )

    bf_result = bf_s.str.contains("python", na=na).to_pandas()

    assert_series_equal(bf_result, expected)


@pytest.mark.parametrize(
    ("na", "expected_na"),
    [
        (1, ValueError),
        (1.0, ValueError),
        ("missing", ValueError),
        ([False], ValueError),
        (pd.NaT, ValueError),
        (pa.scalar(0), ValueError),
        (pa.scalar(np.nan), ValueError),
    ],
)
def test_series_str_contains_invalid_na_raises(
    session: bigframes.Session, na, expected_na
):
    bf_s = bfs.Series(
        pd.Series(["python", None], dtype=pd.StringDtype("pyarrow")),
        session=session,
    )
    expected_msg = (
        "na must be None, pd.NA, np.nan, True, False, "
        f"or a boolean/null pyarrow.Scalar; got {type(na).__name__}"
    )

    with pytest.raises(expected_na, match=re.escape(expected_msg)):
        bf_s.str.contains("python", na=na)


@pytest.mark.parametrize(
    ("pat", "case", "regex", "na", "expected"),
    [
        pytest.param(
            "PYTHON", False, True, False, [True, False, False, False], id="case_false"
        ),
        pytest.param(
            "C++",
            True,
            False,
            True,
            [False, False, True, True],
            id="regex_false_na_true",
        ),
    ],
)
def test_series_str_contains_na_case_and_regex(
    session: bigframes.Session, pat, case, regex, na, expected
):
    pd_s = pd.Series(
        ["python|pandas", "java|spring", None, "C++"],
        name="tags",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_s = bfs.Series(pd_s, session=session)
    expected_series = pd.Series(expected, name="tags", dtype=pd.BooleanDtype())

    bf_result = bf_s.str.contains(pat, case=case, na=na, regex=regex).to_pandas()

    assert_series_equal(bf_result, expected_series)


def test_series_str_contains_na_positional(session: bigframes.Session):
    pd_s = pd.Series(["ok\npython", "java", None], dtype=pd.StringDtype("pyarrow"))
    bf_s = bfs.Series(pd_s, session=session)
    expected = pd.Series([True, False, False], dtype=pd.BooleanDtype())

    bf_result = bf_s.str.contains(r"^PYTHON", False, re.MULTILINE, False).to_pandas()

    assert_series_equal(bf_result, expected)


def test_series_str_contains_na_filter(session: bigframes.Session):
    pd_df = pd.DataFrame(
        {
            "tags": pd.Series(
                ["python|pandas", "java|spring", None, ""],
                dtype=pd.StringDtype("pyarrow"),
            )
        }
    )
    bf_df = bfd.DataFrame(pd_df, session=session)

    result = bf_df[bf_df["tags"].str.contains("python", na=False)].to_pandas()

    assert_frame_equal(result, pd_df.iloc[[0]], check_index_type=False)


def test_series_str_contains_na_filter_inverted(session: bigframes.Session):
    pd_df = pd.DataFrame(
        {
            "tags": pd.Series(
                ["python|pandas", "java|spring", None, ""],
                dtype=pd.StringDtype("pyarrow"),
            )
        }
    )
    bf_df = bfd.DataFrame(pd_df, session=session)

    result = bf_df[~bf_df["tags"].str.contains("python", na=False)].to_pandas()

    assert_frame_equal(result, pd_df.iloc[[1, 2, 3]], check_index_type=False)


@pytest.mark.parametrize(
    ("na", "expected"),
    [
        (False, [True, False, False]),
        (True, [True, False, True]),
        (None, [True, False, pd.NA]),
        (pa.scalar(False), [True, False, False]),
        (pa.scalar(None), [True, False, pd.NA]),
    ],
)
def test_index_str_contains_na(session: bigframes.Session, na, expected):
    pd_idx = pd.Index(
        ["vip_001", "std_042", None],
        name="customer_id",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_idx = bfd.DataFrame(pd.DataFrame(index=pd_idx), session=session).index
    expected_idx = pd.Index(expected, name="customer_id", dtype=pd.BooleanDtype())

    bf_result = bf_idx.str.contains("vip", na=na).to_pandas()

    pd.testing.assert_index_equal(bf_result, expected_idx)


@pytest.mark.parametrize(
    ("method", "pat", "expected_second"),
    [
        pytest.param("match", "py", False, id="match"),
        pytest.param("fullmatch", r"python\|pandas", False, id="fullmatch"),
        pytest.param("startswith", "python", False, id="startswith"),
        pytest.param("startswith", ("python", "java"), True, id="startswith_tuple"),
        pytest.param("endswith", "pandas", False, id="endswith"),
        pytest.param("endswith", ("pandas", "spring"), True, id="endswith_tuple"),
    ],
)
@pytest.mark.parametrize(
    ("na", "expected_na"),
    [
        pytest.param(False, False, id="false"),
        pytest.param(True, True, id="true"),
        pytest.param(None, pd.NA, id="none"),
        pytest.param(pd.NA, pd.NA, id="pd_na"),
        pytest.param(pa.scalar(False), False, id="pa_false"),
        pytest.param(pa.scalar(None), pd.NA, id="pa_null"),
    ],
)
def test_series_str_predicate_na(
    session: bigframes.Session, method, pat, expected_second, na, expected_na
):
    pd_s = pd.Series(
        ["python|pandas", "java|spring", None, ""],
        name="tags",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_s = bfs.Series(pd_s, session=session)
    expected = pd.Series(
        [True, expected_second, expected_na, False],
        name="tags",
        dtype=pd.BooleanDtype(),
    )

    bf_result = getattr(bf_s.str, method)(pat, na=na).to_pandas()

    assert_series_equal(bf_result, expected)


@pytest.mark.parametrize("method", ["match", "fullmatch", "startswith", "endswith"])
@pytest.mark.parametrize(
    ("na", "expected_exc"),
    [
        pytest.param(1, ValueError, id="int"),
        pytest.param("missing", ValueError, id="str"),
    ],
)
def test_series_str_predicate_invalid_na_raises(
    session: bigframes.Session, method, na, expected_exc
):
    bf_s = bfs.Series(
        pd.Series(["python", None], dtype=pd.StringDtype("pyarrow")),
        session=session,
    )
    expected_msg = (
        "na must be None, pd.NA, np.nan, True, False, "
        f"or a boolean/null pyarrow.Scalar; got {type(na).__name__}"
    )

    with pytest.raises(expected_exc, match=re.escape(expected_msg)):
        getattr(bf_s.str, method)("python", na=na)


@pytest.mark.parametrize(
    ("method", "pat", "case", "flags", "na", "expected"),
    [
        pytest.param(
            "match",
            "python",
            False,
            re.MULTILINE,
            False,
            [False, True, True, False],
            id="match_case_false_multiline_na_false",
        ),
        pytest.param(
            "fullmatch",
            "python",
            False,
            re.MULTILINE,
            True,
            [False, False, True, True],
            id="fullmatch_case_false_multiline_na_true",
        ),
    ],
)
def test_series_str_match_fullmatch_na_case_and_flags(
    session: bigframes.Session, method, pat, case, flags, na, expected
):
    pd_s = pd.Series(
        ["ok\nPYTHON", "PYTHON\nok", "PYTHON", None],
        name="tags",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_s = bfs.Series(pd_s, session=session)
    expected_series = pd.Series(expected, name="tags", dtype=pd.BooleanDtype())

    bf_result = getattr(bf_s.str, method)(
        pat, case=case, flags=flags, na=na
    ).to_pandas()

    assert_series_equal(bf_result, expected_series)


@pytest.mark.parametrize(
    ("method", "args", "expected"),
    [
        pytest.param(
            "match",
            ("python", False, re.MULTILINE, False),
            [False, True, False],
            id="match",
        ),
        pytest.param(
            "fullmatch",
            ("python", False, re.MULTILINE, True),
            [False, True, True],
            id="fullmatch",
        ),
        pytest.param(
            "startswith",
            ("PY", False),
            [False, True, False],
            id="startswith",
        ),
        pytest.param(
            "endswith",
            ("ON", True),
            [False, True, True],
            id="endswith",
        ),
    ],
)
def test_series_str_predicate_na_positional(
    session: bigframes.Session, method, args, expected
):
    pd_s = pd.Series(["ok\npython", "PYTHON", None], dtype=pd.StringDtype("pyarrow"))
    bf_s = bfs.Series(pd_s, session=session)
    expected_series = pd.Series(expected, dtype=pd.BooleanDtype())

    bf_result = getattr(bf_s.str, method)(*args).to_pandas()

    assert_series_equal(bf_result, expected_series)


@pytest.mark.parametrize(
    ("method", "na", "expected"),
    [
        pytest.param("match", False, [True, True, False, True], id="match_false"),
        pytest.param("match", True, [True, True, True, True], id="match_true"),
        pytest.param(
            "fullmatch", False, [False, False, False, True], id="fullmatch_false"
        ),
        pytest.param(
            "fullmatch", True, [False, False, True, True], id="fullmatch_true"
        ),
        pytest.param(
            "startswith", False, [True, True, False, True], id="startswith_false"
        ),
        pytest.param(
            "startswith", True, [True, True, True, True], id="startswith_true"
        ),
        pytest.param("endswith", False, [True, True, False, True], id="endswith_false"),
        pytest.param("endswith", True, [True, True, True, True], id="endswith_true"),
    ],
)
def test_series_str_predicate_empty_string_na(
    session: bigframes.Session, method, na, expected
):
    pd_s = pd.Series(["python", "java", None, ""], dtype=pd.StringDtype("pyarrow"))
    bf_s = bfs.Series(pd_s, session=session)
    expected_series = pd.Series(expected, dtype=pd.BooleanDtype())

    bf_result = getattr(bf_s.str, method)("", na=na).to_pandas()

    assert_series_equal(bf_result, expected_series)


@pytest.mark.parametrize("method", ["match", "fullmatch", "startswith", "endswith"])
@pytest.mark.parametrize(
    ("na", "expected"),
    [
        pytest.param(None, [pd.NA, pd.NA], id="none"),
        pytest.param(False, [False, False], id="false"),
        pytest.param(True, [True, True], id="true"),
    ],
)
def test_series_str_predicate_na_all_null(
    session: bigframes.Session, method, na, expected
):
    pd_s = pd.Series([None, None], dtype=pd.StringDtype("pyarrow"))
    bf_s = bfs.Series(pd_s, session=session)
    expected_series = pd.Series(expected, dtype=pd.BooleanDtype())

    bf_result = getattr(bf_s.str, method)("py", na=na).to_pandas()

    assert_series_equal(bf_result, expected_series)


@pytest.mark.parametrize(
    ("method", "pat"),
    [
        pytest.param("match", "py", id="match"),
        pytest.param("fullmatch", r"python\|pandas", id="fullmatch"),
        pytest.param("startswith", "python", id="startswith"),
        pytest.param("endswith", "pandas", id="endswith"),
    ],
)
@pytest.mark.parametrize(
    ("na", "expected_rows"),
    [
        pytest.param(False, [0], id="na_false"),
        pytest.param(True, [0, 2], id="na_true"),
    ],
)
def test_series_str_predicate_na_filter(
    session: bigframes.Session, method, pat, na, expected_rows
):
    pd_df = pd.DataFrame(
        {
            "tags": pd.Series(
                ["python|pandas", "java|spring", None, ""],
                dtype=pd.StringDtype("pyarrow"),
            )
        }
    )
    bf_df = bfd.DataFrame(pd_df, session=session)

    result = bf_df[getattr(bf_df["tags"].str, method)(pat, na=na)].to_pandas()

    assert_frame_equal(result, pd_df.iloc[expected_rows], check_index_type=False)


@pytest.mark.parametrize(
    ("method", "pat"),
    [
        pytest.param("match", "py", id="match"),
        pytest.param("fullmatch", r"python\|pandas", id="fullmatch"),
        pytest.param("startswith", "python", id="startswith"),
        pytest.param("endswith", "pandas", id="endswith"),
    ],
)
@pytest.mark.parametrize(
    ("na", "expected_rows"),
    [
        pytest.param(False, [1, 2, 3], id="na_false"),
        pytest.param(True, [1, 3], id="na_true"),
    ],
)
def test_series_str_predicate_na_filter_inverted(
    session: bigframes.Session, method, pat, na, expected_rows
):
    pd_df = pd.DataFrame(
        {
            "tags": pd.Series(
                ["python|pandas", "java|spring", None, ""],
                dtype=pd.StringDtype("pyarrow"),
            )
        }
    )
    bf_df = bfd.DataFrame(pd_df, session=session)

    result = bf_df[~getattr(bf_df["tags"].str, method)(pat, na=na)].to_pandas()

    assert_frame_equal(result, pd_df.iloc[expected_rows], check_index_type=False)


@pytest.mark.parametrize(
    ("method", "pat"),
    [
        pytest.param("match", "vip", id="match"),
        pytest.param("fullmatch", r"vip_\d+", id="fullmatch"),
        pytest.param("startswith", "vip", id="startswith"),
        pytest.param("endswith", "001", id="endswith"),
    ],
)
@pytest.mark.parametrize(
    ("na", "expected"),
    [
        pytest.param(False, [True, False, False], id="false"),
        pytest.param(True, [True, False, True], id="true"),
        pytest.param(None, [True, False, pd.NA], id="none"),
        pytest.param(pa.scalar(False), [True, False, False], id="pa_false"),
        pytest.param(pa.scalar(None), [True, False, pd.NA], id="pa_null"),
    ],
)
def test_index_str_predicate_na(session: bigframes.Session, method, pat, na, expected):
    pd_idx = pd.Index(
        ["vip_001", "std_042", None],
        name="customer_id",
        dtype=pd.StringDtype("pyarrow"),
    )
    bf_idx = bfd.DataFrame(pd.DataFrame(index=pd_idx), session=session).index
    expected_idx = pd.Index(expected, name="customer_id", dtype=pd.BooleanDtype())

    bf_result = getattr(bf_idx.str, method)(pat, na=na).to_pandas()

    pd.testing.assert_index_equal(bf_result, expected_idx)
