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
