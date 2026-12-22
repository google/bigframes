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

from unittest import mock

import pandas as pd
import pytest

from bigframes.core.groupby.dataframe_group_by import (
    _MAX_SUGGESTED_MISSING_KEYS,
    DataFrameGroupBy,
)


def test_groupby_getitem_transposition_suggestion():
    blk = mock.MagicMock()
    blk.column_labels = pd.Index(["float64_col", "int64_col", "bool_col", "string_col"])
    blk.value_columns = ["c0", "c1", "c2", "c3"]
    gb = DataFrameGroupBy(blk, by_col_ids=["c0"])

    with pytest.raises(
        KeyError,
        match=r"Columns not found: 'int64_ocl'\. Did you mean 'int64_col'\?",
    ):
        gb["int64_ocl"]


@pytest.mark.parametrize(
    "column_labels,value_columns,by_col_ids",
    [
        pytest.param(pd.Index([0, 1, 2]), ["c0", "c1", "c2"], ["c0"], id="int_cols"),
        pytest.param(
            pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]),
            ["c0", "c1"],
            ["c0"],
            id="multiindex_cols",
        ),
        pytest.param(pd.Index([]), [], [], id="empty_cols"),
    ],
)
def test_groupby_getitem_missing_key_non_string_or_empty_columns_raises_keyerror(
    column_labels, value_columns, by_col_ids
):
    blk = mock.MagicMock()
    blk.column_labels = column_labels
    blk.value_columns = value_columns
    gb = DataFrameGroupBy(blk, by_col_ids=by_col_ids)

    with pytest.raises(KeyError, match=r"^\"Columns not found: 'missing'\.\"$"):
        gb["missing"]


def test_groupby_getitem_mixed_none_and_string_columns_skips_non_strings():
    blk = mock.MagicMock()
    blk.column_labels = pd.Index([None, "value_col"])
    blk.value_columns = ["c0", "c1"]
    gb = DataFrameGroupBy(blk, by_col_ids=["c0"])

    with pytest.raises(
        KeyError,
        match=r"Columns not found: 'valeu_col'\. Did you mean 'value_col'\?",
    ):
        gb["valeu_col"]


def test_groupby_getitem_many_bad_keys_omits_suggestions():
    blk = mock.MagicMock()
    blk.column_labels = pd.Index(["col_a", "col_b"])
    blk.value_columns = ["c0", "c1"]
    gb = DataFrameGroupBy(blk, by_col_ids=["c0"])

    at_limit = [f"bad_{i}" for i in range(_MAX_SUGGESTED_MISSING_KEYS)]
    with pytest.raises(KeyError) as exc_at_limit:
        gb[at_limit]
    assert "Did you mean" in str(exc_at_limit.value)

    over_limit = [f"bad_{i}" for i in range(_MAX_SUGGESTED_MISSING_KEYS + 1)]
    with pytest.raises(KeyError) as exc_over_limit:
        gb[over_limit]
    assert "Columns not found:" in str(exc_over_limit.value)
    assert "Did you mean" not in str(exc_over_limit.value)
