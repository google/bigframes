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

from collections.abc import Sequence
from typing import Any
from unittest import mock

import pandas as pd
import pytest

import bigframes.exceptions
from bigframes.core.indexes import Index, MultiIndex
from bigframes.testing import mocks


def test_index_rename(monkeypatch: pytest.MonkeyPatch):
    dataframe = mocks.create_dataframe(
        monkeypatch, data={"idx": [], "col": []}
    ).set_index("idx")
    index = dataframe.index
    assert index.name == "idx"
    renamed = index.rename("my_index_name")
    assert renamed.name == "my_index_name"


def test_index_rename_inplace_returns_none(monkeypatch: pytest.MonkeyPatch):
    dataframe = mocks.create_dataframe(
        monkeypatch, data={"idx": [], "col": []}
    ).set_index("idx")
    index = dataframe.index
    assert index.name == "idx"
    assert index.rename("my_index_name", inplace=True) is None

    # Make sure the linked DataFrame is updated, too.
    assert dataframe.index.name == "my_index_name"
    assert index.name == "my_index_name"


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_index_to_list(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    pd_index = pd.Index([1, 2, 3], name="my_index")
    df = mocks.create_dataframe(
        monkeypatch,
        data={"my_index": [1, 2, 3]},
    ).set_index("my_index")
    bf_index = df.index

    result = to_list_fn(bf_index)

    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_from_set_index_to_list(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    data: dict[str, Sequence[Any]] = {
        "dept": ["eng", "eng", "sales"],
        "level": ["L4", "L5", "L4"],
    }
    pd_index = pd.DataFrame(data).set_index(["dept", "level"]).index
    df = mocks.create_dataframe(monkeypatch, data=data).set_index(["dept", "level"])
    bf_index = df.index

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_from_tuples_to_list(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    tuples = [("eng", "L4"), ("sales", "L5")]
    pd_index = pd.MultiIndex.from_tuples(tuples, names=["dept", "level"])
    session = mocks.create_dataframe(monkeypatch)._session
    bf_index = MultiIndex.from_tuples(tuples, names=["dept", "level"], session=session)

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_from_arrays_to_list(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    arrays = [["eng", "sales"], ["L4", "L5"]]
    pd_index = pd.MultiIndex.from_arrays(arrays, names=["dept", "level"])
    session = mocks.create_dataframe(monkeypatch)._session
    bf_index = MultiIndex.from_arrays(arrays, names=["dept", "level"], session=session)

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_from_pandas_index_to_list(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    pd_index = pd.MultiIndex.from_tuples(
        [(1, "red"), (2, "blue")], names=["number", "color"]
    )
    session = mocks.create_dataframe(monkeypatch)._session
    bf_index = Index(pd_index, session=session)

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_from_groupby_to_list(to_list_fn):
    # polars_session requires optional polars (absent in unit_noextras) and
    # pandas >= 2.0 for PyArrow-backed MultiIndex levels.
    pytest.importorskip("polars")
    pytest.importorskip("pandas", minversion="2.0.0")
    from bigframes.testing import polars_session

    pd_df = pd.DataFrame(
        {
            "dept": ["eng", "eng", "sales", "sales"],
            "level": ["L4", "L5", "L4", "L5"],
            "salary": [100, 150, 90, 120],
        }
    )
    session = polars_session.TestSession()
    bf_df = session.read_pandas(pd_df)
    bf_index = bf_df.groupby(["dept", "level"]).sum().index
    pd_index = pd_df.groupby(["dept", "level"]).sum().index

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_to_list_three_levels_with_duplicates(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    data: dict[str, Sequence[Any]] = {
        "a": [1, 1, 2],
        "b": ["x", "x", "y"],
        "c": [True, True, False],
    }
    pd_index = pd.DataFrame(data).set_index(["a", "b", "c"]).index
    bf_index = (
        mocks.create_dataframe(monkeypatch, data=data).set_index(["a", "b", "c"]).index
    )

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_to_list_with_nulls(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    # StringDtype(storage="pyarrow") in MultiIndex is not supported until pandas 2.0.
    pytest.importorskip("pandas", minversion="2.0.0")
    arrays = [
        pd.Series([1, None, 2], dtype="Int64"),
        pd.Series(["x", "y", None], dtype="string[pyarrow]"),
    ]
    pd_index = pd.MultiIndex.from_arrays(arrays, names=["a", "b"])
    session = mocks.create_dataframe(monkeypatch)._session
    bf_index = MultiIndex.from_arrays(arrays, names=["a", "b"], session=session)

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == to_list_fn(pd_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_to_list_empty(monkeypatch: pytest.MonkeyPatch, to_list_fn):
    # Use Int64 levels rather than string[pyarrow] so this test also runs on pandas 1.5.3.
    arrays = [
        pd.Series([], dtype="Int64"),
        pd.Series([], dtype="Int64"),
    ]
    session = mocks.create_dataframe(monkeypatch)._session
    bf_index = MultiIndex.from_arrays(arrays, names=["a", "b"], session=session)

    result = to_list_fn(bf_index)

    assert isinstance(bf_index, MultiIndex)
    assert result == []


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(
            lambda idx, allow_large_results: idx.to_list(
                allow_large_results=allow_large_results
            ),
            id="to_list",
        ),
        pytest.param(
            lambda idx, allow_large_results: idx.tolist(
                allow_large_results=allow_large_results
            ),
            id="tolist",
        ),
    ],
)
@pytest.mark.parametrize("allow_large_results", [True, False, None])
def test_multiindex_to_list_allow_large_results(
    monkeypatch: pytest.MonkeyPatch,
    to_list_fn,
    allow_large_results: bool | None,
):
    pd_index = pd.MultiIndex.from_tuples([(1, "a"), (2, "b")], names=["a", "b"])
    bf_index = (
        mocks.create_dataframe(monkeypatch, data={"a": [1, 2], "b": ["a", "b"]})
        .set_index(["a", "b"])
        .index
    )
    mock_to_pandas = mock.Mock(return_value=pd_index)
    monkeypatch.setattr(bf_index, "to_pandas", mock_to_pandas)

    result = to_list_fn(bf_index, allow_large_results)

    assert result == [(1, "a"), (2, "b")]
    mock_to_pandas.assert_called_once_with(allow_large_results=allow_large_results)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(True), id="to_list"),
        pytest.param(lambda idx: idx.tolist(True), id="tolist"),
    ],
)
def test_multiindex_to_list_positional_arg_raises_type_error(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    bf_index = (
        mocks.create_dataframe(monkeypatch, data={"a": [1, 2], "b": ["x", "y"]})
        .set_index(["a", "b"])
        .index
    )

    # allow_large_results is keyword-only (*, allow_large_results=None).
    with pytest.raises(TypeError):
        to_list_fn(bf_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(ordered=False), id="to_list"),
        pytest.param(lambda idx: idx.tolist(ordered=False), id="tolist"),
    ],
)
def test_multiindex_to_list_unknown_kwarg_raises_type_error(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    bf_index = (
        mocks.create_dataframe(monkeypatch, data={"a": [1, 2], "b": ["x", "y"]})
        .set_index(["a", "b"])
        .index
    )

    with pytest.raises(TypeError):
        to_list_fn(bf_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_null_index_to_list_raises_null_index_error(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    df = mocks.create_dataframe(monkeypatch, data={"a": [1, 2]})
    # Construct an Index over a block with no index columns to simulate a NullIndex.
    null_index = Index(df._block.set_index([]))

    with pytest.raises(bigframes.exceptions.NullIndexError):
        to_list_fn(null_index)


@pytest.mark.parametrize(
    "to_list_fn",
    [
        pytest.param(lambda idx: idx.to_list(), id="to_list"),
        pytest.param(lambda idx: idx.tolist(), id="tolist"),
    ],
)
def test_multiindex_to_list_propagates_to_pandas_error(
    monkeypatch: pytest.MonkeyPatch, to_list_fn
):
    bf_index = (
        mocks.create_dataframe(monkeypatch, data={"a": [1, 2], "b": ["x", "y"]})
        .set_index(["a", "b"])
        .index
    )
    monkeypatch.setattr(
        bf_index,
        "to_pandas",
        mock.Mock(side_effect=RuntimeError("download limit exceeded")),
    )

    with pytest.raises(RuntimeError, match="download limit exceeded"):
        to_list_fn(bf_index)
