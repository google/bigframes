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

import unittest.mock as mock

import pandas as pd
import pyarrow as pa
import pytest

import bigframes.bigquery as bbq
import bigframes.pandas as bpd
from bigframes import dtypes


def test_json_set_w_invalid_json_path_value_pairs():
    mock_series = mock.create_autospec(bpd.pandas.Series, instance=True)
    with pytest.raises(ValueError, match="Incorrect format"):
        bbq.json_set(mock_series, json_path_value_pairs=[("$.a", 1, 100)])  # type: ignore


def test_to_json_from_struct_polars(polars_session):
    struct_type = pd.ArrowDtype(
        pa.struct(
            [
                ("version", pa.int64()),
                ("project", pa.string()),
                ("nested", pa.struct([("z", pa.int64()), ("a", pa.string())])),
            ]
        )
    )
    s = bpd.Series(
        [
            {"version": 1, "project": "pandas", "nested": {"z": 9, "a": 'x"y'}},
            {"version": 2, "project": "numpy", "nested": None},
            None,
        ],
        dtype=struct_type,
        session=polars_session,
    )

    actual = bbq.to_json(s)
    expected = bpd.Series(
        [
            '{"nested":{"a":"x\\"y","z":9},"project":"pandas","version":1}',
            '{"nested":null,"project":"numpy","version":2}',
            None,
        ],
        dtype=dtypes.JSON_DTYPE,
        session=polars_session,
    )
    pd.testing.assert_series_equal(actual.to_pandas(), expected.to_pandas())


def test_to_json_from_array_polars(polars_session):
    arr_type = pd.ArrowDtype(
        pa.list_(pa.struct([("z", pa.int64()), ("a", pa.string())]))
    )
    s = bpd.Series(
        [
            [{"z": 1, "a": "hello"}, None],
            [],
            None,
        ],
        dtype=arr_type,
        session=polars_session,
    )

    actual = bbq.to_json(s)
    # BigFrames normalizes null arrays to empty arrays on ingestion.
    expected = bpd.Series(
        [
            '[{"a":"hello","z":1},null]',
            "[]",
            "[]",
        ],
        dtype=dtypes.JSON_DTYPE,
        session=polars_session,
    )
    pd.testing.assert_series_equal(actual.to_pandas(), expected.to_pandas())


def test_to_json_from_nested_json_not_implemented_polars(polars_session):
    from bigframes.core.compile.polars import PolarsCompiler

    df = bpd.DataFrame(
        {
            "payload": bpd.Series(
                ['{"a":1}'], dtype=dtypes.JSON_DTYPE, session=polars_session
            )
        },
        session=polars_session,
    )
    actual = bbq.to_json(bbq.struct(df))
    with pytest.raises(NotImplementedError, match="nested JSON"):
        PolarsCompiler().compile(actual._block.expr.node)


def test_to_json_from_float_polars(polars_session):
    s = bpd.Series([1, 2, None, 3], session=polars_session)
    actual = bbq.to_json(s)
    expected = bpd.Series(
        ["1.0", "2.0", None, "3.0"],
        dtype=dtypes.JSON_DTYPE,
        session=polars_session,
    )
    pd.testing.assert_series_equal(actual.to_pandas(), expected.to_pandas())


def test_to_json_string_from_float_polars(polars_session):
    # Use read_arrow so IEEE 754 NaN is preserved separately from SQL NULL.
    tbl = pa.table(
        {
            "x": pa.array(
                [
                    1.0,
                    2.0,
                    None,
                    3.0,
                    0.0,
                    -0.0,
                    -1.0,
                    2.5,
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                ],
                type=pa.float64(),
            )
        }
    )
    s = polars_session.read_arrow(tbl)["x"]
    actual = bbq.to_json_string(s)
    expected = bpd.Series(
        [
            "1",
            "2",
            "null",
            "3",
            "0",
            "-0",
            "-1",
            "2.5",
            '"NaN"',
            '"Infinity"',
            '"-Infinity"',
        ],
        dtype=dtypes.STRING_DTYPE,
        name="x",
        session=polars_session,
    )
    pd.testing.assert_series_equal(actual.to_pandas(), expected.to_pandas())
