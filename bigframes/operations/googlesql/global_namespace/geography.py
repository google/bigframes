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
#
# DO NOT MODIFY THIS FILE DIRECTLY.
# This file was generated from: scripts/data/sql-functions/global_namespace/geography.yaml
# by the script: scripts/generate_bigframes_bigquery.py

from __future__ import annotations

from typing import Any, Literal

import bigframes.core.col
import bigframes.core.googlesql
import bigframes.core.sentinels as sentinels
import bigframes.series as series
from bigframes import dtypes
from bigframes.operations import googlesql

_ST_ASBINARY_OP = googlesql.GoogleSqlScalarOp(
    "ST_ASBINARY",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BYTES_DTYPE,
)
_ST_ASTEXT_OP = googlesql.GoogleSqlScalarOp(
    "ST_ASTEXT",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.STRING_DTYPE,
)
_ST_DIMENSION_OP = googlesql.GoogleSqlScalarOp(
    "ST_DIMENSION",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.INT_DTYPE,
)
_ST_ISEMPTY_OP = googlesql.GoogleSqlScalarOp(
    "ST_ISEMPTY",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BOOL_DTYPE,
)
_ST_X_OP = googlesql.GoogleSqlScalarOp(
    "ST_X",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.FLOAT_DTYPE,
)
_ST_Y_OP = googlesql.GoogleSqlScalarOp(
    "ST_Y",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.FLOAT_DTYPE,
)


def st_asbinary(
    geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Converts a GEOGRAPHY value to a BYTES WKB geography value."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_ASBINARY_OP,
        geography_expression,
    )


def st_astext(
    geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Converts a GEOGRAPHY value to a STRING WKT geography value."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_ASTEXT_OP,
        geography_expression,
    )


def st_dimension(
    geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Gets the dimension of the highest-dimensional element in a GEOGRAPHY value."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_DIMENSION_OP,
        geography_expression,
    )


def st_isempty(
    geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Checks if a GEOGRAPHY value is empty."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_ISEMPTY_OP,
        geography_expression,
    )


def st_x(
    point_geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Gets the longitude from a point GEOGRAPHY value."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_X_OP,
        point_geography_expression,
    )


def st_y(
    point_geography_expression: series.Series
    | bigframes.core.col.Expression
    | Any
    | Literal[sentinels.Sentinel.ARGUMENT_DEFAULT],
) -> series.Series | bigframes.core.col.Expression:
    """Gets the latitude from a point GEOGRAPHY value."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _ST_Y_OP,
        point_geography_expression,
    )
