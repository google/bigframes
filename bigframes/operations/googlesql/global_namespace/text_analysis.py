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
# This file was generated from: scripts/data/sql-functions/global_namespace/text_analysis.yaml
# by the script: scripts/generate_bigframes_bigquery.py

from __future__ import annotations

from typing import Any, Literal, Union

import bigframes.core.col
import bigframes.core.googlesql
import bigframes.core.sentinels as sentinels
import bigframes.series as series
from bigframes import dtypes
from bigframes.operations import googlesql

_BAG_OF_WORDS_OP = googlesql.GoogleSqlScalarOp(
    "BAG_OF_WORDS",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.list_type(
        dtypes.struct_type([("term", dtypes.STRING_DTYPE), ("count", dtypes.INT_DTYPE)])
    ),
)
_TEXT_ANALYZE_OP = googlesql.GoogleSqlScalarOp(
    "TEXT_ANALYZE",
    args=(
        googlesql.ArgSpec(),
        googlesql.ArgSpec(arg_name="analyzer", optional=True),
        googlesql.ArgSpec(arg_name="analyzer_options", optional=True),
    ),
    signature=lambda *args: dtypes.list_type(dtypes.STRING_DTYPE),
)


def bag_of_words(
    tokenized_document: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Any, Literal[sentinels.Sentinel.ARGUMENT_DEFAULT]],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Gets the frequency of each term (token) in a tokenized document."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _BAG_OF_WORDS_OP,
        tokenized_document,
    )


def text_analyze(
    text: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], str],
    ],
    analyzer: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], str],
    ] = sentinels.Sentinel.ARGUMENT_DEFAULT,
    analyzer_options: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], str],
    ] = sentinels.Sentinel.ARGUMENT_DEFAULT,
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Extracts terms (tokens) from text and converts them into a tokenized document."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _TEXT_ANALYZE_OP,
        text,
        analyzer,
        analyzer_options,
    )
