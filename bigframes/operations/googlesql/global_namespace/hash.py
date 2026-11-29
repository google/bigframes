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
# This file was generated from: scripts/data/sql-functions/global_namespace/hash.yaml
# by the script: scripts/generate_bigframes_bigquery.py

from __future__ import annotations

from typing import Literal, Union

import bigframes.core.col
import bigframes.core.googlesql
import bigframes.core.sentinels as sentinels
import bigframes.series as series
from bigframes import dtypes
from bigframes.operations import googlesql

_FARM_FINGERPRINT_OP = googlesql.GoogleSqlScalarOp(
    "FARM_FINGERPRINT",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.INT_DTYPE,
)
_MD5_OP = googlesql.GoogleSqlScalarOp(
    "MD5",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BYTES_DTYPE,
)
_SHA1_OP = googlesql.GoogleSqlScalarOp(
    "SHA1",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BYTES_DTYPE,
)
_SHA256_OP = googlesql.GoogleSqlScalarOp(
    "SHA256",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BYTES_DTYPE,
)
_SHA512_OP = googlesql.GoogleSqlScalarOp(
    "SHA512",
    args=(googlesql.ArgSpec(),),
    signature=lambda *args: dtypes.BYTES_DTYPE,
)


def farm_fingerprint(
    value: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], bytes, str],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Computes the fingerprint of a STRING or BYTES value using the FarmHash Fingerprint64 algorithm."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _FARM_FINGERPRINT_OP,
        value,
    )


def md5(
    input: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], bytes, str],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Computes the hash of a STRING or BYTES value using the MD5 algorithm."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _MD5_OP,
        input,
    )


def sha1(
    input: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], bytes, str],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Computes the hash of a STRING or BYTES value using the SHA-1 algorithm."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _SHA1_OP,
        input,
    )


def sha256(
    input: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], bytes, str],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Computes the hash of a STRING or BYTES value using the SHA-256 algorithm."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _SHA256_OP,
        input,
    )


def sha512(
    input: Union[
        series.Series,
        bigframes.core.col.Expression,
        Union[Literal[sentinels.Sentinel.ARGUMENT_DEFAULT], bytes, str],
    ],
) -> Union[series.Series, bigframes.core.col.Expression]:
    """Computes the hash of a STRING or BYTES value using the SHA-512 algorithm."""
    return bigframes.core.googlesql.apply_googlesql_scalar_op(
        _SHA512_OP,
        input,
    )
