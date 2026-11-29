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

import pytest

import bigframes.bigquery as bbq
import bigframes.core.col
import bigframes.core.compile.sqlglot.testing
import bigframes.core.expression as ex
import bigframes.operations.googlesql.global_namespace.hash as hash_op

pytest.importorskip("pytest_snapshot")


def test_farm_fingerprint_expression(snapshot):
    # Call the function with literals or col() expressions
    result = bbq.farm_fingerprint(
        "test",
    )

    # Verify result is a col Expression
    assert isinstance(result, bigframes.core.col.Expression)

    # Verify the internal expression structure
    expr = result._value
    assert isinstance(expr, ex.OpExpression)
    assert expr.op == hash_op._FARM_FINGERPRINT_OP

    # Verify arguments
    assert len(expr.inputs) == 1
    assert isinstance(expr.inputs[0], ex.ScalarConstantExpression)

    snippet = bigframes.core.compile.sqlglot.testing.to_sql_snippet(result)
    snapshot.assert_match(snippet + "\n", "out.sql")


def test_md5_expression(snapshot):
    # Call the function with literals or col() expressions
    result = bbq.md5(
        "test",
    )

    # Verify result is a col Expression
    assert isinstance(result, bigframes.core.col.Expression)

    # Verify the internal expression structure
    expr = result._value
    assert isinstance(expr, ex.OpExpression)
    assert expr.op == hash_op._MD5_OP

    # Verify arguments
    assert len(expr.inputs) == 1
    assert isinstance(expr.inputs[0], ex.ScalarConstantExpression)

    snippet = bigframes.core.compile.sqlglot.testing.to_sql_snippet(result)
    snapshot.assert_match(snippet + "\n", "out.sql")


def test_sha1_expression(snapshot):
    # Call the function with literals or col() expressions
    result = bbq.sha1(
        "test",
    )

    # Verify result is a col Expression
    assert isinstance(result, bigframes.core.col.Expression)

    # Verify the internal expression structure
    expr = result._value
    assert isinstance(expr, ex.OpExpression)
    assert expr.op == hash_op._SHA1_OP

    # Verify arguments
    assert len(expr.inputs) == 1
    assert isinstance(expr.inputs[0], ex.ScalarConstantExpression)

    snippet = bigframes.core.compile.sqlglot.testing.to_sql_snippet(result)
    snapshot.assert_match(snippet + "\n", "out.sql")


def test_sha256_expression(snapshot):
    # Call the function with literals or col() expressions
    result = bbq.sha256(
        "test",
    )

    # Verify result is a col Expression
    assert isinstance(result, bigframes.core.col.Expression)

    # Verify the internal expression structure
    expr = result._value
    assert isinstance(expr, ex.OpExpression)
    assert expr.op == hash_op._SHA256_OP

    # Verify arguments
    assert len(expr.inputs) == 1
    assert isinstance(expr.inputs[0], ex.ScalarConstantExpression)

    snippet = bigframes.core.compile.sqlglot.testing.to_sql_snippet(result)
    snapshot.assert_match(snippet + "\n", "out.sql")


def test_sha512_expression(snapshot):
    # Call the function with literals or col() expressions
    result = bbq.sha512(
        "test",
    )

    # Verify result is a col Expression
    assert isinstance(result, bigframes.core.col.Expression)

    # Verify the internal expression structure
    expr = result._value
    assert isinstance(expr, ex.OpExpression)
    assert expr.op == hash_op._SHA512_OP

    # Verify arguments
    assert len(expr.inputs) == 1
    assert isinstance(expr.inputs[0], ex.ScalarConstantExpression)

    snippet = bigframes.core.compile.sqlglot.testing.to_sql_snippet(result)
    snapshot.assert_match(snippet + "\n", "out.sql")
