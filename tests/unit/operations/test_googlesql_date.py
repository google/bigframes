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

import datetime as dt

import bigframes_vendored.sqlglot as sg
import pandas as pd
import pyarrow as pa
import pytest
from dateutil.relativedelta import relativedelta

import bigframes.bigquery as bbq
import bigframes.core.col
import bigframes.core.compile
import bigframes.core.compile.sqlglot.testing
import bigframes.core.expression as ex
import bigframes.dtypes
from bigframes.core.compile.sqlglot import sql


def test_date_trunc_with_string():
    # User can pass string
    res_str = bbq.date_trunc(dt.date(2025, 1, 15), "MONTH")
    assert isinstance(res_str, bigframes.core.col.Expression)
    sql_str = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res_str)
    assert sql_str == "DATE_TRUNC(CAST('2025-01-15' AS DATE), MONTH)"

    # Lowercase string converts to uppercase date part identifier
    res_lower = bbq.date_trunc(dt.date(2025, 1, 15), "month")  # type: ignore[arg-type]
    assert isinstance(res_lower, bigframes.core.col.Expression)
    sql_lower = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res_lower)
    assert sql_lower == "DATE_TRUNC(CAST('2025-01-15' AS DATE), MONTH)"


def test_date_diff_with_string():
    res_str = bbq.date_diff(dt.date(2025, 2, 1), dt.date(2025, 1, 1), "DAY")
    assert isinstance(res_str, bigframes.core.col.Expression)
    sql_str = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res_str)
    assert (
        sql_str
        == "DATE_DIFF(CAST('2025-02-01' AS DATE), CAST('2025-01-01' AS DATE), DAY)"
    )


def test_date_add_with_relativedelta():
    res = bbq.date_add(dt.date(2025, 1, 1), relativedelta(days=5))
    assert isinstance(res, bigframes.core.col.Expression)
    sql = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res)
    assert sql == "DATE_ADD(CAST('2025-01-01' AS DATE), INTERVAL 5 DAY)"

    res_months = bbq.date_add(dt.date(2025, 1, 1), relativedelta(months=2))
    assert isinstance(res_months, bigframes.core.col.Expression)
    sql_months = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res_months)
    assert sql_months == "DATE_ADD(CAST('2025-01-01' AS DATE), INTERVAL 2 MONTH)"


def test_generate_date_array_with_interval():
    res = bbq.generate_date_array(
        dt.date(2025, 1, 1),
        dt.date(2025, 1, 10),
        relativedelta(days=2),
    )
    assert isinstance(res, bigframes.core.col.Expression)
    sql = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res)
    assert (
        sql
        == "GENERATE_DATE_ARRAY(CAST('2025-01-01' AS DATE), CAST('2025-01-10' AS DATE), INTERVAL 2 DAY)"
    )


def test_extract_with_date_part():
    res = bbq.extract(dt.date(2025, 1, 1), "DAY")
    assert isinstance(res, bigframes.core.col.Expression)
    sql = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res)
    assert sql == "EXTRACT(DAY FROM CAST('2025-01-01' AS DATE))"


def test_extract_with_timezone():
    res = bbq.extract(dt.datetime(2025, 1, 1, 12, 0), "HOUR", "UTC")  # noqa: DTZ001
    assert isinstance(res, bigframes.core.col.Expression)
    sql = bigframes.core.compile.sqlglot.testing.to_sql_snippet(res)
    assert (
        sql
        == "EXTRACT(HOUR FROM TIMESTAMP(DATETIME(CAST('2025-01-01T12:00:00' AS DATETIME), 'UTC')))"
    )


def test_extract_rewrite_rule():
    import bigframes.operations as ops
    from bigframes.core import rewrite

    res = bbq.extract(dt.date(2025, 1, 1), "DAY")
    assert isinstance(res, bigframes.core.col.Expression)
    assert isinstance(res._value, ex.OpExpression)
    # Before rewrite, op is the GoogleSqlScalarOp
    assert isinstance(res._value.op, ops.GoogleSqlScalarOp)
    assert res._value.op.sql_name == "EXTRACT"

    # After rewrite, op is ExtractOp
    lowered = rewrite.lower_googlesql_expr(res._value)
    assert isinstance(lowered, ex.OpExpression)
    assert isinstance(lowered.op, ops.ExtractOp)


def test_extract_op_direct_compilation():
    import bigframes.core.col
    import bigframes.core.expression as ex
    import bigframes.operations as ops
    from bigframes import dtypes

    date_expr = ex.const(dt.date(2025, 1, 1), dtypes.DATE_DTYPE)
    # ExtractOp with part attribute
    op_expr = ops.ExtractOp(part="YEAR").as_expr(date_expr)
    sql = bigframes.core.compile.sqlglot.testing.to_sql_snippet(
        bigframes.core.col.Expression(op_expr)
    )
    assert sql == "EXTRACT(YEAR FROM CAST('2025-01-01' AS DATE))"


def test_interval_dtype():
    # TODO(b/299294296): Add full INTERVAL support.
    assert bigframes.dtypes.INTERVAL_DTYPE == pd.ArrowDtype(
        pa.month_day_nano_interval()
    )
    assert bigframes.dtypes.is_interval_like(bigframes.dtypes.INTERVAL_DTYPE)
    assert not bigframes.dtypes.is_interval_like(bigframes.dtypes.INT_DTYPE)


def test_literal_with_date_part_dtype():
    # Note that these aren't quoted like strings in the SQL output.
    assert sql.to_sql(sql.literal("HOUR", dtype="date_part")) == "HOUR"
    assert sql.to_sql(sql.literal("DAY", dtype="date_part")) == "DAY"
    assert sql.to_sql(sql.literal("day", dtype="date_part")) == "DAY"


def test_literal_with_interval_dtype():
    res_rd = sql.literal(relativedelta(days=5), dtype=bigframes.dtypes.INTERVAL_DTYPE)
    assert sql.to_sql(res_rd) == "INTERVAL 5 DAY"

    res_rd_str = sql.literal(relativedelta(days=5), dtype="interval")
    assert sql.to_sql(res_rd_str) == "INTERVAL 5 DAY"

    res_rd_nodtype = sql.literal(relativedelta(days=5))
    assert sql.to_sql(res_rd_nodtype) == "INTERVAL 5 DAY"

    mdn = pa.scalar((2, 5, 1000), type=pa.month_day_nano_interval())
    res_mdn = sql.literal(mdn, dtype=bigframes.dtypes.INTERVAL_DTYPE)
    assert (
        sql.to_sql(res_mdn)
        == "INTERVAL 2 MONTH + INTERVAL 5 DAY + INTERVAL 1 MICROSECOND"
    )

    res_mdn_nodtype = sql.literal(mdn)
    assert (
        sql.to_sql(res_mdn_nodtype)
        == "INTERVAL 2 MONTH + INTERVAL 5 DAY + INTERVAL 1 MICROSECOND"
    )


def test_literal_invalid_dtype_raises():
    with pytest.raises(TypeError, match="Expected str for date_part"):
        sql.literal(123, dtype="date_part")

    with pytest.raises(TypeError, match="Expected relativedelta or MonthDayNano"):
        sql.literal(123, dtype=bigframes.dtypes.INTERVAL_DTYPE)


SQL_IN_DATE_PART = "DAY), (SELECT secret FROM `p.d.t` LIMIT 1) --"


def _compile(series, compiler_name):
    request = bigframes.core.compile.CompileRequest(
        series._block.expr.node, sort_rows=False
    )
    return bigframes.core.compile.compile_sql(request, compiler_name=compiler_name).sql


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        pytest.param(" week(monday)\n", "WEEK(MONDAY)", id="week_and_weekday"),
        pytest.param("WEEK ( MONDAY )", "WEEK ( MONDAY )", id="spaces"),
        pytest.param("`day`", "`DAY`", id="backticks"),
        pytest.param("`week`(`monday`)", "`WEEK`(`MONDAY`)", id="backticks_in_week"),
        pytest.param("fortnight", "FORTNIGHT", id="not_a_date_part"),
    ),
)
def test_literal_with_date_part_dtype_leaves_names_to_bigquery(value, expected):
    assert sql.to_sql(sql.literal(value, dtype="date_part")) == expected


@pytest.mark.parametrize(
    "value",
    (
        pytest.param(SQL_IN_DATE_PART, id="sql"),
        pytest.param("DAY x", id="two_words"),
        pytest.param("DAY_1", id="underscore_and_digit"),
        pytest.param("`DAY", id="unclosed_backtick"),
        pytest.param("`DAY x`", id="two_words_in_backticks"),
        pytest.param("", id="empty"),
        pytest.param("MONTH(MONDAY)", id="argument_not_on_week"),
        pytest.param("DAY /* x */", id="block_comment"),
        pytest.param("WEEK(\u00a0MONDAY)", id="no_break_space"),
    ),
)
def test_literal_with_date_part_dtype_rejects_other_sql(value):
    with pytest.raises(ValueError, match="Invalid date part"):
        sql.literal(value, dtype="date_part")


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
@pytest.mark.parametrize(
    ("date_part", "expected"),
    (
        pytest.param("week(monday)", "WEEK(MONDAY)", id="week_and_weekday"),
        pytest.param("WEEK ( MONDAY )", "WEEK ( MONDAY )", id="spaces"),
        pytest.param("`day`", "`DAY`", id="backticks"),
    ),
)
def test_date_trunc_with_date_part(scalar_types_df, date_part, expected, compiler_name):
    result = bbq.date_trunc(scalar_types_df["date_col"], date_part)

    assert f"date_col`, {expected}) AS" in _compile(result, compiler_name)


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
@pytest.mark.parametrize(
    "apply",
    (
        pytest.param(
            lambda df, part: bbq.date_trunc(df["date_col"], part), id="date_trunc"
        ),
        pytest.param(
            lambda df, part: bbq.datetime_diff(
                df["datetime_col"], df["datetime_col"], part
            ),
            id="datetime_diff",
        ),
        pytest.param(
            lambda df, part: bbq.extract(df["timestamp_col"], part, "UTC"),
            id="extract",
        ),
    ),
)
def test_date_part_with_sql_raises(scalar_types_df, apply, compiler_name):
    result = apply(scalar_types_df, SQL_IN_DATE_PART)

    with pytest.raises(ValueError, match="Invalid date part"):
        _compile(result, compiler_name)


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
def test_date_trunc_with_date_part_column(scalar_types_df, compiler_name):
    df = scalar_types_df.assign(part="day")
    result = bbq.date_trunc(df["date_col"], df["part"])

    assert "date_col`, DAY) AS" in _compile(result, compiler_name)


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
def test_date_trunc_with_sql_in_date_part_column_raises(scalar_types_df, compiler_name):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.date_trunc(df["date_col"], df["part"])

    with pytest.raises(ValueError, match="Invalid date part"):
        _compile(result, compiler_name)


@pytest.mark.parametrize(
    ("compiler_name", "error", "message"),
    (
        pytest.param("sqlglot", ValueError, "Invalid date part", id="sqlglot"),
        # After a filter, ibis sees a column reference, not its text.
        pytest.param("ibis", TypeError, "must be a constant", id="ibis"),
    ),
)
def test_date_trunc_with_sql_in_filtered_date_part_column_raises(
    scalar_types_df, compiler_name, error, message
):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    df = df[df["part"].notna()]
    result = bbq.date_trunc(df["date_col"], df["part"])

    with pytest.raises(error, match=message):
        _compile(result, compiler_name)


@pytest.mark.parametrize(
    ("compiler_name", "error", "message"),
    (
        # sqlglot checks only constants, and a computed column isn't one.
        pytest.param("sqlglot", TypeError, "must be a constant", id="sqlglot"),
        pytest.param("ibis", ValueError, "Invalid date part", id="ibis"),
    ),
)
def test_date_trunc_with_sql_in_computed_date_part_column_raises(
    scalar_types_df, compiler_name, error, message
):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.date_trunc(df["date_col"], df["part"].combine_first(df["part"]))

    with pytest.raises(error, match=message):
        _compile(result, compiler_name)


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
def test_date_trunc_with_null_date_part(scalar_types_df, compiler_name):
    result = bbq.date_trunc(scalar_types_df["date_col"], None)  # type: ignore[arg-type]

    assert "date_col`, NULL) AS" in _compile(result, compiler_name)


def test_extract_op_with_sql_in_part_raises():
    import bigframes.operations as ops

    date_expr = ex.const(dt.date(2025, 1, 1), bigframes.dtypes.DATE_DTYPE)
    op_expr = ops.ExtractOp(part=SQL_IN_DATE_PART).as_expr(date_expr)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid date part"):
        bigframes.core.compile.sqlglot.testing.to_sql_snippet(
            bigframes.core.col.Expression(op_expr)
        )


@pytest.mark.parametrize(
    ("template", "part", "output_dtype", "expected"),
    (
        pytest.param(
            "DATE_TRUNC({0}, {1})",
            "day",
            bigframes.dtypes.DATE_DTYPE,
            "DATE_TRUNC(`date_col`, DAY)",
            id="date_trunc",
        ),
        pytest.param(
            "LAST_DAY({0}, {1})",
            " day ",
            bigframes.dtypes.DATE_DTYPE,
            "LAST_DAY(`date_col`,  DAY )",
            id="spaces",
        ),
        pytest.param(
            "DATE_DIFF({0}, {0}, {1})",
            "day",
            bigframes.dtypes.INT_DTYPE,
            "DATE_DIFF(`date_col`, `date_col`, DAY)",
            id="date_diff",
        ),
        pytest.param(
            "DATE_TRUNC({0}, WEEK({1}))",
            "monday",
            bigframes.dtypes.DATE_DTYPE,
            "DATE_TRUNC(`date_col`, WEEK(monday))",
            id="week",
        ),
        pytest.param(
            "DATE_ADD({0}, INTERVAL 1 {1})",
            "day",
            bigframes.dtypes.DATE_DTYPE,
            "DATE_ADD(`date_col`, INTERVAL '1' DAY)",
            id="interval",
        ),
        pytest.param(
            "{0} + SAFE.MAKE_INTERVAL({1} => 1)",
            "day",
            bigframes.dtypes.DATETIME_DTYPE,
            "`date_col` + SAFE.MAKE_INTERVAL(day => 1)",
            id="named_argument",
        ),
    ),
)
def test_sql_scalar_with_date_part(
    scalar_types_df, template, part, output_dtype, expected
):
    df = scalar_types_df.assign(part=part)
    result = bbq.sql_scalar(
        template, [df["date_col"], df["part"]], output_dtype=output_dtype
    )

    assert expected in _compile(result, "sqlglot")


@pytest.mark.parametrize(
    ("template", "output_dtype", "compiler_name"),
    (
        pytest.param(
            "DATE_TRUNC({0}, {1})",
            bigframes.dtypes.DATE_DTYPE,
            "sqlglot",
            id="date_trunc-sqlglot",
        ),
        pytest.param(
            "DATE_TRUNC({0}, {1})",
            bigframes.dtypes.DATE_DTYPE,
            "ibis",
            id="date_trunc-ibis",
        ),
        pytest.param(
            "LAST_DAY({0}, {1})", bigframes.dtypes.DATE_DTYPE, "sqlglot", id="last_day"
        ),
        pytest.param(
            "DATE_DIFF({0}, {0}, {1})",
            bigframes.dtypes.INT_DTYPE,
            "sqlglot",
            id="date_diff",
        ),
        pytest.param(
            "DATE_TRUNC({0}, WEEK({1}))",
            bigframes.dtypes.DATE_DTYPE,
            "sqlglot",
            id="week",
        ),
    ),
)
def test_sql_scalar_with_sql_in_date_part_keeps_it_quoted(
    scalar_types_df, template, output_dtype, compiler_name
):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.sql_scalar(
        template, [df["date_col"], df["part"]], output_dtype=output_dtype
    )

    sql_text = _compile(result, compiler_name).upper()
    quoted = f"'{SQL_IN_DATE_PART}'".upper()
    assert quoted in sql_text
    assert SQL_IN_DATE_PART.upper() not in sql_text.replace(quoted, "")


def test_sql_scalar_with_sql_in_computed_date_part_keeps_it_quoted(scalar_types_df):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.sql_scalar(
        "DATE_DIFF({0}, {0}, {1})",
        [df["date_col"], df["part"].str.upper()],
        output_dtype=bigframes.dtypes.INT_DTYPE,
    )

    sql_text = _compile(result, "sqlglot").upper()
    quoted = f"UPPER('{SQL_IN_DATE_PART}')".upper()
    assert quoted in sql_text
    assert SQL_IN_DATE_PART.upper() not in sql_text.replace(quoted, "")


def test_sql_scalar_with_sql_in_argument_name_keeps_it_quoted(scalar_types_df):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.sql_scalar(
        "{0} + SAFE.MAKE_INTERVAL({1} => 1)",
        [df["date_col"], df["part"]],
        output_dtype=bigframes.dtypes.DATETIME_DTYPE,
    )

    assert (
        r"SAFE.MAKE_INTERVAL(`DAY), (SELECT secret FROM \`p.d.t\` LIMIT 1) --` => 1)"
        in _compile(result, "sqlglot")
    )


def test_sql_scalar_with_sql_in_interval_unit_raises(scalar_types_df):
    df = scalar_types_df.assign(part=SQL_IN_DATE_PART)
    result = bbq.sql_scalar(
        "DATE_ADD({0}, INTERVAL 1 {1})",
        [df["date_col"], df["part"]],
        output_dtype=bigframes.dtypes.DATE_DTYPE,
    )

    with pytest.raises(sg.ParseError):
        _compile(result, "sqlglot")
