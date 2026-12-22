# Copyright 2024 Google LLC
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

"""Unit tests for read_gbq_table helper functions."""

import datetime
import re
import unittest.mock as mock
import warnings

import google.cloud.bigquery
import pandas as pd
import pytest

import bigframes.bigquery as bbq
import bigframes.core.compile as compile
import bigframes.enums
import bigframes.exceptions
import bigframes.session._io.bigquery.read_gbq_table as bf_read_gbq_table
from bigframes.core import bq_data
from bigframes.testing import compiler_session, mocks


@pytest.mark.parametrize(
    ("index_cols", "primary_keys", "expected"),
    (
        (["col1", "col2"], ["col1", "col2", "col3"], ("col1", "col2", "col3")),
        (
            ["col1", "col2", "col3"],
            ["col1", "col2", "col3"],
            ("col1", "col2", "col3"),
        ),
        (
            ["col2", "col3", "col1"],
            [
                "col3",
                "col2",
            ],
            ("col2", "col3"),
        ),
        (["col1", "col2"], [], ()),
        ([], ["col1", "col2", "col3"], ("col1", "col2", "col3")),
        ([], [], ()),
    ),
)
def test_infer_unique_columns(index_cols, primary_keys, expected):
    """If a primary key is set on the table, we use that as the index column
    by default, no error should be raised in this case.

    See internal issue 335727141.
    """
    table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": "my-project",
                "datasetId": "my_dataset",
                "tableId": "my_table",
            },
            "clustering": {
                "fields": ["col1", "col2"],
            },
        },
    )
    table.schema = (
        google.cloud.bigquery.SchemaField("col1", "INT64"),
        google.cloud.bigquery.SchemaField("col2", "INT64"),
        google.cloud.bigquery.SchemaField("col3", "INT64"),
        google.cloud.bigquery.SchemaField("col4", "INT64"),
    )

    # TODO(b/305264153): use setter for table_constraints in client library
    # when available.
    table._properties["tableConstraints"] = {
        "primaryKey": {
            "columns": primary_keys,
        },
    }

    result = bf_read_gbq_table.infer_unique_columns(
        bq_data.GbqNativeTable.from_table(table), index_cols
    )

    assert result == expected


@pytest.mark.parametrize(
    ("index_cols", "values_distinct", "expected"),
    (
        (
            ["col1", "col2", "col3"],
            True,
            ("col1", "col2", "col3"),
        ),
        (
            ["col2", "col3", "col1"],
            True,
            ("col2", "col3", "col1"),
        ),
        (["col1", "col2"], False, ()),
        ([], False, ()),
    ),
)
def test_check_if_index_columns_are_unique(index_cols, values_distinct, expected):
    table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": "my-project",
                "datasetId": "my_dataset",
                "tableId": "my_table",
            },
            "clustering": {
                "fields": ["col1", "col2"],
            },
        },
    )
    table.schema = (
        google.cloud.bigquery.SchemaField("col1", "INT64"),
        google.cloud.bigquery.SchemaField("col2", "INT64"),
        google.cloud.bigquery.SchemaField("col3", "INT64"),
        google.cloud.bigquery.SchemaField("col4", "INT64"),
    )

    bqclient = mock.create_autospec(google.cloud.bigquery.Client, instance=True)
    bqclient.project = "test-project"
    session = mocks.create_bigquery_session(
        bqclient=bqclient, table_schema=table.schema
    )

    # Mock bqclient _after_ creating session to override its mocks.
    bqclient.get_table.return_value = table
    bqclient._query_and_wait_bigframes.side_effect = None
    bqclient._query_and_wait_bigframes.return_value = (
        {"total_count": 3, "distinct_count": 3 if values_distinct else 2},
    )

    table._properties["location"] = session._location

    result = bf_read_gbq_table.check_if_index_columns_are_unique(
        bqclient=bqclient,
        table=bq_data.GbqNativeTable.from_table(table),
        index_cols=index_cols,
        publisher=session._publisher,
    )

    assert result == expected


def test_get_index_cols_warns_if_clustered_but_sequential_index():
    table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": "my-project",
                "datasetId": "my_dataset",
                "tableId": "my_table",
            },
            "clustering": {
                "fields": ["col1", "col2"],
            },
        },
    )
    table.schema = (
        google.cloud.bigquery.SchemaField("col1", "INT64"),
        google.cloud.bigquery.SchemaField("col2", "INT64"),
        google.cloud.bigquery.SchemaField("col3", "INT64"),
        google.cloud.bigquery.SchemaField("col4", "INT64"),
    )

    with pytest.warns(bigframes.exceptions.DefaultIndexWarning, match="is clustered"):
        bf_read_gbq_table.get_index_cols(
            bq_data.GbqNativeTable.from_table(table),
            index_col=(),
            default_index_type=bigframes.enums.DefaultIndexKind.SEQUENTIAL_INT64,
        )

    # Ensure that we don't raise if using a NULL index by default, such as in
    # partial ordering mode. See: internal issue b/356872356.
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.DefaultIndexWarning
        )
        bf_read_gbq_table.get_index_cols(
            bq_data.GbqNativeTable.from_table(table),
            index_col=(),
            default_index_type=bigframes.enums.DefaultIndexKind.NULL,
        )


def test_gbq_native_table_lakehouse_properties():
    lakehouse_table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": "my-project",
                "datasetId": "my_catalog.my_namespace",
                "tableId": "my_table",
            },
            "location": "us-central1",
        }
    )
    standard_table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": "my-project",
                "datasetId": "my_dataset",
                "tableId": "my_table",
            },
            "location": "us-central1",
        }
    )

    native_lakehouse = bq_data.GbqNativeTable.from_table(lakehouse_table)
    native_standard = bq_data.GbqNativeTable.from_table(standard_table)

    assert native_lakehouse.kind == bq_data.TableKind.LAKEHOUSE
    assert (
        native_lakehouse.get_full_id(quoted=False)
        == "my-project.my_catalog.my_namespace.my_table"
    )
    assert native_standard.kind == bq_data.TableKind.NATIVE


@pytest.mark.parametrize(
    ("table_id", "expected_project", "expected_dataset"),
    (
        (
            "my-project.my_catalog.my_namespace.my_table",
            "my-project",
            "my_catalog.my_namespace",
        ),
        (
            "example.com:my-project.my_catalog.my_namespace.my_table",
            "example.com:my-project",
            "my_catalog.my_namespace",
        ),
    ),
)
def test_loader_resolves_lakehouse_table_via_bqclient(
    table_id, expected_project, expected_dataset
):
    api_table = google.cloud.bigquery.Table.from_api_repr(
        {
            "tableReference": {
                "projectId": expected_project,
                "datasetId": expected_dataset,
                "tableId": "my_table",
            },
            "location": "us-central1",
        }
    )
    api_table.schema = (google.cloud.bigquery.SchemaField("col1", "INT64"),)
    bqclient = mock.create_autospec(google.cloud.bigquery.Client, instance=True)
    bqclient.project = "default-project"
    session = mocks.create_bigquery_session(
        bqclient=bqclient, table_schema=api_table.schema, location="us-central1"
    )
    bqclient.get_table.return_value = api_table

    _, resolved_table = session._loader._get_table_metadata(
        table_id=table_id,
        default_project="default-project",
        bq_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        use_cache=False,
    )

    expected_ref = google.cloud.bigquery.TableReference(
        google.cloud.bigquery.DatasetReference(expected_project, expected_dataset),
        "my_table",
    )
    bqclient.get_table.assert_called_with(expected_ref)
    assert isinstance(resolved_table, bq_data.GbqNativeTable)
    assert resolved_table.kind == bq_data.TableKind.LAKEHOUSE
    assert resolved_table.project_id == expected_project
    assert resolved_table.dataset_id == expected_dataset
    assert resolved_table.table_id == "my_table"


def test_loader_information_schema_precedence_over_four_part_table_reference():
    bqclient = mock.create_autospec(google.cloud.bigquery.Client, instance=True)
    bqclient.project = "default-project"
    session = mocks.create_bigquery_session(bqclient=bqclient, location="us-central1")

    _, resolved_table = session._loader._get_table_metadata(
        table_id="my-project.my_dataset.INFORMATION_SCHEMA.TABLES",
        default_project="default-project",
        bq_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        use_cache=False,
    )

    bqclient.get_table.assert_not_called()
    assert isinstance(resolved_table, bq_data.GbqNativeTable)
    assert resolved_table.table_id == "TABLES"
    assert resolved_table.kind == bq_data.TableKind.INFORMATION_SCHEMA


@pytest.mark.parametrize(
    "table_id",
    [
        "INFORMATION_SCHEMA.TABLES",
        "region-us.INFORMATION_SCHEMA.JOBS",
        "my_dataset.information_schema.tables",
        "my-project.region-us.INFORMATION_SCHEMA.SCHEMATA",
        "my-project.my_dataset.INFORMATION_SCHEMA.TABLES",
        "`my-project`.`region-us`.INFORMATION_SCHEMA.JOBS",
        "`my-project`.`region-us`.`INFORMATION_SCHEMA`.`JOBS`",
        "`my-project.region-us.INFORMATION_SCHEMA.JOBS`",
    ],
)
def test_is_information_schema_valid(table_id):
    assert bf_read_gbq_table.is_information_schema(table_id)


@pytest.mark.parametrize(
    "table_id",
    [
        "my-project.my_dataset.my_table",
        "my-project.MY_INFORMATION_SCHEMA.TABLES",
        "my-project.my_dataset.INFORMATION_SCHEMA",
        "region-us.INFORMATION_SCHEMA.JOBS.EXTRA",
        "a.b.c.INFORMATION_SCHEMA.JOBS",
        ".INFORMATION_SCHEMA.JOBS",
        "region-us.INFORMATION_SCHEMA.",
        "region-us.INFORMATION_SCHEMA.JOBS` WHERE 1=1 --",
        "region-us.INFORMATION_SCHEMA.JOBS`/**/UNION/**/SELECT/**/1",
        "SELECT * FROM region-us.INFORMATION_SCHEMA.JOBS",
        "`region-us`.INFORMATION_SCHEMA.`JOBS`/**/UNION/**/SELECT/**/1`",
        "region-us.INFORMATION_SCHEMA.JOBS\n",
    ],
)
def test_is_information_schema_invalid(table_id):
    assert not bf_read_gbq_table.is_information_schema(table_id)
    with pytest.raises(ValueError, match="Invalid INFORMATION_SCHEMA table ID"):
        bf_read_gbq_table._convert_information_schema_table_id_to_table_reference(
            table_id, default_project="default-project"
        )
    bqclient = mock.create_autospec(google.cloud.bigquery.Client, instance=True)
    with pytest.raises(ValueError, match="Invalid INFORMATION_SCHEMA table ID"):
        bf_read_gbq_table.get_information_schema_metadata(
            bqclient, table_id, default_project="default-project"
        )


def test_get_information_schema_metadata_strips_and_quotes_backtick_segments():
    bqclient = mock.create_autospec(google.cloud.bigquery.Client, instance=True)
    mock_job = mock.create_autospec(google.cloud.bigquery.QueryJob, instance=True)
    mock_job.location = "US"
    mock_job.schema = [google.cloud.bigquery.SchemaField("job_id", "STRING")]
    bqclient.query.return_value = mock_job

    table = bf_read_gbq_table.get_information_schema_metadata(
        bqclient=bqclient,
        table_id="`my-project`.`region-us`.INFORMATION_SCHEMA.JOBS",
        default_project="default-project",
    )

    bqclient.query.assert_called_once()
    query_sql = bqclient.query.call_args[0][0]
    assert (
        query_sql
        == "SELECT * FROM `my-project`.`region-us`.`INFORMATION_SCHEMA`.`JOBS`"
    )
    assert table.project == "my-project.region-us"
    assert table.dataset_id == "INFORMATION_SCHEMA"
    assert table.table_id == "JOBS"


TABLE_ID = "test-project.test_dataset.quoted_names"

# A quoted identifier, where \` does not end it.
QUOTED_NAME = re.compile(r"`((?:[^`\\]|\\.)*)`", flags=re.DOTALL)
# An identifier with no special characters.
ORDINARY_NAME = re.compile(r"[\w.-]+")

NAMES = (
    pytest.param("with space", "`with space`", id="space"),
    pytest.param("it's", "`it's`", id="single_quote"),
    pytest.param("a`b", r"`a\`b`", id="backtick"),
    pytest.param("a\\", r"`a\\`", id="backslash_at_end"),
    pytest.param("a\\b", r"`a\\b`", id="backslash"),
    pytest.param("a\nb", r"`a\nb`", id="line_feed"),
    pytest.param("x\\` OR 1=1 --", r"`x\\\` OR 1=1 --`", id="injection"),
)


def _read_table(schema):
    session = mocks.create_bigquery_session(
        table_name="quoted_names",
        table_schema=schema,
        anonymous_dataset=google.cloud.bigquery.DatasetReference(
            "test-project", "test_dataset"
        ),
        location="US",
    )
    session._executor = compiler_session.SQLCompilerExecutor()
    return session._loader.read_gbq_table


def _compile(df, compiler_name):
    request = compile.CompileRequest(df._block.expr.node, sort_rows=False)
    return compile.compile_sql(request, compiler_name=compiler_name).sql


def _assert_name_stays_in_backticks(compiled, quoted):
    assert quoted in compiled
    other_names = set(QUOTED_NAME.findall(compiled)) - {quoted[1:-1]}
    assert all(ORDINARY_NAME.fullmatch(other) for other in other_names), other_names


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
@pytest.mark.parametrize(("name", "quoted"), NAMES)
def test_read_filter_column_name(name, quoted, compiler_name):
    schema = [
        google.cloud.bigquery.SchemaField("rowindex", "INTEGER"),
        google.cloud.bigquery.SchemaField(name, "STRING"),
    ]
    df = _read_table(schema)(
        TABLE_ID,
        enable_snapshot=False,
        columns=["rowindex", name],
        filters=[(name, "==", "v")],
    )

    compiled = _compile(df, compiler_name)

    _assert_name_stays_in_backticks(compiled, quoted)


@pytest.mark.parametrize("compiler_name", ["sqlglot", "ibis"])
@pytest.mark.parametrize(("name", "quoted"), NAMES)
def test_sql_scalar_struct_field_name(name, quoted, compiler_name):
    schema = [
        google.cloud.bigquery.SchemaField("rowindex", "INTEGER"),
        google.cloud.bigquery.SchemaField(
            "record",
            "RECORD",
            fields=[google.cloud.bigquery.SchemaField(name, "STRING")],
        ),
    ]
    df = _read_table(schema)(TABLE_ID, enable_snapshot=False)
    series = bbq.sql_scalar(
        "LENGTH({0})",
        columns=[df["record"].struct.field(name)],
        output_dtype=pd.Int64Dtype(),
    )

    compiled = _compile(series.to_frame(), compiler_name)

    _assert_name_stays_in_backticks(compiled, quoted)


def test_check_columns_param_transposition_and_edge_cases():
    from bigframes.session import loader

    # Single-pass generator table_columns must not exhaust before suggestion lookup.
    with pytest.raises(
        ValueError,
        match=r"Column 'int64_ocl' is not found\. Did you mean 'int64_col'\?",
    ):
        loader._check_columns_param(
            ["int64_ocl"], (c for c in ["string_col", "int64_col"])
        )

    # Empty schema raises a clean ValueError without crashing in min().
    with pytest.raises(ValueError, match=r"^Column 'missing' is not found\.$"):
        loader._check_columns_param(["missing"], [])

    # Non-string column name raises ValueError rather than TypeError.
    with pytest.raises(ValueError, match=r"^Column '123' is not found\.$"):
        loader._check_columns_param([123], ["col_a", "col_b"])  # type: ignore[list-item]

    # Deterministic tie-breaking on unordered set.
    with pytest.raises(
        ValueError,
        match=r"Column 'col2' is not found\. Did you mean 'col1'\?",
    ):
        loader._check_columns_param(["col2"], {"col4", "col1", "col3"})


def test_check_index_col_param_transposition_and_edge_cases():
    from bigframes.session import loader

    # Single-pass generators for both index_cols and table_columns.
    with pytest.raises(
        ValueError,
        match=(
            r"Column 'int64_ocl' of `index_col` not found in this table\. "
            r"Did you mean 'int64_col'\?"
        ),
    ):
        loader._check_index_col_param(
            (k for k in ["int64_ocl"]),
            [],
            table_columns=(c for c in ["string_col", "int64_col"]),
        )

    # Empty table_columns raises clean ValueError without suggestion.
    with pytest.raises(
        ValueError,
        match=r"^Column 'missing' of `index_col` not found in this table\.$",
    ):
        loader._check_index_col_param(["missing"], [], table_columns=[])

    # Non-string index key raises ValueError rather than TypeError.
    with pytest.raises(
        ValueError,
        match=r"^Column '123' of `index_col` not found in this table\.$",
    ):
        loader._check_index_col_param(
            [123],  # type: ignore[list-item]
            [],
            table_columns=["col_a", "col_b"],
        )
