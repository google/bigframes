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
from __future__ import annotations

import warnings
from unittest import mock

import pandas as pd
import pytest

import bigframes.bigquery._operations.ml as ml_ops
import bigframes.dataframe
import bigframes.pandas
import bigframes.session


@pytest.fixture
def mock_session():
    session = mock.create_autospec(spec=bigframes.session.Session)
    session._bq_kms_key_name = None
    return session


MODEL_SERIES = pd.Series(
    {
        "modelReference": {
            "projectId": "test-project",
            "datasetId": "test-dataset",
            "modelId": "test-model",
        }
    }
)

MODEL_NAME = "test-project.test-dataset.test-model"

KMS_KEY_NAME = (
    "projects/test-project/locations/us/keyRings/test-ring/cryptoKeys/test-key"
)


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
@mock.patch("bigframes.pandas.read_pandas")
def test_create_model_with_pandas_dataframe(
    read_pandas_mock, _get_model_metadata_mock, mock_session
):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.create_model("model_name", training_data=df, session=mock_session)
    read_pandas_mock.assert_called_once()
    mock_session.read_gbq_query.assert_called_once()
    generated_sql = mock_session.read_gbq_query.call_args[0][0]
    assert "CREATE MODEL `model_name`" in generated_sql
    assert "AS SELECT * FROM `pandas_df`" in generated_sql


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.get_global_session")
def test_create_model_adds_kms_key_name_of_global_session(
    get_global_session_mock,
    read_gbq_query_mock,
    _get_model_metadata_mock,
    mock_session,
    monkeypatch,
):
    monkeypatch.setattr(
        bigframes.pandas.options.bigquery, "_kms_key_name", KMS_KEY_NAME
    )
    mock_session._bq_kms_key_name = KMS_KEY_NAME
    get_global_session_mock.return_value = mock_session
    options = {"model_type": "LINEAR_REG"}

    ml_ops.create_model("model_name", options=options, training_data="SELECT 1")

    assert options == {"model_type": "LINEAR_REG"}
    read_gbq_query_mock.assert_not_called()
    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert (
        f"OPTIONS(model_type = 'LINEAR_REG', kms_key_name = '{KMS_KEY_NAME}')"
        in generated_sql
    )


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.get_global_session")
def test_create_model_without_session_or_kms_key_uses_bpd_read_gbq_query(
    get_global_session_mock,
    read_gbq_query_mock,
    _get_model_metadata_mock,
    mock_session,
    monkeypatch,
):
    monkeypatch.setattr(bigframes.pandas.options.bigquery, "_kms_key_name", None)
    get_global_session_mock.return_value = mock_session

    ml_ops.create_model(
        "model_name", options={"model_type": "LINEAR_REG"}, training_data="SELECT 1"
    )

    read_gbq_query_mock.assert_called_once()
    assert "kms_key_name" not in read_gbq_query_mock.call_args[0][0]
    mock_session._start_query_ml_ddl.assert_not_called()


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_adds_kms_key_name_of_dataframe_session(
    _get_model_metadata_mock, mock_session
):
    mock_session._bq_kms_key_name = KMS_KEY_NAME
    df = mock.create_autospec(spec=bigframes.dataframe.DataFrame)
    df._session = mock_session
    df._to_sql_query.return_value = ("SELECT * FROM `df`", None, None)

    ml_ops.create_model(
        "model_name", options={"model_type": "LINEAR_REG"}, training_data=df
    )

    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert f"kms_key_name = '{KMS_KEY_NAME}'" in generated_sql


@pytest.mark.parametrize(
    "option_name",
    [
        pytest.param("KMS_KEY_NAME", id="uppercase"),
        pytest.param("`kms_key_name`", id="quoted"),
        pytest.param(" kms_key_name ", id="padded"),
    ],
)
@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_keeps_kms_key_name_from_options(
    _get_model_metadata_mock, mock_session, option_name
):
    mock_session._bq_kms_key_name = KMS_KEY_NAME
    caller_key = (
        "projects/test-project/locations/us/keyRings/test-ring/cryptoKeys/caller-key"
    )

    ml_ops.create_model(
        "model_name",
        options={"model_type": "LINEAR_REG", option_name: caller_key},
        training_data="SELECT 1",
        session=mock_session,
    )

    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert (
        f"OPTIONS(model_type = 'LINEAR_REG', {option_name.strip()} = '{caller_key}')"
        in generated_sql
    )
    assert KMS_KEY_NAME not in generated_sql


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"endpoint": "gemini-2.5-flash"}, id="endpoint"),
        pytest.param(
            {"remote_service_type": "CLOUD_AI_NATURAL_LANGUAGE_V1"},
            id="remote_service_type",
        ),
    ],
)
@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_remote_model_warns_and_omits_kms_key_name(
    _get_model_metadata_mock, mock_session, options
):
    mock_session._bq_kms_key_name = KMS_KEY_NAME

    with pytest.warns(
        UserWarning,
        match=r"does not support customer-managed encryption keys.*customer-managed-encryption#limitations",
    ):
        ml_ops.create_model(
            "model_name",
            connection_name="test-project.us.test-conn",
            options=options,
            session=mock_session,
        )

    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert "REMOTE WITH CONNECTION `test-project.us.test-conn`" in generated_sql
    assert "kms_key_name" not in generated_sql


@pytest.mark.parametrize(
    "option_name",
    [
        pytest.param("model_type", id="lowercase"),
        pytest.param("MODEL_TYPE", id="uppercase"),
    ],
)
@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_with_model_type_and_connection_adds_kms_key_name(
    _get_model_metadata_mock, mock_session, option_name
):
    mock_session._bq_kms_key_name = KMS_KEY_NAME

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ml_ops.create_model(
            "model_name",
            connection_name="test-project.us.test-conn",
            options={option_name: "LINEAR_REG"},
            training_data="SELECT 1",
            session=mock_session,
        )

    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert f"kms_key_name = '{KMS_KEY_NAME}'" in generated_sql


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_warm_start_without_model_type_adds_kms_key_name(
    _get_model_metadata_mock, mock_session
):
    mock_session._bq_kms_key_name = KMS_KEY_NAME

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ml_ops.create_model(
            "model_name",
            replace=True,
            options={"warm_start": True},
            training_data="SELECT 1",
            session=mock_session,
        )

    generated_sql = mock_session._start_query_ml_ddl.call_args[0][0]
    assert f"kms_key_name = '{KMS_KEY_NAME}'" in generated_sql


@mock.patch("bigframes.bigquery._operations.ml._get_model_metadata")
def test_create_model_remote_model_no_warning_when_kms_key_unset(
    _get_model_metadata_mock, mock_session
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ml_ops.create_model(
            "model_name",
            connection_name="test-project.us.test-conn",
            options={"endpoint": "gemini-2.5-flash"},
            session=mock_session,
        )

    mock_session.read_gbq_query.assert_called_once()


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_evaluate_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.evaluate(MODEL_SERIES, input_=df)
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.EVALUATE" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_predict_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.predict(MODEL_SERIES, input_=df)
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.PREDICT" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_explain_predict_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.explain_predict(MODEL_SERIES, input_=df)
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.EXPLAIN_PREDICT" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
def test_global_explain_with_pandas_series_model(read_gbq_query_mock):
    ml_ops.global_explain(MODEL_SERIES)
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.GLOBAL_EXPLAIN" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_transform_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.transform(MODEL_SERIES, input_=df)
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.TRANSFORM" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_generate_text_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.generate_text(
        MODEL_SERIES,
        input_=df,
        temperature=0.5,
        max_output_tokens=128,
        top_k=20,
        top_p=0.9,
        flatten_json_output=True,
        stop_sequences=["a", "b"],
        ground_with_google_search=True,
        request_type="TYPE",
    )
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.GENERATE_TEXT" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql
    assert "STRUCT(\n  0.5 AS `temperature`" in generated_sql
    assert "128 AS `max_output_tokens`" in generated_sql
    assert "20 AS `top_k`" in generated_sql
    assert "0.9 AS `top_p`" in generated_sql
    assert "TRUE AS `flatten_json_output`" in generated_sql
    assert "['a', 'b'] AS `stop_sequences`" in generated_sql
    assert "TRUE AS `ground_with_google_search`" in generated_sql
    assert "'TYPE' AS `request_type`" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
def test_get_insights(read_gbq_query_mock):
    ml_ops.get_insights(MODEL_SERIES)
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.GET_INSIGHTS" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_generate_embedding_with_pandas_dataframe(
    read_pandas_mock, read_gbq_query_mock
):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )
    ml_ops.generate_embedding(
        MODEL_SERIES,
        input_=df,
        flatten_json_output=True,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=256,
    )
    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.GENERATE_EMBEDDING" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql
    assert "STRUCT(\n  TRUE AS `flatten_json_output`" in generated_sql
    assert "'RETRIEVAL_DOCUMENT' AS `task_type`" in generated_sql
    assert "256 AS `output_dimensionality`" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_recommend_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"user_id": ["1", "2", "3"]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )

    ml_ops.recommend(MODEL_SERIES, input_=df, trial_id=3)

    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.RECOMMEND" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql
    assert "3 AS `trial_id`" in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_recommend_without_input(read_pandas_mock, read_gbq_query_mock):
    ml_ops.recommend(MODEL_SERIES)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.RECOMMEND" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    # Without input data, ML.RECOMMEND returns a rating for every user-item
    # combination seen during training, so no sub-select is emitted.
    assert "(SELECT" not in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_forecast_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )

    ml_ops.forecast(MODEL_SERIES, input_=df, horizon=30, confidence_level=0.8)

    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.FORECAST" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql
    assert "30 AS `horizon`" in generated_sql
    assert "0.8 AS `confidence_level`" in generated_sql
    assert generated_sql.index("STRUCT(") < generated_sql.index(
        "(SELECT * FROM `pandas_df`)"
    )


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_forecast_without_input(read_pandas_mock, read_gbq_query_mock):
    ml_ops.forecast(MODEL_SERIES)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.FORECAST" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    # ARIMA_PLUS models take no input data, because forecasting happens when
    # the model is created.
    assert "(SELECT" not in generated_sql
    assert "STRUCT" not in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_explain_forecast_with_pandas_dataframe(read_pandas_mock, read_gbq_query_mock):
    df = pd.DataFrame({"col1": [1, 2, 3]})
    read_pandas_mock.return_value._to_sql_query.return_value = (
        "SELECT * FROM `pandas_df`",
        [],
        [],
    )

    ml_ops.explain_forecast(MODEL_SERIES, input_=df, horizon=30, confidence_level=0.8)

    read_pandas_mock.assert_called_once()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.EXPLAIN_FORECAST" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "(SELECT * FROM `pandas_df`)" in generated_sql
    assert "30 AS `horizon`" in generated_sql
    assert "0.8 AS `confidence_level`" in generated_sql
    assert generated_sql.index("STRUCT(") < generated_sql.index(
        "(SELECT * FROM `pandas_df`)"
    )


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_explain_forecast_without_input(read_pandas_mock, read_gbq_query_mock):
    ml_ops.explain_forecast(MODEL_SERIES)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.EXPLAIN_FORECAST" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    # ARIMA_PLUS models take no input data, because forecasting happens when
    # the model is created.
    assert "(SELECT" not in generated_sql
    assert "STRUCT" not in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_arima_evaluate(read_pandas_mock, read_gbq_query_mock):
    ml_ops.arima_evaluate(MODEL_SERIES, show_all_candidate_models=True)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.ARIMA_EVALUATE" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "TRUE AS `show_all_candidate_models`" in generated_sql
    assert "(SELECT" not in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_arima_evaluate_without_options(read_pandas_mock, read_gbq_query_mock):
    ml_ops.arima_evaluate(MODEL_SERIES)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.ARIMA_EVALUATE" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "STRUCT" not in generated_sql


@mock.patch("bigframes.pandas.read_gbq_query")
@mock.patch("bigframes.pandas.read_pandas")
def test_arima_coefficients(read_pandas_mock, read_gbq_query_mock):
    ml_ops.arima_coefficients(MODEL_SERIES)

    read_pandas_mock.assert_not_called()
    read_gbq_query_mock.assert_called_once()
    generated_sql = read_gbq_query_mock.call_args[0][0]
    assert "ML.ARIMA_COEFFICIENTS" in generated_sql
    assert f"MODEL `{MODEL_NAME}`" in generated_sql
    assert "STRUCT" not in generated_sql
