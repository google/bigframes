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

from __future__ import annotations

import datetime
import decimal

import bigframes_vendored.constants as constants
import pytest

from bigframes.functions import function_typing


def test_unsupported_type_error_init_with_dict():
    err = function_typing.UnsupportedTypeError(
        decimal.Decimal, {int: "INT64", float: "FLOAT64"}
    )

    message = str(err)

    assert "Decimal" in message
    assert "float, int" in message


def test_unsupported_type_error_init_with_set():
    err = function_typing.UnsupportedTypeError(decimal.Decimal, {int, float})

    message = str(err)

    assert "Decimal" in message
    assert "float, int" in message


def test_sdk_type_from_python_type_raises_unsupported_type_error():
    with pytest.raises(function_typing.UnsupportedTypeError) as excinfo:
        function_typing.sdk_type_from_python_type(datetime.datetime)

    message = str(excinfo.value)

    assert "datetime" in message
    assert "bool, bytes, float, int, str" in message


@pytest.mark.parametrize(
    ("python_output_type", "metadata_string"),
    [
        pytest.param(None, '{"value": {}}', id="none"),
        pytest.param(
            list[bool],
            '{"value": {"python_array_output_type": "bool"}}',
            id="list_bool",
        ),
        pytest.param(
            list[float],
            '{"value": {"python_array_output_type": "float"}}',
            id="list_float",
        ),
        pytest.param(
            list[int],
            '{"value": {"python_array_output_type": "int"}}',
            id="list_int",
        ),
        pytest.param(
            list[str],
            '{"value": {"python_array_output_type": "str"}}',
            id="list_str",
        ),
    ],
)
def test_get_bigframes_metadata(python_output_type, metadata_string):
    result = function_typing.get_bigframes_metadata(
        python_output_type=python_output_type
    )

    assert result == metadata_string


def test_get_bigframes_metadata_defaults_to_empty():
    result = function_typing.get_bigframes_metadata()

    assert result == '{"value": {}}'


@pytest.mark.parametrize(
    "output_type",
    [
        pytest.param(bool),
        pytest.param(bytes),
        pytest.param(float),
        pytest.param(int),
        pytest.param(str),
        pytest.param(list),
        pytest.param(list[bytes], id="list_bytes"),
    ],
)
def test_get_bigframes_metadata_rejects_unserializable_type(output_type):
    with pytest.raises(ValueError) as context:
        function_typing.get_bigframes_metadata(python_output_type=output_type)

    assert str(context.value) == (
        f"python_output_type {output_type} is not serializable. {constants.FEEDBACK_LINK}"
    )


@pytest.mark.parametrize(
    ("metadata_string", "expected_type"),
    [
        pytest.param(None, None, id="none"),
        pytest.param("", None, id="empty"),
        pytest.param("{}", None, id="empty_dict"),
        pytest.param('{"value": {}}', None, id="empty_value"),
        pytest.param("123", None, id="json_number"),
        pytest.param("[1, 2]", None, id="json_list"),
        pytest.param("null", None, id="json_null"),
        pytest.param('{"value": "not-a-dict"}', None, id="non_dict_value"),
        pytest.param('{"value": null}', None, id="null_value"),
        pytest.param(
            '{"value": {"python_array_output_type": 123}}', None, id="non_str_type"
        ),
        pytest.param(
            '{"value": {"python_array_output_type": "bool"}}',
            list[bool],
            id="list_bool",
        ),
        pytest.param(
            '{"value": {"python_array_output_type": "float"}}',
            list[float],
            id="list_float",
        ),
        pytest.param(
            '{"value": {"python_array_output_type": "int"}}',
            list[int],
            id="list_int",
        ),
        pytest.param(
            '{"value": {"python_array_output_type": "str"}}',
            list[str],
            id="list_str",
        ),
    ],
)
def test_get_python_output_type_from_bigframes_metadata(metadata_string, expected_type):
    actual = function_typing.get_python_output_type_from_bigframes_metadata(
        metadata_string
    )

    assert actual == expected_type


@pytest.mark.parametrize(
    "array_of",
    sorted(
        function_typing.RF_SUPPORTED_ARRAY_OUTPUT_PYTHON_TYPES, key=lambda t: t.__name__
    ),
)
def test_metadata_roundtrip_supported_array_types(array_of):
    serialized = function_typing.get_bigframes_metadata(
        python_output_type=list[array_of]  # type: ignore
    )
    deserialized = function_typing.get_python_output_type_from_bigframes_metadata(
        serialized
    )

    assert deserialized == list[array_of]  # type: ignore
