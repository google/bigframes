# Copyright 2023 Google LLC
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

import copy
import re
import warnings
from unittest import mock

import google.auth.credentials
import pytest

import bigframes
import bigframes._config as config
import bigframes._config.bigquery_options as bigquery_options
import bigframes.exceptions


@pytest.mark.parametrize(
    ["attribute", "original_value", "new_value"],
    [
        ("application_name", None, "test-partner"),
        # For credentials, the match is by reference.
        ("credentials", object(), object()),
        ("location", "us-east1", "us-central1"),
        ("project", "my-project", "my-other-project"),
        ("bq_connection", "path/to/connection/1", "path/to/connection/2"),
        ("use_regional_endpoints", False, True),
        ("kms_key_name", "kms/key/name/1", "kms/key/name/2"),
        ("skip_bq_connection_check", False, True),
        ("client_endpoints_override", {}, {"bqclient": "endpoint_address"}),
        ("ordering_mode", "strict", "partial"),
        ("requests_transport_adapters", object(), object()),
    ],
)
def test_setter_raises_if_session_started(attribute, original_value, new_value):
    options = bigquery_options.BigQueryOptions()
    setattr(options, attribute, original_value)
    assert getattr(options, attribute) is original_value
    assert getattr(options, attribute) is not new_value

    options._session_started = True
    expected_message = re.escape(
        bigquery_options.SESSION_STARTED_MESSAGE.format(attribute=attribute)
    )
    with pytest.raises(ValueError, match=expected_message):
        setattr(options, attribute, new_value)

    assert getattr(options, attribute) is original_value
    assert getattr(options, attribute) is not new_value


def test_location_set_us_twice():
    """This test ensures the fix for b/423220936 is working as expected."""
    options = bigquery_options.BigQueryOptions()
    setattr(options, "location", "us")
    assert getattr(options, "location") == "US"

    options._session_started = True

    setattr(options, "location", "us")
    assert getattr(options, "location") == "US"


@pytest.mark.parametrize(
    [
        "attribute",
        "original_value",
    ],
    [
        ("application_name", "test-partner"),
        ("location", "us-east1"),
        ("project", "my-project"),
        ("bq_connection", "path/to/connection/1"),
        ("use_regional_endpoints", True),
        ("kms_key_name", "kms/key/name/1"),
        ("skip_bq_connection_check", True),
        ("client_endpoints_override", {"bqclient": "endpoint_address"}),
        ("ordering_mode", "partial"),
    ],
)
def test_setter_if_session_started_but_setting_the_same_value(
    attribute, original_value
):
    options = bigquery_options.BigQueryOptions()
    setattr(options, attribute, original_value)
    assert getattr(options, attribute) == original_value

    # This should work fine since we're setting the same value as before.
    options._session_started = True
    setattr(options, attribute, original_value)

    assert getattr(options, attribute) == original_value


def test_setter_if_session_started_but_setting_the_same_credentials_object():
    options = bigquery_options.BigQueryOptions()
    original_object = mock.create_autospec(
        google.auth.credentials.Credentials, instance=True
    )
    options.credentials = original_object
    assert options.credentials is original_object

    # This should work fine since we're setting the same value as before.
    options._session_started = True
    options.credentials = original_object
    assert options.credentials is original_object


@pytest.mark.parametrize(
    [
        "valid_location",
    ],
    [
        (None,),
        ("us-central1",),
        ("us-Central1",),
        ("US-CENTRAL1",),
        ("US",),
        ("us",),
    ],
)
def test_location_set_to_valid_no_warning(valid_location):
    # test setting location through constructor
    def set_location_in_constructor():
        bigquery_options.BigQueryOptions(location=valid_location)

    # test setting location property
    def set_location_property():
        options = bigquery_options.BigQueryOptions()
        options.location = valid_location

    for op in [set_location_in_constructor, set_location_property]:
        # Ensure that no warnings are emitted.
        # https://docs.pytest.org/en/7.0.x/how-to/capture-warnings.html#additional-use-cases-of-warnings-in-tests
        with warnings.catch_warnings():
            # Turn matching UnknownLocationWarning into exceptions.
            # https://docs.python.org/3/library/warnings.html#warning-filter
            warnings.simplefilter(
                "error", category=bigframes.exceptions.UnknownLocationWarning
            )
            op()


@pytest.mark.parametrize(
    [
        "invalid_location",
        "possibility",
    ],
    [
        # Test with common mistakes, see article.
        # https://en.wikipedia.org/wiki/Edit_distance#Formal_definition_and_properties
        # Substitution
        ("us-wist3", "us-west3"),
        # Insertion
        ("us-central-1", "us-central1"),
        # Deletion
        ("asia-suth2", "asia-south2"),
        # Transposition
        ("us-ewst3", "us-west3"),
        ("UE", "EU"),
        # Uppercase typos should still match regional names rather than 'US'
        ("US-EWST3", "us-west3"),
        ("US-CENTRAL-1", "us-central1"),
    ],
)
def test_location_set_to_invalid_warning(invalid_location, possibility):
    # test setting location through constructor
    def set_location_in_constructor():
        bigquery_options.BigQueryOptions(location=invalid_location)

    # test setting location property
    def set_location_property():
        options = bigquery_options.BigQueryOptions()
        options.location = invalid_location

    for op in [set_location_in_constructor, set_location_property]:
        with warnings.catch_warnings(record=True) as w:
            op()

            assert issubclass(
                w[0].category, bigframes.exceptions.UnknownLocationWarning
            )
            assert (
                f"The location '{invalid_location}' is set to an unknown value. "
                in str(w[0].message)
            )
            # The message might contain newlines added by textwrap.fill.
            assert possibility in str(w[0].message).replace("\n", "")


def test_client_endpoints_override_set_shows_warning():
    options = bigquery_options.BigQueryOptions()

    with pytest.warns(UserWarning):
        options.client_endpoints_override = {"bqclient": "endpoint_address"}


def test_default_options():
    options = bigquery_options.BigQueryOptions()

    assert options.allow_large_results is False
    assert options.ordering_mode == "strict"

    # We should default to None as an indicator that the user hasn't set these
    # explicitly. See internal issue b/445731915.
    assert options.credentials is None
    assert options.project is None
    assert options._location_is_explicit is False


def test_location_is_explicit_tracking():
    default_options = bigquery_options.BigQueryOptions()
    assert default_options._location_is_explicit is False

    none_options = bigquery_options.BigQueryOptions(location=None)
    assert none_options._location_is_explicit is False

    init_options = bigquery_options.BigQueryOptions(location="us")
    assert init_options.location == "US"
    assert init_options._location_is_explicit is True

    default_options.location = "EU"
    assert default_options.location == "EU"
    assert default_options._location_is_explicit is True

    default_options.location = None
    assert default_options.location is None
    assert default_options._location_is_explicit is False


def test_set_auto_location_guards_and_promotion():
    options = bigquery_options.BigQueryOptions()

    # Empty/whitespace/None values are ignored.
    options._set_auto_location(None)
    options._set_auto_location("")
    options._set_auto_location("   ")
    assert options.location is None
    assert options._location_is_explicit is False

    # Normalizes known location (including whitespace) without marking explicit.
    options._set_auto_location(" us ")
    assert options.location == "US"
    assert options._location_is_explicit is False

    # Does not overwrite an already auto-detected location.
    options._set_auto_location("EU")
    assert options.location == "US"
    assert options._location_is_explicit is False

    # Once started, assigning a different location raises without flipping the flag.
    options._session_started = True
    with pytest.raises(ValueError, match="Cannot change 'location'"):
        options.location = "EU"
    assert options.location == "US"
    assert options._location_is_explicit is False

    # Explicitly assigning the same location (case-insensitive) promotes to explicit.
    options.location = "us"
    assert options.location == "US"
    assert options._location_is_explicit is True

    # Cannot overwrite an explicit location with a new value or None.
    options._session_started = False
    options._set_auto_location("EU")
    options._set_auto_location(None)
    assert options.location == "US"
    assert options._location_is_explicit is True


def test_set_auto_location_ignored_when_session_started():
    options = bigquery_options.BigQueryOptions()
    options._session_started = True

    options._set_auto_location("us")
    assert options.location is None
    assert options._location_is_explicit is False


def test_location_state_rejects_explicit_none_and_is_read_only():
    with pytest.raises(ValueError, match="cannot be explicit"):
        bigquery_options._LocationState(value=None, is_explicit=True)

    options = bigquery_options.BigQueryOptions()
    with pytest.raises(AttributeError):
        options._location_is_explicit = True  # type: ignore[misc]


def test_set_auto_location_does_not_warn_on_unknown_server_region():
    options = bigquery_options.BigQueryOptions()
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.UnknownLocationWarning
        )
        options._set_auto_location("  mars-west1  ")
    assert options.location == "mars-west1"
    assert options._location_is_explicit is False


def test_location_strips_whitespace_and_normalizes():
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.UnknownLocationWarning
        )
        options = bigquery_options.BigQueryOptions(location="  us  ")
        assert options.location == "US"
        assert options._location_is_explicit is True

        options.location = "\tus-west3\n"
        assert options.location == "us-west3"
        assert options._location_is_explicit is True

    with pytest.warns(bigframes.exceptions.UnknownLocationWarning):
        options.location = "   "
    assert options.location == ""
    assert options._location_is_explicit is True


def test_location_setter_skips_unknown_warning_when_session_started():
    options = bigquery_options.BigQueryOptions(location="US")
    options._session_started = True

    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.UnknownLocationWarning
        )
        with pytest.raises(ValueError, match="Cannot change 'location'"):
            options.location = "us-wist3"

    assert options.location == "US"
    assert options._location_is_explicit is True


def test_location_setter_warning_as_error_does_not_mutate_state():
    options = bigquery_options.BigQueryOptions()
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.UnknownLocationWarning
        )
        with pytest.raises(bigframes.exceptions.UnknownLocationWarning):
            options.location = "us-wist3"

    assert options.location is None
    assert options._location_is_explicit is False


def test_location_unknown_warning_tie_breaking_is_deterministic():
    # "us-east2" has OSA distance 1 to "us-east1", "us-east4",
    # "us-east5", and "us-east7"; deterministic tie-breaking picks "us-east1".
    with pytest.warns(bigframes.exceptions.UnknownLocationWarning) as record:
        bigquery_options.BigQueryOptions(location="us-east2")
    assert "Did you mean 'us-east1'?" in str(record[0].message).replace("\n", "")


@pytest.mark.parametrize(
    "invalid_location",
    [
        "   ",
        "x",
        "zz",
        "99",
        "CA",
        "zzz",
        "not-a-valid-location",
        "x" * 50_000,
    ],
)
def test_location_unknown_warning_omits_unrelated_suggestion(invalid_location):
    with pytest.warns(bigframes.exceptions.UnknownLocationWarning) as record:
        bigquery_options.BigQueryOptions(location=invalid_location)
    msg = " ".join(str(record[0].message).split())
    assert "is set to an unknown value." in msg
    assert "Did you mean" not in msg


def test_rep_enabled_locations_in_bigquery_regions():
    assert (
        bigframes.constants.REP_ENABLED_BIGQUERY_LOCATIONS
        <= bigframes.constants.BIGQUERY_REGIONS
    )
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", category=bigframes.exceptions.UnknownLocationWarning
        )
        for region in ("us-central2", "us-east7"):
            assert bigquery_options.BigQueryOptions(location=region).location == region


@pytest.mark.parametrize(
    "location,is_auto,expected_explicit",
    [(None, False, False), ("EU", False, True), ("US", True, False)],
)
def test_location_is_explicit_preserved_across_deepcopy_and_thread_local(
    location, is_auto, expected_explicit
):
    options = bigquery_options.BigQueryOptions()
    global_options = config.Options()
    if is_auto:
        options._set_auto_location(location)
        global_options.bigquery._set_auto_location(location)
    elif location is not None:
        options.location = location
        global_options.bigquery.location = location

    copied = copy.deepcopy(options)
    assert copied.location == location
    assert copied._location_is_explicit is expected_explicit

    global_options._init_bigquery_thread_local()
    assert global_options.bigquery.location == location
    assert global_options.bigquery._location_is_explicit is expected_explicit

    # Mutating thread-local copy does not affect global options.
    global_options.bigquery.location = (
        "asia-northeast1" if not expected_explicit else None
    )
    assert global_options._bigquery_options.location == location
    assert global_options._bigquery_options._location_is_explicit is expected_explicit
