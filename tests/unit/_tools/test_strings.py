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

"""Tests for helper methods for processing strings with minimal dependencies.

Please keep the dependencies used in this subpackage to a minimum to avoid the
risk of circular dependencies.
"""

import base64
import itertools
import random
import sys

import pytest

from bigframes._tools import strings

# To stress test some unicode comparisons.
# https://stackoverflow.com/a/39682429/101923
ALL_UNICODE_CHARS = "".join(chr(i) for i in range(32, 0x110000) if chr(i).isprintable())
_COLLECTION_RNG = random.Random(20250101)
RANDOM_STRINGS = (
    pytest.param(
        f"{_COLLECTION_RNG.getrandbits(32):08x}-"
        f"{_COLLECTION_RNG.getrandbits(16):04x}-"
        f"{_COLLECTION_RNG.getrandbits(16):04x}-"
        f"{_COLLECTION_RNG.getrandbits(16):04x}-"
        f"{_COLLECTION_RNG.getrandbits(48):012x}",
        id="uuid4",
    ),
    pytest.param(hex(_COLLECTION_RNG.randint(16, sys.maxsize)), id="hex"),
    pytest.param(
        base64.b64encode(
            "".join(
                _COLLECTION_RNG.choice(ALL_UNICODE_CHARS) for _ in range(100)
            ).encode("utf-8")
        ).decode("utf-8"),
        id="base64",
    ),
    pytest.param(
        "".join(_COLLECTION_RNG.choice(ALL_UNICODE_CHARS) for _ in range(8)),
        id="unicode8",
    ),
    pytest.param(
        "".join(_COLLECTION_RNG.choice(ALL_UNICODE_CHARS) for _ in range(64)),
        id="unicode64",
    ),
)


def random_char_not_equal(avoid: str, rng: random.Random) -> str:
    random_char = avoid
    while random_char == avoid:
        random_char = rng.choice(ALL_UNICODE_CHARS)
    return random_char


def random_deletion(original: str, rng: random.Random) -> str:
    """original string with one character removed"""
    char_index = rng.randrange(len(original))
    return original[:char_index] + original[char_index + 1 :]


def random_insertion(original: str, rng: random.Random) -> str:
    char_index = rng.randrange(len(original))
    random_char = rng.choice(ALL_UNICODE_CHARS)
    return original[: char_index + 1] + random_char + original[char_index + 1 :]


def _naive_osa(left: str, right: str) -> int:
    """Reference O(M*N) restricted Damerau-Levenshtein (OSA) implementation."""
    m, n = len(left), len(right)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if left[i - 1] == right[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if (
                i > 1
                and j > 1
                and left[i - 1] == right[j - 2]
                and left[i - 2] == right[j - 1]
            ):
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return dp[m][n]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    (
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "abc", 0),
        # Deletions
        ("abcxyz", "abc", 3),
        ("xyzabc", "abc", 3),
        ("AXYZBC", "ABC", 3),
        ("AXYZBC", "XYZ", 3),
        # Insertions
        ("abc", "abcxyz", 3),
        ("abc", "xyzabc", 3),
        # Substitutions
        ("abc", "aBc", 1),
        ("abcxyz", "aBcXyZ", 3),
        # Adjacent transpositions
        ("ab", "ba", 1),
        ("us-ewst3", "us-west3", 1),
        ("abcd", "badc", 2),
        ("prefix_ab_suffix", "prefix_ba_suffix", 1),
        ("aaab", "abaa", 2),
        # Restricted OSA (no substring edited more than once; true DL gives 2)
        ("ca", "abc", 3),
        ("abc", "ca", 3),
        # Combinations & Unicode
        ("abcdefxyz", "abcExyzα", 4),
        ("αβγ", "βαδ", 2),
    ),
)
def test_optimal_string_alignment_distance(left: str, right: str, expected: int):
    result = strings.optimal_string_alignment_distance(left, right)
    assert isinstance(result, int)
    assert result == expected
    assert strings.optimal_string_alignment_distance(right, left) == expected


def test_optimal_string_alignment_distance_max_distance_exhaustive():
    # Exhaustively verify unbanded and banded OSA match the naive reference on
    # all strings over {"a", "b", "c"} up to length 3 (1,600 pairs x 6 bounds).
    alphabet_strings = [
        "".join(chars)
        for length in range(4)
        for chars in itertools.product("abc", repeat=length)
    ]
    for left in alphabet_strings:
        for right in alphabet_strings:
            expected = _naive_osa(left, right)
            assert strings.optimal_string_alignment_distance(left, right) == expected
            for max_distance in range(5):
                bounded = strings.optimal_string_alignment_distance(
                    left, right, max_distance=max_distance
                )
                if expected <= max_distance:
                    assert bounded == expected
                else:
                    assert bounded == max_distance + 1


def test_optimal_string_alignment_distance_max_distance_medium_strings():
    # Verify unbanded and banded OSA against the naive reference on length 6-8
    # strings so the 3-row rolling buffer wraps around (i >= 4) and slides the
    # diagonal band across interior cells.
    rng = random.Random(20260101)
    pairs = [
        # Regression case that fails if the left sentinel guard is omitted.
        ("cacbabb", "ccabbccc"),
        ("abacabad", "baacbaad"),
    ] + [
        (
            "".join(rng.choice("abc") for _ in range(rng.randint(6, 8))),
            "".join(rng.choice("abc") for _ in range(rng.randint(6, 8))),
        )
        for _ in range(100)
    ]
    for left, right in pairs:
        expected = _naive_osa(left, right)
        assert strings.optimal_string_alignment_distance(left, right) == expected
        for max_distance in range(max(len(left), len(right)) + 2):
            bounded = strings.optimal_string_alignment_distance(
                left, right, max_distance=max_distance
            )
            if expected <= max_distance:
                assert bounded == expected
            else:
                assert bounded == max_distance + 1


def test_optimal_string_alignment_distance_negative_max_distance_raises():
    with pytest.raises(ValueError, match="non-negative"):
        strings.optimal_string_alignment_distance("a", "b", max_distance=-1)


@pytest.mark.parametrize(("random_string",), RANDOM_STRINGS)
def test_optimal_string_alignment_distance_equal_strings(random_string: str):
    """Mini fuzz test with different strings."""
    assert strings.optimal_string_alignment_distance(random_string, random_string) == 0
    assert (
        strings.optimal_string_alignment_distance(
            random_string, random_string, max_distance=0
        )
        == 0
    )


@pytest.mark.parametrize(("random_string",), RANDOM_STRINGS)
def test_optimal_string_alignment_distance_random_deletion(random_string: str):
    """Mini fuzz test with different strings."""
    rng = random.Random(2001)
    num_deleted = rng.randrange(1, min(10, len(random_string)))
    assert 1 <= num_deleted < len(random_string)

    deleted = random_string
    for _ in range(num_deleted):
        deleted = random_deletion(deleted, rng)

    assert deleted != random_string
    assert len(deleted) == len(random_string) - num_deleted
    assert (
        strings.optimal_string_alignment_distance(random_string, deleted) == num_deleted
    )
    assert (
        strings.optimal_string_alignment_distance(deleted, random_string) == num_deleted
    )
    assert (
        strings.optimal_string_alignment_distance(
            random_string, deleted, max_distance=num_deleted
        )
        == num_deleted
    )
    assert (
        strings.optimal_string_alignment_distance(
            random_string, deleted, max_distance=num_deleted - 1
        )
        == num_deleted
    )


@pytest.mark.parametrize(("random_string",), RANDOM_STRINGS)
def test_optimal_string_alignment_distance_random_insertion(random_string: str):
    """Mini fuzz test with different strings."""
    rng = random.Random(2002)
    num_inserted = rng.randrange(1, min(10, len(random_string)))
    assert 1 <= num_inserted < len(random_string)

    inserted = random_string
    for _ in range(num_inserted):
        inserted = random_insertion(inserted, rng)

    assert inserted != random_string
    assert len(inserted) == len(random_string) + num_inserted
    assert (
        strings.optimal_string_alignment_distance(random_string, inserted)
        == num_inserted
    )
    assert (
        strings.optimal_string_alignment_distance(inserted, random_string)
        == num_inserted
    )


@pytest.mark.parametrize(("random_string",), RANDOM_STRINGS)
def test_optimal_string_alignment_distance_random_substitution(random_string: str):
    """Mini fuzz test with different strings."""
    rng = random.Random(2003)
    char_index = rng.randrange(len(random_string))
    replaced_char = random_string[char_index]
    random_char = random_char_not_equal(replaced_char, rng)
    substituted = (
        random_string[:char_index] + random_char + random_string[char_index + 1 :]
    )
    assert substituted != random_string
    assert len(substituted) == len(random_string)
    assert strings.optimal_string_alignment_distance(random_string, substituted) == 1
    assert strings.optimal_string_alignment_distance(substituted, random_string) == 1


@pytest.mark.parametrize(("random_string",), RANDOM_STRINGS)
def test_optimal_string_alignment_distance_random_transposition(random_string: str):
    """Mini fuzz test for a single adjacent transposition."""
    rng = random.Random(2004)
    distinct_pairs = [
        i
        for i in range(len(random_string) - 1)
        if random_string[i] != random_string[i + 1]
    ]
    assert distinct_pairs
    i = rng.choice(distinct_pairs)
    transposed = (
        random_string[:i]
        + random_string[i + 1]
        + random_string[i]
        + random_string[i + 2 :]
    )
    assert transposed != random_string
    assert strings.optimal_string_alignment_distance(random_string, transposed) == 1
    assert strings.optimal_string_alignment_distance(transposed, random_string) == 1
    assert (
        strings.optimal_string_alignment_distance(
            random_string, transposed, max_distance=1
        )
        == 1
    )


def test_closest_match_basic_and_case_insensitive():
    candidates = ["us-east1", "us-west3", "us-central1", "US", "EU"]
    assert strings.closest_match("us-ewst3", candidates) == "us-west3"
    assert (
        strings.closest_match("US-EWST3", candidates, case_insensitive=True)
        == "us-west3"
    )
    assert (
        strings.closest_match("US-CENTRAL-1", candidates, case_insensitive=True)
        == "us-central1"
    )


def test_closest_match_tie_breaking_is_deterministic():
    # Distance 1 to every candidate regardless of input iteration order.
    candidates = ["us-east7", "us-east5", "us-east1", "us-east4"]
    assert strings.closest_match("us-east2", candidates) == "us-east1"
    assert strings.closest_match("us-east2", reversed(candidates)) == "us-east1"
    assert strings.closest_match("us-east2", set(candidates)) == "us-east1"


def test_closest_match_guards_edge_cases():
    # Empty target, empty candidates, non-string target, non-string candidates.
    assert strings.closest_match("", ["US", "EU"]) is None
    assert strings.closest_match("foo", []) is None
    assert strings.closest_match(123, ["123", "foo"]) is None
    assert strings.closest_match("foo", [0, 1, None, ("a", "b")]) is None
    assert strings.closest_match("foo", [None, 123, "for", ("a", 1)]) == "for"
    # Single-pass generator.
    assert strings.closest_match("flaot", (c for c in ["int64", "float"])) == "float"
    # max_distance cutoff.
    assert strings.closest_match("zzz", ["US", "EU"], max_distance=2) is None
    with pytest.raises(ValueError, match="non-negative"):
        strings.closest_match("a", ["b"], max_distance=-1)


def test_closest_match_resource_bounds():
    # Oversized target or candidate returns None immediately.
    assert strings.closest_match("x" * 50_000, ["us-west3", "US"]) is None
    assert strings.closest_match("abc", ["x" * 50_000]) is None
    # Exceeding max_candidates (including an infinite generator) returns None safely.
    assert (
        strings.closest_match("abc", itertools.repeat("xyz"), max_candidates=50) is None
    )
    # Exceeding max_work returns None safely.
    assert (
        strings.closest_match(
            "abcdefghij",
            ["klmnopqrst", "uvwxyz1234"],
            max_work=10,
        )
        is None
    )
