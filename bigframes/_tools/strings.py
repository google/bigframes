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

"""Helper methods for processing strings with minimal dependencies.

Please keep the dependencies used in this subpackage to a minimum to avoid the
risk of circular dependencies.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple


def _osa_distance_with_work(
    left: str,
    right: str,
    max_distance: Optional[int],
) -> Tuple[int, int]:
    """Compute restricted Damerau-Levenshtein (OSA) distance and DP cell count."""
    if left == right:
        return 0, 0
    if max_distance == 0:
        return 1, 0

    # Strip common prefix and suffix. In OSA, matching identical boundary
    # characters at cost 0 is always optimal.
    len_left = len(left)
    len_right = len(right)
    prefix = 0
    min_len = len_left if len_left < len_right else len_right
    while prefix < min_len and left[prefix] == right[prefix]:
        prefix += 1
    while (
        len_left > prefix
        and len_right > prefix
        and left[len_left - 1] == right[len_right - 1]
    ):
        len_left -= 1
        len_right -= 1

    left = left[prefix:len_left]
    right = right[prefix:len_right]
    m = len(left)
    n = len(right)

    # Ensure m >= n so rolling rows use O(min(M, N)) space.
    if m < n:
        left, right = right, left
        m, n = n, m

    if n == 0:
        if max_distance is not None and m > max_distance:
            return max_distance + 1, 0
        return m, 0

    diff = m - n
    if max_distance is not None and diff > max_distance:
        return max_distance + 1, 0

    if max_distance is None or max_distance >= m:
        prev2 = [0] * (n + 1)
        prev1 = list(range(n + 1))
        curr = [0] * (n + 1)
        for i in range(1, m + 1):
            curr[0] = i
            left_char = left[i - 1]
            left_prev = left[i - 2] if i > 1 else ""
            for j in range(1, n + 1):
                right_char = right[j - 1]
                best = prev1[j - 1] + (0 if left_char == right_char else 1)
                ins = curr[j - 1] + 1
                if ins < best:
                    best = ins
                dele = prev1[j] + 1
                if dele < best:
                    best = dele
                if (
                    i > 1
                    and j > 1
                    and left_char == right[j - 2]
                    and left_prev == right_char
                ):
                    trans = prev2[j - 2] + 1
                    if trans < best:
                        best = trans
                curr[j] = best
            prev2, prev1, curr = prev1, curr, prev2
        return prev1[n], m * n

    # Ukkonen diagonal-banded 3-row OSA: any path of cost <= max_distance stays
    # within i - j <= (max_distance + diff) // 2 and
    # j - i <= (max_distance - diff) // 2.
    inf = max_distance + 1
    left_band = (max_distance + diff) // 2
    right_band = (max_distance - diff) // 2

    prev2 = [inf] * (n + 1)
    prev1 = [j if j <= right_band else inf for j in range(n + 1)]
    curr = [inf] * (n + 1)
    cells = 0

    for i in range(1, m + 1):
        j_start = i - left_band
        if j_start < 1:
            j_start = 1
        j_end = i + right_band
        if j_end > n:
            j_end = n

        # Guard sentinel cells immediately outside the active band so stale
        # values from two rows earlier cannot leak into curr[j - 1] or prev1[j].
        if j_start == 1:
            curr[0] = i
        else:
            curr[j_start - 1] = inf
        if j_end < n:
            curr[j_end + 1] = inf

        left_char = left[i - 1]
        left_prev = left[i - 2] if i > 1 else ""
        row_min = inf
        cells += j_end - j_start + 1

        for j in range(j_start, j_end + 1):
            right_char = right[j - 1]
            best = prev1[j - 1] + (0 if left_char == right_char else 1)
            ins = curr[j - 1] + 1
            if ins < best:
                best = ins
            dele = prev1[j] + 1
            if dele < best:
                best = dele
            if (
                i > 1
                and j > 1
                and left_char == right[j - 2]
                and left_prev == right_char
            ):
                trans = prev2[j - 2] + 1
                if trans < best:
                    best = trans
            curr[j] = best
            if best < row_min:
                row_min = best

        if row_min > max_distance:
            return inf, cells
        prev2, prev1, curr = prev1, curr, prev2

    result = prev1[n]
    return (result if result <= max_distance else inf), cells


def optimal_string_alignment_distance(
    left: str,
    right: str,
    *,
    max_distance: Optional[int] = None,
) -> int:
    """Compute the optimal string alignment (restricted Damerau-Levenshtein) distance.

    This is the minimum number of insertions, deletions, substitutions, or
    transpositions of two adjacent characters to get from ``left`` to ``right``,
    under the restriction that no substring may be edited more than once. Uses
    O(min(len(left), len(right))) memory. See:
    https://en.wikipedia.org/wiki/Damerau%E2%80%93Levenshtein_distance

    Args:
        left: First string.
        right: Second string.
        max_distance: Optional upper bound on distance. When set and the true
            OSA distance exceeds ``max_distance``, returns ``max_distance + 1``
            early using diagonal-banded DP.

    Raises:
        ValueError: If ``max_distance`` is negative.
    """
    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance must be non-negative.")
    distance, _ = _osa_distance_with_work(left, right, max_distance)
    return distance


def closest_match(
    target: object,
    candidates: Iterable[object],
    *,
    case_insensitive: bool = False,
    max_distance: Optional[int] = None,
    max_length: int = 300,
    max_candidates: int = 10_000,
    max_work: int = 2_000_000,
) -> Optional[str]:
    """Find the closest string candidate to ``target`` using OSA edit distance.

    Designed for safe, bounded diagnostic suggestions (e.g., "Did you mean ...?"):
    non-string or oversized inputs, empty candidate sets, or searches that exceed
    the work budget return ``None`` rather than raising or stalling. Ties are
    broken deterministically in lexicographical order of the candidate string.

    Args:
        target: Target value to match. Non-string, empty, or oversized values
            return ``None``.
        candidates: Iterable of candidate values. Single-pass iterables are
            supported; non-string, empty, or oversized candidates are skipped.
        case_insensitive: If ``True``, compare lowercased strings while
            returning the original candidate string.
        max_distance: Optional maximum edit distance accepted. Candidates
            farther than ``max_distance`` are ignored.
        max_length: Maximum string length (in characters) eligible for matching.
        max_candidates: Maximum number of items consumed from ``candidates``
            before aborting and returning ``None``.
        max_work: Maximum number of DP cells evaluated across all candidates
            before aborting and returning ``None``.

    Returns:
        The closest matching candidate string, or ``None`` if no suitable match
        was found within the configured bounds.
    """
    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance must be non-negative.")
    if not isinstance(target, str) or len(target) == 0 or len(target) > max_length:
        return None

    norm_target = target.casefold() if case_insensitive else target
    target_len = len(norm_target)

    best_candidate: Optional[str] = None
    best_distance: Optional[int] = None
    work_used = 0

    for seen, candidate in enumerate(candidates, start=1):
        if seen > max_candidates:
            return None
        if (
            not isinstance(candidate, str)
            or len(candidate) == 0
            or len(candidate) > max_length
        ):
            continue

        norm_candidate = candidate.casefold() if case_insensitive else candidate

        # Determine the strictest distance that can beat or tie-break the current best.
        if best_distance is not None and best_candidate is not None:
            limit: Optional[int] = (
                best_distance if candidate < best_candidate else best_distance - 1
            )
            if max_distance is not None and (limit is None or max_distance < limit):
                limit = max_distance
        else:
            limit = max_distance

        if limit is not None:
            if limit < 0:
                continue
            if abs(target_len - len(norm_candidate)) > limit:
                continue

        distance, cells = _osa_distance_with_work(
            norm_target, norm_candidate, max_distance=limit
        )
        work_used += cells
        if work_used > max_work:
            return None

        if limit is not None and distance > limit:
            continue

        if (
            best_distance is None
            or best_candidate is None
            or distance < best_distance
            or (distance == best_distance and candidate < best_candidate)
        ):
            best_distance = distance
            best_candidate = candidate

    return best_candidate
