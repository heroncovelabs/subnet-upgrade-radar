import math

import pytest

from subnet_upgrade_radar.queue_runway_hours_estimator import (
    DEFAULT_WINDOW_S,
    STATUS_DRAINING,
    STATUS_EMPTY,
    STATUS_STALLED,
    Completion,
    TierRunway,
    estimate_queue_runways,
)

NOW = 100_000


def _completions(tier, count, *, start=NOW, step=60):
    return [Completion(tier, start - i * step) for i in range(count)]


def test_default_window_is_two_hours():
    assert DEFAULT_WINDOW_S == 7200


def test_projects_runway_per_tier_sorted_by_label():
    completions = (
        _completions("public repo", 20)
        + _completions("private repo", 5)
        + _completions("Graded", 8)
    )
    result = estimate_queue_runways(
        {"public repo": 50, "private repo": 10, "Graded": 0},
        completions,
        now=NOW,
    )
    assert result == [
        TierRunway("Graded", 0, 8, 4.0, 0.0, STATUS_EMPTY),
        TierRunway("private repo", 10, 5, 2.5, 4.0, STATUS_DRAINING),
        TierRunway("public repo", 50, 20, 10.0, 5.0, STATUS_DRAINING),
    ]


def test_tier_without_recent_completions_is_stalled():
    result = estimate_queue_runways({"private repo": 3}, [], now=NOW)
    assert result == [TierRunway("private repo", 3, 0, 0.0, None, STATUS_STALLED)]


def test_window_boundaries_exclude_start_and_include_now():
    completions = [
        Completion("public repo", NOW - DEFAULT_WINDOW_S),  # exactly at start: excluded
        Completion("public repo", NOW - DEFAULT_WINDOW_S + 1),
        Completion("public repo", NOW),
        Completion("public repo", 0),  # far outside the window
    ]
    [runway] = estimate_queue_runways({"public repo": 4}, completions, now=NOW)
    assert runway.completed_in_window == 2
    assert runway.throughput_per_hour == 1.0
    assert runway.hours_until_empty == 4.0


def test_custom_window_changes_throughput():
    completions = _completions("Graded", 6, step=60)  # all within the last 6 minutes
    [runway] = estimate_queue_runways({"Graded": 30}, completions, now=NOW, window_s=1800)
    assert runway.throughput_per_hour == 12.0
    assert runway.hours_until_empty == 2.5


def test_hours_are_rounded_to_four_decimals():
    [runway] = estimate_queue_runways(
        {"public repo": 1}, _completions("public repo", 3), now=NOW
    )
    assert runway.throughput_per_hour == 1.5
    assert runway.hours_until_empty == 0.6667


def test_result_is_deterministic_and_input_is_not_mutated():
    pending = {"public repo": 7, "private repo": 2}
    completions = _completions("public repo", 4) + _completions("private repo", 1)
    pending_copy = dict(pending)
    completions_copy = list(completions)
    first = estimate_queue_runways(pending, completions, now=NOW)
    second = estimate_queue_runways(pending, list(reversed(completions)), now=NOW)
    assert first == second
    assert pending == pending_copy
    assert completions == completions_copy


def test_accepts_generator_of_completions():
    gen = (Completion("Graded", NOW - i) for i in range(2))
    [runway] = estimate_queue_runways({"Graded": 1}, gen, now=NOW)
    assert runway.hours_until_empty == 1.0


def test_empty_mapping_returns_empty_list():
    assert estimate_queue_runways({}, [], now=NOW) == []


@pytest.mark.parametrize(
    "pending, error",
    [
        ({"public repo": -1}, ValueError),
        ({"public repo": True}, TypeError),
        ({"public repo": 1.5}, TypeError),
        ({"": 1}, ValueError),
        ({"   ": 1}, ValueError),
        ({7: 1}, TypeError),
    ],
)
def test_rejects_invalid_pending_depths(pending, error):
    with pytest.raises(error):
        estimate_queue_runways(pending, [], now=NOW)


def test_rejects_non_mapping_pending():
    with pytest.raises(TypeError):
        estimate_queue_runways([("public repo", 1)], [], now=NOW)


@pytest.mark.parametrize(
    "now, window_s, error",
    [
        (-1, DEFAULT_WINDOW_S, ValueError),
        (math.nan, DEFAULT_WINDOW_S, ValueError),
        (math.inf, DEFAULT_WINDOW_S, ValueError),
        ("100", DEFAULT_WINDOW_S, TypeError),
        (True, DEFAULT_WINDOW_S, TypeError),
        (NOW, 0, ValueError),
        (NOW, -60, ValueError),
        (NOW, math.inf, ValueError),
        (NOW, None, TypeError),
    ],
)
def test_rejects_invalid_now_and_window(now, window_s, error):
    with pytest.raises(error):
        estimate_queue_runways({"public repo": 1}, [], now=now, window_s=window_s)


@pytest.mark.parametrize(
    "completion, error",
    [
        (("public repo", NOW), TypeError),
        (Completion("Graded", NOW), ValueError),  # unknown tier
        (Completion("public repo", NOW + 1), ValueError),  # after now
        (Completion("public repo", -5), ValueError),
        (Completion("public repo", math.nan), ValueError),
        (Completion("public repo", "now"), TypeError),
        (Completion("", NOW), ValueError),
        (Completion(None, NOW), TypeError),
    ],
)
def test_rejects_invalid_completions(completion, error):
    with pytest.raises(error):
        estimate_queue_runways({"public repo": 1}, [completion], now=NOW)
