import itertools
import math

import pytest

from subnet_upgrade_radar.circuit_breaker_tuning_advisor import (
    ThresholdRecommendation,
    false_trip_probability,
    recommend_threshold,
    recommendation_table,
)


def _brute_force_lane(threshold, acceptance_rate, window_requests):
    total = 0.0
    for outcomes in itertools.product((True, False), repeat=window_requests):
        streak = 0
        tripped = False
        for accepted in outcomes:
            streak = 0 if accepted else streak + 1
            tripped = tripped or streak >= threshold
        if tripped:
            misses = outcomes.count(False)
            total += (1 - acceptance_rate) ** misses * acceptance_rate ** (window_requests - misses)
    return total


@pytest.mark.parametrize("threshold", [1, 2, 3, 4])
@pytest.mark.parametrize("acceptance_rate", [0.3, 0.75, 0.95])
def test_single_lane_matches_brute_force_enumeration(threshold, acceptance_rate):
    expected = _brute_force_lane(threshold, acceptance_rate, 8)
    assert false_trip_probability(threshold, acceptance_rate, 8) == pytest.approx(expected, abs=1e-12)


def test_known_closed_forms():
    p, q = 0.9, 0.1
    assert false_trip_probability(1, p, 5) == pytest.approx(1 - p**5)
    assert false_trip_probability(5, p, 5) == pytest.approx(q**5)
    assert false_trip_probability(2, p, 3) == pytest.approx(q**2 + p * q**2)


def test_concurrency_combines_independent_lanes():
    lane = false_trip_probability(3, 0.8, 50)
    pipeline = false_trip_probability(3, 0.8, 50, concurrency=4)
    assert pipeline == pytest.approx(1 - (1 - lane) ** 4)
    assert pipeline > lane


def test_probability_monotonic_in_threshold_rate_and_concurrency():
    by_threshold = [false_trip_probability(k, 0.9, 200) for k in range(1, 8)]
    assert by_threshold == sorted(by_threshold, reverse=True)
    by_rate = [false_trip_probability(3, rate, 200) for rate in (0.5, 0.7, 0.9, 0.99)]
    assert by_rate == sorted(by_rate, reverse=True)
    by_lanes = [false_trip_probability(4, 0.9, 200, concurrency=c) for c in (1, 2, 8, 32)]
    assert by_lanes == sorted(by_lanes)


def test_degenerate_rates_and_windows():
    assert false_trip_probability(1, 1.0, 100, concurrency=16) == 0.0
    assert false_trip_probability(3, 0.0, 3) == 1.0
    assert false_trip_probability(4, 0.0, 3) == 0.0
    assert false_trip_probability(10, 0.2, 9, concurrency=100) == 0.0


def test_tiny_probabilities_keep_precision():
    probability = false_trip_probability(10, 0.99, 100, concurrency=2)
    assert 0.0 < probability < 1e-17
    assert math.isfinite(probability)


def test_recommend_threshold_picks_smallest_threshold_within_target():
    result = recommend_threshold(0.9, 8, window_requests=1000, target_false_trip_probability=0.01)
    assert isinstance(result, ThresholdRecommendation)
    assert result.feasible
    k = result.recommended_threshold
    assert result.false_trip_probability <= 0.01
    assert result.false_trip_probability == false_trip_probability(k, 0.9, 1000, 8)
    assert false_trip_probability(k - 1, 0.9, 1000, 8) > 0.01


def test_recommended_threshold_grows_with_concurrency_and_miss_rate():
    by_lanes = [recommend_threshold(0.9, c).recommended_threshold for c in (1, 4, 16, 64)]
    assert by_lanes == sorted(by_lanes)
    assert by_lanes[0] < by_lanes[-1]
    by_rate = [recommend_threshold(rate, 4).recommended_threshold for rate in (0.99, 0.9, 0.7, 0.5)]
    assert by_rate == sorted(by_rate)
    assert by_rate[0] < by_rate[-1]


def test_perfect_acceptance_recommends_threshold_one():
    result = recommend_threshold(1.0, 32)
    assert result.recommended_threshold == 1
    assert result.false_trip_probability == 0.0


def test_infeasible_target_reports_no_threshold():
    result = recommend_threshold(0.0, 2, window_requests=100, max_threshold=10)
    assert not result.feasible
    assert result.recommended_threshold is None
    assert result.false_trip_probability == 1.0
    assert result.max_threshold == 10


def test_recommendation_is_deterministic():
    first = recommend_threshold(0.85, 12, window_requests=500, target_false_trip_probability=0.001)
    second = recommend_threshold(0.85, 12, window_requests=500, target_false_trip_probability=0.001)
    assert first == second


def test_recommendation_table_is_sorted_and_deduplicated():
    rows = recommendation_table([0.99, 0.9, 0.99], [8, 1], window_requests=300)
    assert [(row.acceptance_rate, row.concurrency) for row in rows] == [
        (0.9, 1),
        (0.9, 8),
        (0.99, 1),
        (0.99, 8),
    ]
    assert rows[1] == recommend_threshold(0.9, 8, window_requests=300)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"threshold": 0, "acceptance_rate": 0.9}, ValueError),
        ({"threshold": 1.5, "acceptance_rate": 0.9}, TypeError),
        ({"threshold": True, "acceptance_rate": 0.9}, TypeError),
        ({"threshold": 2, "acceptance_rate": 1.5}, ValueError),
        ({"threshold": 2, "acceptance_rate": -0.1}, ValueError),
        ({"threshold": 2, "acceptance_rate": float("nan")}, ValueError),
        ({"threshold": 2, "acceptance_rate": "0.9"}, TypeError),
        ({"threshold": 2, "acceptance_rate": 0.9, "window_requests": 0}, ValueError),
        ({"threshold": 2, "acceptance_rate": 0.9, "concurrency": 0}, ValueError),
        ({"threshold": 2, "acceptance_rate": 0.9, "concurrency": False}, TypeError),
    ],
)
def test_false_trip_probability_rejects_invalid_input(kwargs, error):
    with pytest.raises(error):
        false_trip_probability(**kwargs)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"target_false_trip_probability": 0.0}, ValueError),
        ({"target_false_trip_probability": 1.1}, ValueError),
        ({"target_false_trip_probability": float("inf")}, ValueError),
        ({"max_threshold": 0}, ValueError),
        ({"window_requests": -5}, ValueError),
        ({"window_requests": 10.0}, TypeError),
    ],
)
def test_recommend_threshold_rejects_invalid_input(kwargs, error):
    with pytest.raises(error):
        recommend_threshold(0.9, 4, **kwargs)


def test_recommendation_table_rejects_empty_or_invalid_axes():
    with pytest.raises(ValueError):
        recommendation_table([], [1])
    with pytest.raises(ValueError):
        recommendation_table([0.9], [])
    with pytest.raises(ValueError):
        recommendation_table([0.9], [0])
    with pytest.raises(TypeError):
        recommendation_table([None], [1])
