"""Circuit-breaker false-trip probabilities and consecutive-miss threshold advice.

A pipeline runs ``concurrency`` independent lanes. Each lane keeps its own
consecutive-miss counter and trips the pipeline breaker once it observes
``threshold`` misses in a row. While the pipeline is healthy every request is
accepted independently with the baseline ``acceptance_rate``, so any trip is a
*false* trip caused purely by an unlucky streak.

The probability that a single lane sees a run of at least ``threshold`` misses
within ``window_requests`` requests is computed exactly with a dynamic program
over the current trailing-miss run length. Lanes are independent, so the
pipeline trips if any lane trips.

Stdlib only, deterministic, and side-effect free.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_WINDOW_REQUESTS = 1000
DEFAULT_TARGET_FALSE_TRIP_PROBABILITY = 0.01
DEFAULT_MAX_THRESHOLD = 64


@dataclass(frozen=True)
class ThresholdRecommendation:
    """Advice for one ``(acceptance_rate, concurrency)`` operating point.

    ``recommended_threshold`` is the smallest consecutive-miss threshold whose
    pipeline false-trip probability is at most ``target_false_trip_probability``,
    or ``None`` when no threshold up to ``max_threshold`` satisfies the target.
    ``false_trip_probability`` is the probability at the recommended threshold,
    or at ``max_threshold`` when no recommendation could be made.
    """

    acceptance_rate: float
    concurrency: int
    window_requests: int
    target_false_trip_probability: float
    max_threshold: int
    recommended_threshold: int | None
    false_trip_probability: float

    @property
    def feasible(self) -> bool:
        return self.recommended_threshold is not None


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_probability(name: str, value: object, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    if not allow_zero and value == 0:
        raise ValueError(f"{name} must be greater than 0")
    return float(value)


def _lane_trip_probability(threshold: int, acceptance_rate: float, window_requests: int) -> float:
    miss_rate = 1.0 - acceptance_rate
    if threshold > window_requests or miss_rate == 0.0:
        return 0.0
    if acceptance_rate == 0.0:
        return 1.0

    # run[j] = probability of not having tripped yet with a trailing run of j misses.
    run = [0.0] * threshold
    run[0] = 1.0
    tripped = 0.0
    for _ in range(window_requests):
        tripped += miss_rate * run[-1]
        survivors = sum(run)
        run = [acceptance_rate * survivors] + [miss_rate * value for value in run[:-1]]
    return min(max(tripped, 0.0), 1.0)


def false_trip_probability(
    threshold: int,
    acceptance_rate: float,
    window_requests: int = DEFAULT_WINDOW_REQUESTS,
    concurrency: int = 1,
) -> float:
    """Return the probability that a healthy pipeline trips within the window.

    ``window_requests`` is the number of requests each lane handles during the
    observation window; ``concurrency`` is the number of independent lanes.
    """
    _require_int("threshold", threshold, 1)
    rate = _require_probability("acceptance_rate", acceptance_rate)
    _require_int("window_requests", window_requests, 1)
    _require_int("concurrency", concurrency, 1)

    lane = _lane_trip_probability(threshold, rate, window_requests)
    if lane >= 1.0:
        return 1.0
    # 1 - (1 - lane) ** concurrency, computed without cancellation for tiny values.
    return min(max(-math.expm1(concurrency * math.log1p(-lane)), 0.0), 1.0)


def recommend_threshold(
    acceptance_rate: float,
    concurrency: int,
    *,
    window_requests: int = DEFAULT_WINDOW_REQUESTS,
    target_false_trip_probability: float = DEFAULT_TARGET_FALSE_TRIP_PROBABILITY,
    max_threshold: int = DEFAULT_MAX_THRESHOLD,
) -> ThresholdRecommendation:
    """Recommend the smallest consecutive-miss threshold meeting the target.

    Smaller thresholds react faster to real outages, so the minimal threshold
    that keeps the false-trip probability within budget is preferred.
    """
    rate = _require_probability("acceptance_rate", acceptance_rate)
    _require_int("concurrency", concurrency, 1)
    _require_int("window_requests", window_requests, 1)
    target = _require_probability(
        "target_false_trip_probability", target_false_trip_probability, allow_zero=False
    )
    _require_int("max_threshold", max_threshold, 1)

    probability = 1.0
    for threshold in range(1, max_threshold + 1):
        probability = false_trip_probability(threshold, rate, window_requests, concurrency)
        if probability <= target:
            return ThresholdRecommendation(
                acceptance_rate=rate,
                concurrency=concurrency,
                window_requests=window_requests,
                target_false_trip_probability=target,
                max_threshold=max_threshold,
                recommended_threshold=threshold,
                false_trip_probability=probability,
            )
    return ThresholdRecommendation(
        acceptance_rate=rate,
        concurrency=concurrency,
        window_requests=window_requests,
        target_false_trip_probability=target,
        max_threshold=max_threshold,
        recommended_threshold=None,
        false_trip_probability=probability,
    )


def recommendation_table(
    acceptance_rates: Iterable[float],
    concurrencies: Iterable[int],
    *,
    window_requests: int = DEFAULT_WINDOW_REQUESTS,
    target_false_trip_probability: float = DEFAULT_TARGET_FALSE_TRIP_PROBABILITY,
    max_threshold: int = DEFAULT_MAX_THRESHOLD,
) -> tuple[ThresholdRecommendation, ...]:
    """Return recommendations for every acceptance-rate/concurrency pair.

    Rows are ordered by ascending acceptance rate, then ascending concurrency,
    with duplicate inputs collapsed, so the output is independent of input order.
    """
    rates = sorted({_require_probability("acceptance_rate", rate) for rate in acceptance_rates})
    lanes = sorted({_require_int("concurrency", lane, 1) for lane in concurrencies})
    if not rates:
        raise ValueError("acceptance_rates must not be empty")
    if not lanes:
        raise ValueError("concurrencies must not be empty")
    return tuple(
        recommend_threshold(
            rate,
            lane,
            window_requests=window_requests,
            target_false_trip_probability=target_false_trip_probability,
            max_threshold=max_threshold,
        )
        for rate in rates
        for lane in lanes
    )
