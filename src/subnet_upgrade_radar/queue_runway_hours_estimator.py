"""Per-tier queue runway estimation (stdlib only).

The runway of a queue tier is the number of hours until its pending tasks
are drained, assuming it keeps completing tasks at the rate observed over a
trailing window (two hours by default)::

    throughput_per_hour = completions_in_window / (window_s / 3600)
    hours_until_empty   = pending / throughput_per_hour

A completion falls inside the window when ``now - window_s < completed_at <=
now``.  Tiers are free-form labels such as ``"public repo"``, ``"private
repo"`` or ``"Graded"``.  Every result depends only on the arguments: there
is no clock, randomness or shared state, and the inputs are never mutated.

Each tier is reported with one of three statuses:

* ``"empty"`` -- nothing is pending, so the runway is ``0.0`` hours;
* ``"draining"`` -- tasks are pending and completing, so the runway is finite;
* ``"stalled"`` -- tasks are pending but none completed within the window,
  so the runway is unbounded and reported as ``None``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "DEFAULT_WINDOW_S",
    "HOURS_DECIMALS",
    "STATUS_DRAINING",
    "STATUS_EMPTY",
    "STATUS_STALLED",
    "Completion",
    "TierRunway",
    "estimate_queue_runways",
]

DEFAULT_WINDOW_S = 2 * 60 * 60
"""Trailing throughput window: two hours, in seconds."""

HOURS_DECIMALS = 4
"""Decimal places kept on reported throughput and runway hours."""

STATUS_EMPTY = "empty"
STATUS_DRAINING = "draining"
STATUS_STALLED = "stalled"

_SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class Completion:
    """One task completed by a queue tier.

    Attributes:
        tier: Label of the tier that completed the task.
        completed_at: Completion time in seconds since an arbitrary epoch.
    """

    tier: str
    completed_at: float


@dataclass(frozen=True)
class TierRunway:
    """Runway projection for one queue tier.

    Attributes:
        tier: Tier label.
        pending: Number of tasks waiting in the tier.
        completed_in_window: Completions observed within the trailing window.
        throughput_per_hour: Completions per hour over the window.
        hours_until_empty: Projected hours until the tier is drained, or
            ``None`` when the tier is stalled.
        status: ``"empty"``, ``"draining"`` or ``"stalled"``.
    """

    tier: str
    pending: int
    completed_in_window: int
    throughput_per_hour: float
    hours_until_empty: float | None
    status: str


def _tier(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty str")
    return value


def _seconds(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be an int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value!r}")
    return value


def _pending(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _round(value: Fraction) -> float:
    return round(float(value), HOURS_DECIMALS)


def estimate_queue_runways(
    pending_by_tier: Mapping[str, int],
    completions: Iterable[Completion],
    *,
    now: float,
    window_s: float = DEFAULT_WINDOW_S,
) -> list[TierRunway]:
    """Project hours until each tier's queue is empty.

    Args:
        pending_by_tier: Pending task depth per tier.  Every tier that appears
            in ``completions`` must be listed here (with ``0`` if drained).
        completions: Completed tasks, in any order.  Completions older than
            the window are ignored.
        now: Reference time in seconds; completions after it are rejected.
        window_s: Length of the trailing throughput window in seconds.

    Returns:
        One :class:`TierRunway` per tier in ``pending_by_tier``, sorted by
        tier label.

    Raises:
        TypeError: for wrongly typed arguments, tiers, depths or timestamps.
        ValueError: for blank tiers, negative depths, negative or non-finite
            times, a non-positive window, completions after ``now`` or
            completions for a tier missing from ``pending_by_tier``.
    """
    if not isinstance(pending_by_tier, Mapping):
        raise TypeError(
            f"pending_by_tier must be a mapping, got {type(pending_by_tier).__name__}"
        )
    now = _seconds(now, "now")
    window_s = _seconds(window_s, "window_s")
    if window_s == 0:
        raise ValueError("window_s must be > 0")

    depths = {
        _tier(tier, "tier"): _pending(depth, f"pending_by_tier[{tier!r}]")
        for tier, depth in pending_by_tier.items()
    }
    counts = dict.fromkeys(depths, 0)
    window_start = now - window_s
    for index, completion in enumerate(completions):
        if not isinstance(completion, Completion):
            raise TypeError(
                f"completions[{index}] must be a Completion, got {type(completion).__name__}"
            )
        tier = _tier(completion.tier, f"completions[{index}].tier")
        completed_at = _seconds(completion.completed_at, f"completions[{index}].completed_at")
        if tier not in depths:
            raise ValueError(f"completions[{index}] names unknown tier {tier!r}")
        if completed_at > now:
            raise ValueError(f"completions[{index}] is after now: {completed_at!r} > {now!r}")
        if completed_at > window_start:
            counts[tier] += 1

    window_hours = Fraction(window_s) / _SECONDS_PER_HOUR
    runways = []
    for tier in sorted(depths):
        pending = depths[tier]
        completed = counts[tier]
        throughput = completed / window_hours
        if pending == 0:
            hours: float | None = 0.0
            status = STATUS_EMPTY
        elif completed == 0:
            hours = None
            status = STATUS_STALLED
        else:
            hours = _round(pending / throughput)
            status = STATUS_DRAINING
        runways.append(
            TierRunway(
                tier=tier,
                pending=pending,
                completed_in_window=completed,
                throughput_per_hour=_round(throughput),
                hours_until_empty=hours,
                status=status,
            )
        )
    return runways
