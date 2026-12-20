"""Validator vtrust drift detection over rolling windows (stdlib only).

The series is injected as an iterable of points, each either a mapping with an
integer ``block`` and a numeric ``vtrust`` or a ``(block, vtrust)`` pair.
Blocks must be unique non-negative integers and vtrust values finite numbers
in ``[0, 1]``.  Points are ordered by block, so input order does not matter.

``options`` is an optional mapping:

* ``window`` -- number of points in each rolling window (int >= 1, default
  :data:`DEFAULT_WINDOW`);
* ``threshold`` -- minimum absolute change between window means that counts
  as drift (number > 0, default :data:`DEFAULT_THRESHOLD`).

At every split point with a full window on each side,
:func:`detectValidatorVtrustDrift` compares the mean of the ``window`` points
before the split with the mean of the ``window`` points from the split on.
Consecutive split points drifting in the same direction describe one shift,
so each such run yields a single :class:`VtrustDrift` at its largest
magnitude (earliest split on ties).  Events are ordered by block.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_WINDOW",
    "VtrustDrift",
    "detectValidatorVtrustDrift",
]

DEFAULT_WINDOW = 5
DEFAULT_THRESHOLD = 0.05

DIRECTION_UP = "up"
DIRECTION_DOWN = "down"

_PRECISION = 9
"""Decimal places kept for means and magnitudes so float noise cannot leak out."""


@dataclass(frozen=True)
class VtrustDrift:
    """One shift in validator vtrust between two adjacent rolling windows."""

    block: int
    direction: str
    magnitude: float
    before_mean: float
    after_mean: float
    window: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _parse_options(options: Mapping[str, Any] | None) -> tuple[int, float]:
    """Return validated ``(window, threshold)`` from ``options``."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    unknown = sorted(set(options) - {"window", "threshold"})
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(map(str, unknown))}")
    window = options.get("window", DEFAULT_WINDOW)
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(f"window must be an int, got {type(window).__name__}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    threshold = options.get("threshold", DEFAULT_THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"threshold must be a number, got {type(threshold).__name__}")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be a finite number > 0, got {threshold!r}")
    return window, float(threshold)


def _parse_point(point: Any) -> tuple[Any, Any]:
    """Return the raw ``(block, vtrust)`` of a mapping or pair point."""
    if isinstance(point, Mapping):
        if "block" not in point or "vtrust" not in point:
            raise ValueError("each point mapping needs 'block' and 'vtrust'")
        return point["block"], point["vtrust"]
    if isinstance(point, (tuple, list)):
        if len(point) != 2:
            raise ValueError(f"each point pair must have 2 items, got {len(point)}")
        return point[0], point[1]
    raise TypeError(f"each point must be a mapping or (block, vtrust) pair, got {type(point).__name__}")


def _normalize(series: Iterable[Any]) -> list[tuple[int, float]]:
    """Return validated ``(block, vtrust)`` points sorted by block."""
    if isinstance(series, (str, bytes, Mapping)) or not isinstance(series, Iterable):
        raise TypeError("series must be an iterable of points")
    points: dict[int, float] = {}
    for point in series:
        block, vtrust = _parse_point(point)
        if isinstance(block, bool) or not isinstance(block, int):
            raise TypeError(f"block must be an int, got {type(block).__name__}")
        if block < 0:
            raise ValueError(f"block must be non-negative, got {block}")
        if block in points:
            raise ValueError(f"duplicate block {block}")
        if isinstance(vtrust, bool) or not isinstance(vtrust, (int, float)):
            raise TypeError(f"vtrust at block {block} must be a number, got {type(vtrust).__name__}")
        if not math.isfinite(vtrust) or not 0.0 <= vtrust <= 1.0:
            raise ValueError(f"vtrust at block {block} must be within [0, 1], got {vtrust!r}")
        points[block] = float(vtrust)
    return sorted(points.items())


def _event(block: int, before: float, after: float, window: int) -> VtrustDrift:
    delta = after - before
    direction = DIRECTION_UP if delta > 0 else DIRECTION_DOWN
    magnitude = round(abs(delta), _PRECISION)
    before = round(before, _PRECISION)
    after = round(after, _PRECISION)
    return VtrustDrift(
        block=block,
        direction=direction,
        magnitude=magnitude,
        before_mean=before,
        after_mean=after,
        window=window,
        detail=(
            f"Validator vtrust drifted {direction} by {magnitude:.4f} at block {block} "
            f"(mean {before:.4f} -> {after:.4f} over {window}-point windows)."
        ),
    )


def detectValidatorVtrustDrift(
    series: Iterable[Any], options: Mapping[str, Any] | None = None
) -> list[VtrustDrift]:
    """Report vtrust shifts between adjacent rolling windows of ``series``.

    Returns an empty list when the series has fewer than ``2 * window``
    points.  Raises ``TypeError`` for malformed input types and ``ValueError``
    for missing fields, duplicate or negative blocks, out-of-range vtrust and
    invalid or unknown options.
    """
    window, threshold = _parse_options(options)
    points = _normalize(series)
    values = [vtrust for _, vtrust in points]

    events: list[VtrustDrift] = []
    peak: VtrustDrift | None = None
    for split in range(window, len(values) - window + 1):
        before = math.fsum(values[split - window : split]) / window
        after = math.fsum(values[split : split + window]) / window
        if round(abs(after - before), _PRECISION) < threshold:
            candidate = None
        else:
            candidate = _event(points[split][0], before, after, window)
        if peak is not None and (candidate is None or candidate.direction != peak.direction):
            events.append(peak)
            peak = None
        if candidate is not None and (peak is None or candidate.magnitude > peak.magnitude):
            peak = candidate
    if peak is not None:
        events.append(peak)
    return events
