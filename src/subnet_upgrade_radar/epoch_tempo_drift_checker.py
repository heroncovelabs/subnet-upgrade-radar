"""Epoch tempo and block-cadence drift checker (stdlib only).

Estimates the timestamps of upcoming epoch boundaries from observed block
samples, measures how far the observed block cadence drifts from the nominal
block time, and detects epochs in which no weight-set landed (missed windows).

A subnet's epoch boundary falls on every block ``b`` where
``(b + netuid + 1) % (tempo + 1) == 0``.  The epoch ending at boundary ``B``
covers blocks ``(B - tempo - 1, B]``; a weight-set in that range counts for it.

All functions are pure: no clock reads, no randomness, no I/O.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

DEFAULT_BLOCK_TIME_S = 12.0
DEFAULT_DRIFT_TOLERANCE = 0.05

STATUS_OK = "ok"
STATUS_DRIFTING = "drifting"
STATUS_INSUFFICIENT = "insufficient_data"


def _int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _num(name: str, value: Any, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def is_boundary(block: int, netuid: int, tempo: int) -> bool:
    """Return True when ``block`` is an epoch boundary for the subnet."""
    block = _int("block", block, 0)
    netuid = _int("netuid", netuid, 0)
    tempo = _int("tempo", tempo, 1)
    return (block + netuid + 1) % (tempo + 1) == 0


def next_boundary_block(after_block: int, netuid: int, tempo: int) -> int:
    """First boundary block strictly greater than ``after_block``."""
    after_block = _int("after_block", after_block, 0)
    netuid = _int("netuid", netuid, 0)
    tempo = _int("tempo", tempo, 1)
    period = tempo + 1
    rem = (after_block + netuid + 1) % period
    return after_block + (period - rem)


def boundaries_between(start_block: int, end_block: int, netuid: int, tempo: int) -> list[int]:
    """All boundary blocks ``b`` with ``start_block < b <= end_block``."""
    start_block = _int("start_block", start_block, 0)
    end_block = _int("end_block", end_block, 0)
    if end_block < start_block:
        raise ValueError("end_block must be >= start_block")
    out = []
    b = next_boundary_block(start_block, netuid, tempo)
    period = tempo + 1
    while b <= end_block:
        out.append(b)
        b += period
    return out


def _clean_samples(samples: Iterable[Any]) -> list[tuple[int, float]]:
    out: dict[int, float] = {}
    for s in samples:
        try:
            block, ts = s
        except (TypeError, ValueError):
            raise TypeError("each sample must be a (block, timestamp_s) pair") from None
        block = _int("block", block, 0)
        ts = _num("timestamp", ts)
        if block in out and out[block] != ts:
            raise ValueError(f"conflicting timestamps for block {block}")
        out[block] = ts
    ordered = sorted(out.items())
    for (b0, t0), (b1, t1) in zip(ordered, ordered[1:]):
        if t1 <= t0:
            raise ValueError(f"timestamps must increase with block ({b0} -> {b1})")
    return ordered


def estimate_block_time(samples: Iterable[Any], *, robust: bool = True) -> Optional[float]:
    """Observed seconds per block.

    ``robust=True`` uses the median of per-block pace between consecutive
    samples; otherwise the overall span ``(t_last - t_first) / (b_last - b_first)``.
    Returns ``None`` with fewer than two distinct blocks.
    """
    pts = _clean_samples(samples)
    if len(pts) < 2:
        return None
    if not robust:
        return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
    paces = [(t1 - t0) / (b1 - b0) for (b0, t0), (b1, t1) in zip(pts, pts[1:])]
    return statistics.median(paces)


def estimate_next_boundaries(
    samples: Iterable[Any],
    netuid: int,
    tempo: int,
    *,
    count: int = 3,
    block_time_s: Optional[float] = None,
) -> list[dict]:
    """Estimate timestamps of the next ``count`` boundaries after the last sample.

    Uses ``block_time_s`` if given, else the observed block time.  Each entry
    has ``block``, ``blocks_until`` and ``eta_timestamp`` (seconds).
    """
    count = _int("count", count, 0)
    pts = _clean_samples(samples)
    if not pts:
        raise ValueError("at least one sample is required")
    if block_time_s is None:
        bt = estimate_block_time(pts)
        if bt is None:
            raise ValueError("block_time_s required with fewer than two samples")
    else:
        bt = _num("block_time_s", block_time_s, positive=True)
    last_block, last_ts = pts[-1]
    out = []
    b = last_block
    for _ in range(count):
        b = next_boundary_block(b, netuid, tempo)
        out.append({"block": b, "blocks_until": b - last_block,
                    "eta_timestamp": last_ts + (b - last_block) * bt})
    return out


def detect_missed_windows(
    weight_set_blocks: Iterable[int],
    netuid: int,
    tempo: int,
    *,
    start_block: int,
    end_block: int,
) -> list[dict]:
    """Return epochs ending in ``(start_block, end_block]`` with no weight-set.

    A weight-set at block ``w`` covers the epoch whose boundary ``B`` satisfies
    ``B - tempo - 1 < w <= B``.  Each result has ``boundary``, ``window_start``
    (exclusive) and ``window_end`` (inclusive).  Incomplete trailing epochs
    (boundary > ``end_block``) are not reported.
    """
    ws = sorted({_int("weight_set_block", w, 0) for w in weight_set_blocks})
    out = []
    for b in boundaries_between(start_block, end_block, netuid, tempo):
        lo = b - tempo - 1
        if not any(lo < w <= b for w in ws):
            out.append({"boundary": b, "window_start": lo, "window_end": b})
    return out


@dataclass(frozen=True)
class DriftReport:
    netuid: int
    tempo: int
    nominal_block_time_s: float
    observed_block_time_s: Optional[float]
    drift_ratio: Optional[float]
    expected_epoch_seconds: float
    observed_epoch_seconds: Optional[float]
    status: str
    next_boundaries: tuple
    missed_windows: tuple

    def as_dict(self) -> dict:
        return {
            "netuid": self.netuid, "tempo": self.tempo,
            "nominal_block_time_s": self.nominal_block_time_s,
            "observed_block_time_s": self.observed_block_time_s,
            "drift_ratio": self.drift_ratio,
            "expected_epoch_seconds": self.expected_epoch_seconds,
            "observed_epoch_seconds": self.observed_epoch_seconds,
            "status": self.status,
            "next_boundaries": [dict(x) for x in self.next_boundaries],
            "missed_windows": [dict(x) for x in self.missed_windows],
        }


def check_epoch_drift(
    samples: Sequence[Any],
    netuid: int,
    tempo: int,
    *,
    weight_set_blocks: Optional[Iterable[int]] = None,
    nominal_block_time_s: float = DEFAULT_BLOCK_TIME_S,
    tolerance: float = DEFAULT_DRIFT_TOLERANCE,
    count: int = 3,
) -> DriftReport:
    """Combine cadence drift, next-boundary estimates and missed-window checks.

    ``drift_ratio`` is ``observed / nominal - 1``; status is ``drifting`` when
    its magnitude exceeds ``tolerance``.  Missed windows are checked from the
    first to the last sample block when ``weight_set_blocks`` is given.
    """
    nominal = _num("nominal_block_time_s", nominal_block_time_s, positive=True)
    tol = _num("tolerance", tolerance)
    if tol < 0:
        raise ValueError("tolerance must be >= 0")
    _int("netuid", netuid, 0)
    _int("tempo", tempo, 1)
    pts = _clean_samples(samples)
    observed = estimate_block_time(pts)
    ratio = None if observed is None else observed / nominal - 1.0
    if ratio is None:
        status = STATUS_INSUFFICIENT
    else:
        status = STATUS_DRIFTING if abs(ratio) > tol else STATUS_OK
    nxt: list[dict] = []
    if pts:
        nxt = estimate_next_boundaries(
            pts, netuid, tempo, count=count,
            block_time_s=observed if observed is not None else nominal)
    missed: list[dict] = []
    if weight_set_blocks is not None and len(pts) >= 2:
        missed = detect_missed_windows(
            weight_set_blocks, netuid, tempo,
            start_block=pts[0][0], end_block=pts[-1][0])
    return DriftReport(
        netuid=netuid, tempo=tempo, nominal_block_time_s=nominal,
        observed_block_time_s=observed, drift_ratio=ratio,
        expected_epoch_seconds=(tempo + 1) * nominal,
        observed_epoch_seconds=None if observed is None else (tempo + 1) * observed,
        status=status, next_boundaries=tuple(nxt), missed_windows=tuple(missed))
