"""Rolling ``BEGIN IMMEDIATE`` write-probe latency tracking (stdlib only).

A *write probe* opens a write transaction with ``BEGIN IMMEDIATE`` and rolls
it back straight away.  The time it takes to acquire the write lock is a
direct measure of lock contention on the database that backs the radar's
public repo and private repo state.  :func:`time_write_probe` runs one probe
against any DB-API connection (for example :mod:`sqlite3`) using an
injectable clock, so tests can drive it deterministically.

:class:`WriteLockLatencyTracker` keeps the most recent ``window_size`` probe
latencies and reports, through :class:`WriteLockLatencySnapshot`:

* ``p50_ms`` / ``p95_ms`` -- nearest-rank percentiles of the window, so every
  reported value is an observed latency and no interpolation is involved;
* ``max_ms`` -- the slowest probe in the window;
* ``contention_streak`` -- consecutive most recent probes slower than
  ``threshold_ms`` (strictly greater, default :data:`DEFAULT_THRESHOLD_MS`);
* ``escalate`` -- ``True`` once contention is *sustained*: the streak holds at
  least ``sustained_probes`` probes **and** spans at least ``sustained_s``
  seconds between its first and latest probe.

The streak is tracked independently of the window, so a window smaller than
the streak never hides sustained contention.  Probe timestamps are caller
supplied seconds (for example from :func:`time.monotonic`) and must never
decrease.  No clock, randomness or I/O is used by the tracker itself.
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_SUSTAINED_PROBES",
    "DEFAULT_SUSTAINED_S",
    "DEFAULT_THRESHOLD_MS",
    "DEFAULT_WINDOW_SIZE",
    "WriteLockLatencySnapshot",
    "WriteLockLatencyTracker",
    "WriteProbe",
    "nearest_rank_percentile",
    "time_write_probe",
]

DEFAULT_WINDOW_SIZE = 120
"""Number of most recent probes kept for the percentile window."""

DEFAULT_THRESHOLD_MS = 500.0
"""Probe latency, in milliseconds, above which a probe counts as contended."""

DEFAULT_SUSTAINED_PROBES = 3
"""Minimum consecutive contended probes before escalation."""

DEFAULT_SUSTAINED_S = 30.0
"""Minimum seconds between the first and latest contended probe of a streak."""


def _number(value: Any, field: str) -> float:
    """Return ``value`` as a finite non-negative float (``bool`` is rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be an int or float, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result < 0:
        raise ValueError(f"{field} must be >= 0, got {value!r}")
    return result


def _positive_int(value: Any, field: str) -> int:
    """Return ``value`` as an int >= 1 (``bool`` is rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field} must be >= 1, got {value}")
    return value


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Return the nearest-rank ``percentile`` (0 < p <= 100) of ``values``.

    The result is the ``ceil(p / 100 * n)``-th smallest value, so it is always
    one of the inputs.  ``values`` need not be sorted and is not mutated.
    """
    if not values:
        raise ValueError("values must not be empty")
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError(f"percentile must be an int or float, got {type(percentile).__name__}")
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    ordered = sorted(values)
    rank = math.ceil(percentile / 100 * len(ordered))
    return ordered[rank - 1]


@dataclass(frozen=True)
class WriteProbe:
    """One ``BEGIN IMMEDIATE`` probe result.

    Attributes:
        at_s: Time the probe completed, in caller-supplied seconds.
        latency_ms: Time taken to acquire the write lock, in milliseconds.
    """

    at_s: float
    latency_ms: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "at_s", _number(self.at_s, "at_s"))
        object.__setattr__(self, "latency_ms", _number(self.latency_ms, "latency_ms"))


@dataclass(frozen=True)
class WriteLockLatencySnapshot:
    """Rolling write-lock latency summary at the latest probe.

    Attributes:
        sample_count: Probes currently in the window.
        p50_ms: Nearest-rank median latency, or ``None`` when empty.
        p95_ms: Nearest-rank 95th percentile latency, or ``None`` when empty.
        max_ms: Slowest latency in the window, or ``None`` when empty.
        contention_streak: Consecutive latest probes above the threshold.
        contention_since_s: Timestamp of the streak's first probe, or ``None``.
        contention_duration_s: Seconds spanned by the streak (``0.0`` if none).
        escalate: ``True`` when the streak meets both sustain rules.
        reason: One-line human-readable explanation of the state.
    """

    sample_count: int
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None
    contention_streak: int
    contention_since_s: float | None
    contention_duration_s: float
    escalate: bool
    reason: str


class WriteLockLatencyTracker:
    """Rolling window of write-probe latencies with sustained-contention escalation."""

    def __init__(
        self,
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        threshold_ms: float = DEFAULT_THRESHOLD_MS,
        sustained_probes: int = DEFAULT_SUSTAINED_PROBES,
        sustained_s: float = DEFAULT_SUSTAINED_S,
    ) -> None:
        self._window: deque[WriteProbe] = deque(
            maxlen=_positive_int(window_size, "window_size")
        )
        self._threshold_ms = _number(threshold_ms, "threshold_ms")
        self._sustained_probes = _positive_int(sustained_probes, "sustained_probes")
        self._sustained_s = _number(sustained_s, "sustained_s")
        self._last_at_s: float | None = None
        self._streak = 0
        self._streak_start_s: float | None = None

    @property
    def threshold_ms(self) -> float:
        """Latency above which a probe counts as contended."""
        return self._threshold_ms

    def record(self, at_s: float, latency_ms: float) -> WriteLockLatencySnapshot:
        """Record one probe and return the updated snapshot.

        Raises:
            TypeError: for non-numeric (or ``bool``) arguments.
            ValueError: for negative or non-finite values, or a timestamp
                earlier than the previously recorded probe.
        """
        probe = WriteProbe(at_s=at_s, latency_ms=latency_ms)
        if self._last_at_s is not None and probe.at_s < self._last_at_s:
            raise ValueError(
                f"at_s must not decrease: {probe.at_s!r} < {self._last_at_s!r}"
            )
        self._last_at_s = probe.at_s
        self._window.append(probe)
        if probe.latency_ms > self._threshold_ms:
            if self._streak == 0:
                self._streak_start_s = probe.at_s
            self._streak += 1
        else:
            self._streak = 0
            self._streak_start_s = None
        return self.snapshot()

    def snapshot(self) -> WriteLockLatencySnapshot:
        """Return the current rolling summary without recording a probe."""
        latencies = [probe.latency_ms for probe in self._window]
        duration = 0.0
        if self._streak_start_s is not None and self._last_at_s is not None:
            duration = self._last_at_s - self._streak_start_s
        escalate = (
            self._streak >= self._sustained_probes and duration >= self._sustained_s
        )
        return WriteLockLatencySnapshot(
            sample_count=len(latencies),
            p50_ms=nearest_rank_percentile(latencies, 50) if latencies else None,
            p95_ms=nearest_rank_percentile(latencies, 95) if latencies else None,
            max_ms=max(latencies) if latencies else None,
            contention_streak=self._streak,
            contention_since_s=self._streak_start_s,
            contention_duration_s=duration,
            escalate=escalate,
            reason=self._reason(len(latencies), duration, escalate),
        )

    def _reason(self, count: int, duration: float, escalate: bool) -> str:
        if count == 0:
            return "no write probes recorded"
        if self._streak == 0:
            return f"no write-lock contention above {self._threshold_ms:g} ms"
        state = "sustained" if escalate else "transient"
        return (
            f"{state} write-lock contention: {self._streak} probe(s) above "
            f"{self._threshold_ms:g} ms over {duration:g} s"
        )


def time_write_probe(
    connection: Any, clock: Callable[[], float] = time.perf_counter
) -> float:
    """Run one ``BEGIN IMMEDIATE`` / ``ROLLBACK`` probe and return its latency in ms.

    ``clock`` returns seconds; it is read immediately before and after the
    ``BEGIN IMMEDIATE`` statement, so only lock acquisition is timed.  The
    transaction is always rolled back and never writes data.  Database errors
    (for example a lock timeout) propagate to the caller.
    """
    started = clock()
    connection.execute("BEGIN IMMEDIATE")
    try:
        finished = clock()
    finally:
        connection.execute("ROLLBACK")
    return _number((finished - started) * 1000.0, "latency_ms")
