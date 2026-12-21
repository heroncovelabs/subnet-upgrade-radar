"""Detect self-sustaining SQLite write-lock convoys behind Hrana gateway 503 bursts.

Pure stdlib and side-effect free: nothing here performs I/O, reads the clock
or touches a database. Inputs are plain mappings so the detector can be fed
from gateway access logs, proxy metrics or replay fixtures.

Signals
-------
``gateway_503``
    A gateway returned HTTP 503 for a request, typically after its Hrana
    stream timeout expired while the request was queued for the write lock.
``begin_immediate``
    A request issued ``BEGIN IMMEDIATE`` (a write transaction that takes the
    database write lock up front) and reported how long it waited for the
    lock before it was granted.

Convoy mechanics
----------------
An open ``BEGIN IMMEDIATE`` waits out SQLite's busy timeout. When it gives up
it surfaces as a gateway 503 *and* as one more waiter that starts counting
from the beginning of the queue. If requests keep arriving faster than the
writer drains them, a single slow writer keeps the queue permanently
non-empty: the backlog feeds on itself and every new arrival is doomed to time
out. Flagging that self-sustaining state early is the purpose of this module.

Engine
------
The detector is a fixed-grid simulation on its own sampled clock:

* the window ``[start, start + window)`` (half-open, like every window in this
  package) is cut into ``bin_seconds``-wide bins with
  ``n_bins = round(window / bin_seconds)``;
* a ``gateway_503`` event lands in bin ``floor((t - start) / bin_seconds)``;
* a ``begin_immediate`` event contributes its ``latency_ms`` to the same bin;
* events outside ``[start, start + window)`` are ignored.

A window is classified ``stalled`` only when every condition holds:

1. at least ``min_503_count`` gateway 503 events were observed;
2. the 503 events cover at least ``min_active_bins_503`` distinct bins and at
   least ``min_active_span_ratio * burst_span_bins`` where
   ``burst_span_bins`` is the burst's own extent from its first to its last
   active bin, so a late-starting convoy still qualifies while a single-spike
   bin does not;
3. the mean ``BEGIN IMMEDIATE`` latency is at least ``locked_latency_ms``
   (writes are queueing behind the lock, not just slow);
4. the worst ``BEGIN IMMEDIATE`` latency is at least ``peak_wait_ms`` (some
   waiter was parked long enough to threaten the gateway timeout);
5. the summed ``BEGIN IMMEDIATE`` latency covers at least
   ``min_wait_overlap_ratio`` of the burst's own span, i.e. the queue stayed
   busy across the burst rather than rallying for one isolated sample.

``insufficient_data`` means the window cannot be classified yet: there were
no 503s and no lock wait reached ``locked_latency_ms``, so there is no
lock-pressure signal to judge. It is never a stall. Any other window that does
not stall is ``healthy`` and carries a ``convoy_risk`` grade (``high``,
``elevated`` or ``low``): each criterion contributes its normalized progress,
and the weighted shortfall from 1.0 maps to the grade. A window meeting every
criterion has a shortfall of zero and is always ``stalled``.

:func:`simulate_convoy` is a small closed-loop sample generator for demos and
tests, and :func:`render_markdown_report` renders a deterministic verdict for
incident notes in the public repo or the private repo. Graded checks in this
package exercise the detector against synthetic replay fixtures only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "BEGIN_IMMEDIATE",
    "DEFAULT_DETECTOR_CONFIG",
    "DEFAULT_SIMULATION",
    "GATEWAY_503",
    "STATUS_HEALTHY",
    "STATUS_INSUFFICIENT_DATA",
    "STATUS_STALLED",
    "BinStats",
    "ConvoyDetectorConfig",
    "ConvoyReport",
    "ConvoySimulation",
    "detect_write_convoy",
    "render_markdown_report",
    "simulate_convoy",
]

GATEWAY_503 = "gateway_503"
BEGIN_IMMEDIATE = "begin_immediate"

STATUS_STALLED = "stalled"
STATUS_HEALTHY = "healthy"
STATUS_INSUFFICIENT_DATA = "insufficient_data"

_RISK_LOW = "low"
_RISK_ELEVATED = "elevated"
_RISK_HIGH = "high"

# Weighted shortfall (0 = every criterion met, 1 = none met) -> risk grade for
# windows that did not stall. The high band sits just above the largest
# shortfall a single unmet criterion can cause (the 0.30 count weight), so
# "high" implies at least two criteria are failing.
_ELEVATED_SHORTFALL = 0.45
_HIGH_SHORTFALL = 0.30
# Non-stalled stall_probability stays below this ceiling so 1.0 means "stalled".
_OPEN_PROBABILITY_CEILING = 0.9999

# Relative weights of the five stall criteria (must sum to 1.0).
_WEIGHT_COUNT = 0.30
_WEIGHT_SPAN = 0.15
_WEIGHT_LATENCY = 0.25
_WEIGHT_PEAK = 0.10
_WEIGHT_OVERLAP = 0.20

# Open (non-stalled) checks listed in ``ConvoyReport.stall_reasons``.
CHECK_NOT_ENOUGH_503 = "not_enough_503_events"
CHECK_BURST_TOO_SPARSE = "burst_too_sparse"
CHECK_LATENCY_BELOW_LOCKED = "latency_below_locked_threshold"
CHECK_PEAK_WAIT_BELOW_THRESHOLD = "peak_wait_below_threshold"
CHECK_WAIT_OVERLAP_LOW = "wait_overlap_too_low"

_MAX_BINS = 1_000_000
_MARKDOWN_PUNCTUATION = frozenset("\\`*_{}[]()#+-.!|<>")
_FLOAT_EPSILON = 1e-9


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _progress(value: float, limit: float) -> float:
    """Progress of ``value`` toward ``limit`` in ``[0, 1]``; 1.0 when the limit is zero."""
    if limit <= 0:
        return 1.0
    return _clamp(value / limit, 0.0, 1.0)


def _as_float(value: Any, name: str) -> float:
    if not _is_number(value):
        raise TypeError(f"{name} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class ConvoyDetectorConfig:
    """Thresholds and grid settings for :func:`detect_write_convoy`.

    Defaults follow a common Hrana gateway deployment: a 5 s ``BEGIN
    IMMEDIATE`` busy timeout, 1 s bins, and at least six 503s across two or
    more bins before a stall is declared.

    ``bin_seconds``
        Width of one grid slot; ``window_seconds / bin_seconds`` is rounded to
        the number of bins.
    ``busy_timeout_ms``
        SQLite busy timeout; a ``BEGIN IMMEDIATE`` wait reaching it is counted
        as ``timed_out`` (the 503 the queue produced itself).
    ``locked_latency_ms``
        Mean ``BEGIN IMMEDIATE`` wait that counts as lock-bound.
    ``peak_wait_ms``
        Worst single ``BEGIN IMMEDIATE`` wait that counts as near-timeout.
    ``min_503_count`` / ``min_active_bins_503``
        Minimum 503 events and distinct active bins for a sustained burst.
    ``min_active_span_ratio`` / ``min_wait_overlap_ratio``
        Required share of the burst span covered by active bins, and by the
        summed lock waits.
    """

    bin_seconds: float = 1.0
    busy_timeout_ms: float = 5000.0
    locked_latency_ms: float = 250.0
    peak_wait_ms: float = 4000.0
    min_503_count: int = 6
    min_active_bins_503: int = 2
    min_active_span_ratio: float = 0.1
    min_wait_overlap_ratio: float = 0.25

    def __post_init__(self) -> None:
        for name in ("bin_seconds", "busy_timeout_ms", "locked_latency_ms",
                     "peak_wait_ms", "min_active_span_ratio",
                     "min_wait_overlap_ratio"):
            value = getattr(self, name)
            if not _is_number(value):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.bin_seconds <= 0:
            raise ValueError("bin_seconds must be positive")
        for name in ("min_503_count", "min_active_bins_503"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.min_active_span_ratio > 1:
            raise ValueError("min_active_span_ratio must be within [0, 1]")
        if self.min_wait_overlap_ratio > 1:
            raise ValueError("min_wait_overlap_ratio must be within [0, 1]")


#: Frozen default thresholds shared by every entry point.
DEFAULT_DETECTOR_CONFIG = ConvoyDetectorConfig()


@dataclass(frozen=True)
class BinStats:
    """Counts aggregated for one ``[start + i*bin, start + (i+1)*bin)`` slot.

    ``gateway_503`` counts 503 events in the slot; ``begin_immediate`` counts
    latency samples attributed to it; ``total_wait_ms`` is their summed lock
    wait; ``max_wait_ms`` is the worst single wait; ``timed_out`` counts waits
    that reached the busy timeout, i.e. the 503s the queue produced itself.
    """

    index: int
    start_seconds: float
    gateway_503: int
    begin_immediate: int
    total_wait_ms: float
    max_wait_ms: float
    timed_out: int


@dataclass(frozen=True)
class ConvoyReport:
    """Verdict for a single analysis window.

    ``status`` is ``"stalled"``, ``"healthy"`` or ``"insufficient_data"``.
    ``convoy_risk`` is ``"high"`` for a stall and otherwise grades proximity to
    one. ``stall_probability`` is a deterministic estimate in ``[0, 1]``:
    ``1.0`` for a stall and ``0.0`` for ``insufficient_data`` or low risk; for
    elevated and high risk it is the larger of the shortfall-based and
    backlog-occupancy estimates, capped below ``1.0``.

    ``stall_reasons`` lists the open checks for a window that is not stalled
    (empty for a stall). ``latency_samples_ms`` holds every in-window
    ``BEGIN IMMEDIATE`` wait sorted by ``(t, latency_ms)``, so it does not
    depend on input order, and ``stall_fraction_at_least`` reports the share of
    those samples that waited at least a given number of milliseconds.
    """

    status: str
    convoy_risk: str
    stall_probability: float
    stall_reasons: tuple[str, ...]
    window_seconds: float
    bin_seconds: float
    n_bins: int
    active_bins: int
    gateway_503_count: int
    begin_immediate_count: int
    timed_out_count: int
    mean_wait_ms: float
    max_wait_ms: float
    wait_overlap_ratio: float
    latency_threshold_ms: float
    peak_threshold_ms: float
    first_503_bin: int | None
    last_503_bin: int | None
    bins: tuple[BinStats, ...]
    latency_samples_ms: tuple[float, ...]

    @property
    def stalled(self) -> bool:
        """True when the window is classified as a lock convoy stall."""
        return self.status == STATUS_STALLED

    def stall_fraction_at_least(self, wait_ms: float) -> float:
        """Fraction of ``begin_immediate`` samples waiting at least ``wait_ms``."""
        if not _is_number(wait_ms):
            raise TypeError("wait_ms must be a number")
        if not math.isfinite(float(wait_ms)):
            raise ValueError("wait_ms must be finite")
        if self.begin_immediate_count == 0:
            return 0.0
        threshold = float(wait_ms)
        over = sum(1 for latency in self.latency_samples_ms if latency >= threshold)
        return over / self.begin_immediate_count


@dataclass(frozen=True)
class ConvoySimulation:
    """Parameters for the closed-loop write convoy model.

    ``writer_service_ms`` is how long one write transaction holds the SQLite
    write lock and ``gateway_timeout_ms`` is the Hrana gateway timeout; writers
    arrive every ``request_interval_ms``. When the service time exceeds the
    arrival interval the queue saturates and every request is eventually
    doomed to time out.
    """

    writer_service_ms: float = 600.0
    gateway_timeout_ms: float = 5000.0
    request_interval_ms: float = 200.0
    run_segments: int = 200
    bin_ms: float = 100.0
    warmup_bins: int = 50

    def __post_init__(self) -> None:
        for name in ("writer_service_ms", "gateway_timeout_ms", "request_interval_ms",
                     "bin_ms"):
            value = getattr(self, name)
            if not _is_number(value):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("run_segments", "warmup_bins"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


#: Default closed-loop parameters: a saturated queue (service > arrival interval).
DEFAULT_SIMULATION = ConvoySimulation()


def _event_times(events: Mapping[str, Any], kind: str, start: float,
                 end: float, *, with_latency: bool) -> list[tuple[float, float]]:
    """Validate the events under ``events[kind]`` and keep those inside the window."""
    raw = events.get(kind, ())
    if raw is None:
        raw = ()
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError(f"events[{kind!r}] must be an iterable of events")
    out: list[tuple[float, float]] = []
    for position, item in enumerate(raw):
        label = f"{kind}[{position}]"
        if isinstance(item, Mapping):
            if "t" not in item:
                raise ValueError(f"{label} is missing 't'")
            raw_t: Any = item["t"]
            if with_latency:
                if "latency_ms" not in item:
                    raise ValueError(f"{label} is missing 'latency_ms'")
                raw_latency: Any = item["latency_ms"]
            else:
                raw_latency = 0.0
        elif with_latency and isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError(f"{label} must be a (t, latency_ms) pair")
            raw_t, raw_latency = item
        elif not with_latency:
            raw_t = item
            raw_latency = 0.0
        else:
            raise TypeError(
                f"{label} must be a mapping with 't'/'latency_ms' or a (t, latency_ms) pair"
            )
        if not _is_number(raw_t):
            raise TypeError(f"{label} timestamp must be a number")
        t = float(raw_t)
        if not math.isfinite(t):
            raise ValueError(f"{label} timestamp must be finite")
        latency = 0.0
        if with_latency:
            if not _is_number(raw_latency):
                raise TypeError(f"{label} latency_ms must be a number")
            latency = float(raw_latency)
            if not math.isfinite(latency):
                raise ValueError(f"{label} latency_ms must be finite")
            if latency < 0:
                raise ValueError(f"{label} latency_ms must be non-negative")
        if start <= t < end:
            out.append((t, latency))
    return out


def _attribute_bin(t: float, start: float, width: float, n_bins: int) -> int:
    """Bin index in ``[0, n_bins - 1]`` for an in-window ``t``."""
    return max(0, min(n_bins - 1, int(math.floor((t - start) / width))))


def _backlog_stall_probability(service_seconds: float, net_arrivals_per_second: float,
                               busy_timeout_ms: float) -> float:
    """Backlog-occupancy estimate of ``P(a new arrival times out)``.

    A single-server queue with deterministic service time ``service_seconds``
    and net arrivals ``lambda`` has utilization ``rho = lambda * service``.
    When ``rho >= 1`` the backlog never drains, so every new arrival times out
    (probability 1). When ``rho < 1`` the steady-state backlog scaled by the
    service time is geometric with parameter ``rho``, hence the probability
    that a new arrival waits longer than the busy timeout is
    ``rho ** (1 + floor(timeout / service))``.
    """
    if service_seconds <= 0 or net_arrivals_per_second <= 0 or busy_timeout_ms <= 0:
        return 0.0
    rho = net_arrivals_per_second * service_seconds
    if rho >= 1.0:
        return 1.0
    ceiling = 1 + int(math.floor((busy_timeout_ms / 1000.0) / service_seconds))
    return _clamp(rho ** ceiling, 0.0, 1.0)


def detect_write_convoy(
    events: Mapping[str, Any],
    *,
    start_seconds: float = 0.0,
    window_seconds: float = 180.0,
    config: ConvoyDetectorConfig | None = None,
) -> ConvoyReport:
    """Classify one window of gateway 503s and ``BEGIN IMMEDIATE`` latencies.

    ``events`` maps ``"gateway_503"`` to event timestamps (numbers or mappings
    with numeric ``"t"``) and ``"begin_immediate"`` to ``(t, latency_ms)``
    pairs or mappings with numeric ``"t"`` and ``"latency_ms"``. Timestamps
    are relative to ``start_seconds``; the window is the half-open interval
    ``[start_seconds, start_seconds + window_seconds)`` and events outside it
    are ignored.

    Raises ``TypeError`` or ``ValueError`` for malformed inputs; an empty
    event mapping is valid and yields ``insufficient_data``.
    """
    cfg = DEFAULT_DETECTOR_CONFIG if config is None else config
    if not isinstance(cfg, ConvoyDetectorConfig):
        raise TypeError("config must be a ConvoyDetectorConfig or None")

    start = _as_float(start_seconds, "start_seconds")
    window = _as_float(window_seconds, "window_seconds")
    if window <= 0:
        raise ValueError("window_seconds must be positive")
    if not isinstance(events, Mapping):
        raise TypeError("events must be a mapping keyed by 'gateway_503' and 'begin_immediate'")

    width = cfg.bin_seconds
    n_bins = int(round(window / width))
    if n_bins < 1:
        raise ValueError("window_seconds is shorter than one bin")
    if n_bins > _MAX_BINS:
        raise ValueError("window_seconds yields too many bins for bin_seconds")
    end = start + window

    gateways = _event_times(events, GATEWAY_503, start, end, with_latency=False)
    latencies = _event_times(events, BEGIN_IMMEDIATE, start, end, with_latency=True)

    gateway_per_bin = [0] * n_bins
    for t, _ in gateways:
        gateway_per_bin[_attribute_bin(t, start, width, n_bins)] += 1

    queued_per_bin = [0] * n_bins
    waits_per_bin = [0.0] * n_bins
    max_per_bin = [0.0] * n_bins
    timeout_per_bin = [0] * n_bins
    for t, latency in latencies:
        index = _attribute_bin(t, start, width, n_bins)
        queued_per_bin[index] += 1
        waits_per_bin[index] += latency
        if latency > max_per_bin[index]:
            max_per_bin[index] = latency
        if latency >= cfg.busy_timeout_ms:
            timeout_per_bin[index] += 1

    bins = tuple(
        BinStats(
            index=index,
            start_seconds=start + index * width,
            gateway_503=gateway_per_bin[index],
            begin_immediate=queued_per_bin[index],
            total_wait_ms=waits_per_bin[index],
            max_wait_ms=max_per_bin[index],
            timed_out=timeout_per_bin[index],
        )
        for index in range(n_bins)
    )

    gateway_count = len(gateways)
    latency_count = len(latencies)
    active_bins = sum(1 for b in bins if b.gateway_503 > 0)
    timed_out_count = sum(b.timed_out for b in bins)
    total_wait_ms = sum(b.total_wait_ms for b in bins)
    max_wait_ms = max((b.max_wait_ms for b in bins), default=0.0)
    mean_wait_ms = total_wait_ms / latency_count if latency_count else 0.0
    threshold_ms = cfg.locked_latency_ms
    peak_threshold_ms = cfg.peak_wait_ms

    span_indexes = [b.index for b in bins if b.gateway_503 > 0]
    first_503_bin = span_indexes[0] if span_indexes else None
    last_503_bin = span_indexes[-1] if span_indexes else None
    burst_span_bins = (
        last_503_bin - first_503_bin + 1
        if first_503_bin is not None and last_503_bin is not None
        else 0
    )

    # Wait overlap: how much of the burst's own active span was spent queued
    # for the lock. Measured against the burst span (not the whole window) so
    # a genuine convoy that starts late in the window still counts as
    # continuous; a set of isolated samples with gaps between them does not.
    burst_span_seconds = burst_span_bins * width
    overlap_basis_seconds = burst_span_seconds if burst_span_seconds > 0 else window
    wait_overlap_ratio = min(1.0, total_wait_ms / (overlap_basis_seconds * 1000.0))

    enough = cfg.min_503_count == 0 or gateway_count >= cfg.min_503_count
    # The burst must be sustained: 503s spread over many distinct bins rather
    # than piled into one spiky bin. A single-bin spike fails both
    # ``min_active_bins_503`` and the spread test.
    span_floor = max(1, burst_span_bins)
    span_ok = (
        active_bins >= cfg.min_active_bins_503
        and active_bins >= cfg.min_active_span_ratio * span_floor
    )
    latency_ok = mean_wait_ms >= threshold_ms or threshold_ms <= 0
    peak_ok = max_wait_ms >= peak_threshold_ms or peak_threshold_ms <= 0
    overlap_ok = wait_overlap_ratio >= cfg.min_wait_overlap_ratio

    stalled = enough and span_ok and latency_ok and peak_ok and overlap_ok
    # There is nothing to classify until a lock-pressure signal exists: no
    # gateway 503 and no lock wait has reached ``locked_latency_ms``. Any
    # other window is judged ``healthy`` or ``stalled``.
    no_pressure = gateway_count == 0 and not latency_ok
    reasons: list[str] = []
    if stalled:
        status = STATUS_STALLED
        convoy_risk = _RISK_HIGH
        stall_probability = 1.0
    elif no_pressure:
        status = STATUS_INSUFFICIENT_DATA
        convoy_risk = _RISK_LOW
        stall_probability = 0.0
        reasons = [CHECK_NOT_ENOUGH_503]
        if latency_count > 0:
            reasons.append(CHECK_LATENCY_BELOW_LOCKED)
    else:
        status = STATUS_HEALTHY
        if not enough:
            reasons.append(CHECK_NOT_ENOUGH_503)
        elif not span_ok:
            reasons.append(CHECK_BURST_TOO_SPARSE)
        if not latency_ok:
            reasons.append(CHECK_LATENCY_BELOW_LOCKED)
        if not peak_ok:
            reasons.append(CHECK_PEAK_WAIT_BELOW_THRESHOLD)
        if not overlap_ok:
            reasons.append(CHECK_WAIT_OVERLAP_LOW)

        progress = (
            _WEIGHT_COUNT * _progress(gateway_count, cfg.min_503_count),
            _WEIGHT_SPAN * min(
                _progress(active_bins, cfg.min_active_span_ratio * max(1, burst_span_bins)),
                _progress(active_bins, cfg.min_active_bins_503),
            ),
            _WEIGHT_LATENCY * _progress(mean_wait_ms, threshold_ms),
            _WEIGHT_PEAK * _progress(max_wait_ms, peak_threshold_ms),
            _WEIGHT_OVERLAP * _progress(wait_overlap_ratio, cfg.min_wait_overlap_ratio),
        )
        shortfall = _clamp(1.0 - sum(progress), 0.0, 1.0)
        if shortfall < _FLOAT_EPSILON:
            shortfall = 0.0
        if shortfall <= _HIGH_SHORTFALL:
            convoy_risk = _RISK_HIGH
        elif shortfall <= _ELEVATED_SHORTFALL:
            convoy_risk = _RISK_ELEVATED
        else:
            convoy_risk = _RISK_LOW

        if convoy_risk == _RISK_LOW:
            stall_probability = 0.0
        else:
            service_seconds = (
                (mean_wait_ms / 1000.0) if latency_ok and latency_count
                else max(threshold_ms, 1.0) / 1000.0
            )
            service_seconds = max(service_seconds, 1e-6)
            net_arrivals_per_second = max(0.0, (gateway_count - latency_count) / window)
            backlog_probability = _backlog_stall_probability(
                service_seconds, net_arrivals_per_second, cfg.busy_timeout_ms
            )
            shortfall_probability = _clamp(0.5 + (1.0 - shortfall) / 2.0, 0.0, 1.0)
            stall_probability = min(
                _OPEN_PROBABILITY_CEILING,
                max(backlog_probability, shortfall_probability),
            )

    return ConvoyReport(
        status=status,
        convoy_risk=convoy_risk,
        stall_probability=round(_clamp(stall_probability, 0.0, 1.0), 4),
        stall_reasons=tuple(reasons),
        window_seconds=round(window, 6),
        bin_seconds=round(width, 6),
        n_bins=n_bins,
        active_bins=active_bins,
        gateway_503_count=gateway_count,
        begin_immediate_count=latency_count,
        timed_out_count=timed_out_count,
        mean_wait_ms=round(mean_wait_ms, 3),
        max_wait_ms=round(max_wait_ms, 3),
        wait_overlap_ratio=round(wait_overlap_ratio, 4),
        latency_threshold_ms=round(threshold_ms, 3),
        peak_threshold_ms=round(peak_threshold_ms, 3),
        first_503_bin=first_503_bin,
        last_503_bin=last_503_bin,
        bins=bins,
        latency_samples_ms=tuple(
            round(latency, 6) for _, latency in sorted(latencies, key=lambda item: (item[0], item[1]))
        ),
    )


def simulate_convoy(spec: ConvoySimulation | None = None) -> dict[str, Any]:
    """Run the closed-loop queue offline and return deterministic observations.

    Returns ``{"events": {...}, "start_seconds", "window_seconds", "bins",
    "dropped"}`` where ``events`` has the same shape :func:`detect_write_convoy`
    consumes, so a caller can replay the trace straight into the detector
    without touching a live gateway or database. The model advances one bin at
    a time: a writer arrives every ``request_interval_ms``, each write holds
    the lock for ``writer_service_ms`` and a waiter times out once its wait
    exceeds ``gateway_timeout_ms`` (emitting a gateway 503 instead of a
    latency sample).
    """
    sim = DEFAULT_SIMULATION if spec is None else spec
    if not isinstance(sim, ConvoySimulation):
        raise TypeError("spec must be a ConvoySimulation or None")

    service_bins = max(1, int(math.ceil(sim.writer_service_ms / sim.bin_ms)))
    timeout_bins = max(1, int(math.ceil(sim.gateway_timeout_ms / sim.bin_ms)))
    request_bins = max(1, int(math.ceil(sim.request_interval_ms / sim.bin_ms)))
    n_bins = max(1, sim.run_segments)

    backlog = 0
    dropped = 0
    gateway_events: list[dict[str, float]] = []
    latency_events: list[dict[str, float]] = []
    for index in range(sim.warmup_bins, sim.warmup_bins + n_bins):
        if index % request_bins == 0:
            backlog += 1
        if backlog > 0:
            wait_bins = backlog * service_bins
            t = (index - sim.warmup_bins) * sim.bin_ms / 1000.0
            if wait_bins > timeout_bins:
                dropped += 1
                gateway_events.append({"t": t, "latency_ms": float(timeout_bins * sim.bin_ms)})
            else:
                latency_events.append({"t": t, "latency_ms": float(wait_bins * sim.bin_ms)})
        if index % service_bins == 0:
            backlog = max(0, backlog - 1)

    return {
        "events": {
            GATEWAY_503: gateway_events,
            BEGIN_IMMEDIATE: latency_events,
        },
        "start_seconds": 0.0,
        "window_seconds": n_bins * sim.bin_ms / 1000.0,
        "bins": n_bins,
        "dropped": dropped,
    }


def _escape_markdown(text: str) -> str:
    """Escape markdown punctuation so free-form text renders literally."""
    return "".join("\\" + char if char in _MARKDOWN_PUNCTUATION else char for char in text)


def _single_line(text: str) -> str:
    return " ".join(text.split())


def render_markdown_report(report: ConvoyReport, *, heading: str = "Write convoy verdict") -> str:
    """Render a :class:`ConvoyReport` as a deterministic markdown block.

    The output is stable for a given report: fixed field order, plain ASCII
    separators and no clock, path, environment or host data. ``heading`` is
    escaped literally, so markdown syntax in it cannot inject structure.
    """
    if not isinstance(report, ConvoyReport):
        raise TypeError("report must be a ConvoyReport")
    if not isinstance(heading, str):
        raise TypeError("heading must be a string")
    title = _escape_markdown(_single_line(heading)) or "Write convoy verdict"

    verdict = "STALLED" if report.stalled else report.status.replace("_", " ").upper()
    lines = [
        f"### {title}",
        "",
        f"- **Verdict:** {verdict}",
        f"- **Convoy risk:** {report.convoy_risk}",
        f"- **Stall probability:** {report.stall_probability:.4f}",
        f"- **Gateway 503 events:** {report.gateway_503_count} across "
        f"{report.active_bins} of {report.n_bins} bins",
        f"- **BEGIN IMMEDIATE samples:** {report.begin_immediate_count} "
        f"(timed out: {report.timed_out_count})",
        f"- **Mean wait:** {report.mean_wait_ms:.1f} ms (locked threshold "
        f"{report.latency_threshold_ms:.1f} ms, peak threshold "
        f"{report.peak_threshold_ms:.1f} ms, max {report.max_wait_ms:.1f} ms)",
        f"- **Wait overlap:** {report.wait_overlap_ratio:.2%} of burst span "
        f"({report.window_seconds:.1f} s window)",
    ]
    if report.stall_reasons:
        lines.append(f"- **Open checks:** {', '.join(report.stall_reasons)}")
    lines.append("")
    lines.append("Contour (503 count per bin):")
    lines.append("")
    for stat in report.bins:
        lines.append(
            f"{stat.index:03d} {stat.start_seconds:.1f}s 503={stat.gateway_503} "
            f"begin={stat.begin_immediate} wait_ms={stat.total_wait_ms:.1f}"
        )
    return "\n".join(lines) + "\n"
