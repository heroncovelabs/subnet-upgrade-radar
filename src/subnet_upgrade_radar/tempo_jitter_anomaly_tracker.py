"""Track per-subnet block-interval jitter against expected tempo (stdlib only).

Each block observation names the subnet it belongs to and when the block was
produced.  An observation is a mapping (or object) with:

* ``netuid`` -- subnet identifier, a non-negative ``int`` or digit ``str``;
* ``block`` -- block number, a non-negative ``int`` (optional, but required
  for every observation within one subnet when any one of them carries it);
* ``timestamp`` -- block time as a finite ``int``/``float`` number of seconds
  since the Unix epoch (``bool`` is rejected) or an ISO-8601 date/time string,
  e.g. ``"2026-01-01T00:00:00Z"``.  Naive ISO strings are read as UTC.  An
  observation that names both ``block`` and ``timestamp`` may also carry an
  explicit ``interval`` (seconds since the previous block of the subnet),
  which is used instead of the difference of two timestamps.

A two-item ``(timestamp, netuid)`` tuple is accepted as a bare observation
when no block numbers are needed (``block`` and ``previous_block`` are then
``None``).  Observations may arrive in any order and subnets may be
interleaved.  Per subnet they are ordered by ``block`` when blocks are given,
else by ``timestamp``, and the *intervals* are the elapsed seconds between
consecutive blocks (the first block of a subnet has no interval).  Blocks are
per subnet: the same block number on two subnets is fine, while duplicate or
time-reversed blocks within one subnet raise ``ValueError``.

The *expected tempo* of a subnet is ``tempo`` blocks (``options["tempo"]``):
the expected block interval is ``expected_interval = tempo * block_time_s``
seconds, where ``block_time_s`` defaults to :data:`DEFAULT_BLOCK_TIME_S` (12
seconds on Finney).  When ``expected_interval_s`` is given instead, it is used
directly.  ``tempo`` and ``expected_interval_s`` are mutually exclusive.

The *jitter* of an interval is ``interval - expected_interval``: positive when
the subnet ran slower than its tempo, negative when it ran faster.  Each
subnet is tracked on its own, so one subnet's anomaly never distorts another
subnet's baseline.  For every interval with a preceding history, a rolling
z-score is computed from the intervals of the same subnet that lie in a
window ending just before it: the last ``window`` intervals (default
:data:`DEFAULT_WINDOW`, ``0`` meaning "all previous intervals of the subnet").

* With ``robust=False`` (the default) the baseline is the arithmetic mean of
  the window and the dispersion is the sample standard deviation (``n - 1``
  denominator), with ``epsilon`` (:data:`DEFAULT_EPSILON`) used when the
  standard deviation is zero.  The z-score is ``(interval - mean) / stdev``.
* With ``robust=True`` the baseline is the median of the window and the
  dispersion is the median absolute deviation scaled by :data:`MAD_SCALE`
  (:math:`1.4826`, so it is a consistent estimator of the normal standard
  deviation), again with ``epsilon`` when the dispersion is zero.

``baseline_mean_s`` and ``baseline_std_s`` always report the window's mean and
sample standard deviation (of the window the z-score actually used), so a
record lets the caller recompute the plain statistics whatever the mode.

There are four possible outcomes, kept in :data:`OUTCOMES` order:

* ``"warmup"`` -- the baseline window holds fewer than ``min_samples``
  intervals (:data:`DEFAULT_MIN_SAMPLES`, 3); no z-score is reported
  (``z_score`` is ``None``) and the interval is never flagged.  The first
  interval of a subnet always has no baseline.
* ``"normal"`` -- ``|z_score| < z_threshold``;
* ``"anomaly"`` -- ``|z_score| >= z_threshold`` (the test is inclusive);
* ``"severe"`` -- ``|z_score| >= severe_threshold``, when that option is set.
  ``severe_threshold`` must not be smaller than ``z_threshold``.

:func:`trackTempoJitter` returns the :class:`TempoJitterAnomaly` records in
deterministic order: ascending ``netuid``, then ascending ``sequence`` (the
position of the interval in the subnet's timeline), then ascending ``block``.
With ``anomalies_only=True`` only ``"anomaly"`` and ``"severe"`` records are
returned.  The report-level facts are echoed on every record so a record is
self-describing: ``netuid``, ``block``, ``previous_block``, ``sequence``,
``timestamp``, ``previous_timestamp`` (both as UTC ISO-8601 strings),
``interval_s``, ``expected_interval_s``, ``jitter_s``, ``jitter_pct``
(jitter as a percentage of the expected interval), ``window_size`` (how many
intervals the baseline was actually computed from), ``baseline_mean_s``,
``baseline_std_s`` (the mean and standard deviation of the baseline window,
also filled in for robust mode), ``z_score``, ``outcome``,
``z_threshold``, ``severe_threshold``, ``absolute_deviation_s``
(``|interval - expected_interval|``) and ``expected_tempo`` (``tempo`` in
blocks when supplied, else ``None``).

Options may be given as keyword arguments, as an ``options`` mapping, or both;
a keyword argument wins over the mapping (including between aliases of the
same option, which never conflict across the two).  Accepted option aliases are
``tempo``/``epoch_tempo``, ``block_time_s``/``block_time``,
``expected_interval_s``/``expected_block_time_s``,
``window``/``window_size``/``lookback``, ``min_samples``/``min_periods``,
``z_threshold``/``threshold``, ``severe_threshold``/``severe_z_threshold``,
``epsilon``/``min_scale_s`` and ``robust``/``use_median``.  ``anomalies_only``
and ``include_normal`` are inverse flags; giving both is an error.  Unknown
options and conflicting aliases raise ``TypeError``.

Everything here is pure: no I/O, no clocks, no randomness, and equal inputs
always produce equal records.  A single outlier is part of its own baseline
window for the intervals that follow it (there is no re-weighting pass).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "DEFAULT_BLOCK_TIME_S",
    "DEFAULT_EPSILON",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_TEMPO",
    "DEFAULT_WINDOW",
    "DEFAULT_Z_THRESHOLD",
    "MAD_SCALE",
    "OUTCOME_ANOMALY",
    "OUTCOME_NORMAL",
    "OUTCOME_SEVERE",
    "OUTCOME_WARMUP",
    "OUTCOMES",
    "TempoJitterAnomaly",
    "trackTempoJitter",
    "track_tempo_jitter",
]

DEFAULT_BLOCK_TIME_S = 12.0
"""Expected seconds per block on Finney."""

DEFAULT_TEMPO = 360
"""Default subnet tempo in blocks (an epoch of 360 blocks)."""

DEFAULT_WINDOW = 30
"""Default number of preceding intervals used as the baseline."""

DEFAULT_MIN_SAMPLES = 3
"""Default minimum number of baseline intervals before a z-score is reported."""

DEFAULT_Z_THRESHOLD = 2.5
"""Default norm of the z-score at or above which an interval is an anomaly."""

DEFAULT_EPSILON = 1e-9
"""Scale substituted when the baseline dispersion is zero."""

MAD_SCALE = 1.4826
"""Scale turning a median absolute deviation into a normal-consistent sigma."""

OUTCOME_WARMUP = "warmup"
OUTCOME_NORMAL = "normal"
OUTCOME_ANOMALY = "anomaly"
OUTCOME_SEVERE = "severe"

OUTCOMES = (OUTCOME_WARMUP, OUTCOME_NORMAL, OUTCOME_ANOMALY, OUTCOME_SEVERE)
"""Outcomes in increasing order of severity."""

_MISSING = object()

_TEMPO_ALIASES = ("tempo", "epoch_tempo")
_BLOCK_TIME_ALIASES = ("block_time_s", "block_time")
_EXPECTED_INTERVAL_ALIASES = ("expected_interval_s", "expected_block_time_s")
_WINDOW_ALIASES = ("window", "window_size", "lookback")
_MIN_SAMPLES_ALIASES = ("min_samples", "min_periods")
_Z_THRESHOLD_ALIASES = ("z_threshold", "threshold")
_SEVERE_ALIASES = ("severe_threshold", "severe_z_threshold")
_EPSILON_ALIASES = ("epsilon", "min_scale_s")
_ROBUST_ALIASES = ("robust", "use_median")
_ANOMALIES_ONLY_ALIASES = ("anomalies_only",)
_INCLUDE_NORMAL_ALIASES = ("include_normal",)
_ALL_ALLOWED = frozenset(
    _TEMPO_ALIASES
    + _BLOCK_TIME_ALIASES
    + _EXPECTED_INTERVAL_ALIASES
    + _WINDOW_ALIASES
    + _MIN_SAMPLES_ALIASES
    + _Z_THRESHOLD_ALIASES
    + _SEVERE_ALIASES
    + _EPSILON_ALIASES
    + _ROBUST_ALIASES
    + _ANOMALIES_ONLY_ALIASES
    + _INCLUDE_NORMAL_ALIASES
)

_NETUID_KEYS = ("netuid", "subnet_id")
_BLOCK_KEYS = ("block", "block_number")
_TIMESTAMP_KEYS = ("timestamp", "block_time", "time")
_INTERVAL_KEYS = ("interval", "interval_s")


@dataclass(frozen=True)
class TempoJitterAnomaly:
    """One block interval of one subnet scored against its rolling baseline.

    Attributes:
        netuid: Subnet the interval belongs to.
        block: Block ending the interval (``None`` when blocks are absent).
        previous_block: Block starting the interval (``None`` without blocks).
        sequence: Zero-based position of the interval in the subnet timeline
            (``0`` for the subnet's first interval).
        timestamp: UTC ISO-8601 time of ``block``.
        previous_timestamp: UTC ISO-8601 time of the previous block.
        interval_s: Observed interval in seconds.
        expected_interval_s: Expected interval from the subnet tempo.
        jitter_s: ``interval_s - expected_interval_s``.
        jitter_pct: ``jitter_s`` as a percentage of ``expected_interval_s``.
        window_size: Number of preceding intervals used as the baseline.
        baseline_mean_s: Mean of the baseline intervals (``None`` for warmup).
        baseline_std_s: Sample standard deviation of the baseline intervals
            (``None`` for warmup).
        z_score: Rolling z-score of the interval (``None`` during warmup).
        outcome: One of :data:`OUTCOMES`.
        z_threshold: ``|z_score|`` at or above which ``outcome`` is
            ``"anomaly"``.
        severe_threshold: ``|z_score|`` at or above which ``outcome`` is
            ``"severe"``, or ``None`` when no severe tier is configured.
        absolute_deviation_s: ``|jitter_s|``.
        expected_tempo: Subnet tempo in blocks, or ``None`` when the caller
            supplied ``expected_interval_s`` directly.
    """

    netuid: int
    block: int | None
    previous_block: int | None
    sequence: int
    timestamp: str
    previous_timestamp: str
    interval_s: float
    expected_interval_s: float
    jitter_s: float
    jitter_pct: float
    window_size: int
    baseline_mean_s: float | None
    baseline_std_s: float | None
    z_score: float | None
    outcome: str
    z_threshold: float
    severe_threshold: float | None
    absolute_deviation_s: float
    expected_tempo: int | None

    @property
    def is_anomaly(self) -> bool:
        """Whether the interval is flagged (``outcome`` is anomaly or severe)."""
        return self.outcome in (OUTCOME_ANOMALY, OUTCOME_SEVERE)


@dataclass(frozen=True)
class _Options:
    """Validated tracker options."""

    tempo: int | None
    expected_interval_s: float | None
    block_time_s: float
    window: int
    min_samples: int
    z_threshold: float
    severe_threshold: float | None
    epsilon: float
    robust: bool
    anomalies_only: bool

    @property
    def expected(self) -> float:
        if self.expected_interval_s is not None:
            return self.expected_interval_s
        assert self.tempo is not None
        return self.tempo * self.block_time_s


def _clean(value: float) -> float:
    """Fold negative zero into zero for reported numbers."""
    return value + 0.0


def _number(value: Any, name: str) -> float:
    """Validate a finite int/float value (``bool`` is rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _count(value: Any, name: str, minimum: int) -> int:
    """Validate a non-negative ``int`` count (``bool`` is rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _flag(value: Any, name: str) -> bool:
    """Validate a boolean option."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _collect_options(options: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the ``options`` mapping with keyword arguments (keywords win)."""
    merged: dict[str, Any] = {}
    if options is not None:
        if not isinstance(options, Mapping):
            raise TypeError(f"options must be a mapping, got {type(options).__name__}")
        for key, value in options.items():
            if not isinstance(key, str):
                raise TypeError(f"option names must be strings, got {type(key).__name__}")
            merged[key] = value
    for key, value in kwargs.items():
        merged[key] = value
    return merged


def _pick(options: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    """Return the single supplied value among ``aliases`` (or ``_MISSING``)."""
    found = [(name, options[name]) for name in aliases if name in options]
    if len(found) > 1:
        names = ", ".join(name for name, _ in found)
        raise TypeError(f"trackTempoJitter() got conflicting arguments: {names}")
    return found[0][1] if found else _MISSING


def _parse_options(raw: Mapping[str, Any]) -> _Options:
    """Validate every option and resolve aliases."""
    extra = sorted(name for name in raw if name not in _ALL_ALLOWED)
    if extra:
        raise TypeError(
            f"trackTempoJitter() got unexpected keyword argument(s): {', '.join(extra)}"
        )

    tempo_raw = _pick(raw, _TEMPO_ALIASES)
    block_time_raw = _pick(raw, _BLOCK_TIME_ALIASES)
    expected_raw = _pick(raw, _EXPECTED_INTERVAL_ALIASES)
    window_raw = _pick(raw, _WINDOW_ALIASES)
    min_samples_raw = _pick(raw, _MIN_SAMPLES_ALIASES)
    z_raw = _pick(raw, _Z_THRESHOLD_ALIASES)
    severe_raw = _pick(raw, _SEVERE_ALIASES)
    epsilon_raw = _pick(raw, _EPSILON_ALIASES)
    robust_raw = _pick(raw, _ROBUST_ALIASES)
    anomalies_raw = _pick(raw, _ANOMALIES_ONLY_ALIASES)
    include_normal_raw = _pick(raw, _INCLUDE_NORMAL_ALIASES)

    if tempo_raw is not _MISSING and expected_raw is not _MISSING:
        raise TypeError("trackTempoJitter() got conflicting arguments: tempo, expected_interval_s")

    tempo: int | None = None
    expected_interval: float | None = None
    if expected_raw is _MISSING:
        tempo_value = DEFAULT_TEMPO if tempo_raw is _MISSING else tempo_raw
        if isinstance(tempo_value, bool) or not isinstance(tempo_value, int):
            raise TypeError(f"tempo must be an int, got {type(tempo_value).__name__}")
        if tempo_value < 1:
            raise ValueError(f"tempo must be >= 1, got {tempo_value}")
        tempo = tempo_value
    else:
        expected_interval = _number(expected_raw, "expected_interval_s")
        if expected_interval <= 0:
            raise ValueError(
                f"expected_interval_s must be > 0, got {expected_interval!r}"
            )

    block_time = DEFAULT_BLOCK_TIME_S
    if block_time_raw is not _MISSING:
        block_time = _number(block_time_raw, "block_time_s")
        if block_time <= 0:
            raise ValueError(f"block_time_s must be > 0, got {block_time!r}")

    window = 0 if window_raw is _MISSING else _count(window_raw, "window", 0)
    if window_raw is _MISSING:
        window = DEFAULT_WINDOW

    min_samples = (
        DEFAULT_MIN_SAMPLES
        if min_samples_raw is _MISSING
        else _count(min_samples_raw, "min_samples", 1)
    )

    z_threshold = (
        DEFAULT_Z_THRESHOLD if z_raw is _MISSING else _number(z_raw, "z_threshold")
    )
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be > 0, got {z_threshold!r}")

    severe_threshold: float | None = None
    if severe_raw is not _MISSING and severe_raw is not None:
        severe_threshold = _number(severe_raw, "severe_threshold")
        if severe_threshold <= 0:
            raise ValueError(f"severe_threshold must be > 0, got {severe_threshold!r}")
        if severe_threshold < z_threshold:
            raise ValueError(
                "severe_threshold must be >= z_threshold, "
                f"got {severe_threshold!r} < {z_threshold!r}"
            )

    epsilon = (
        DEFAULT_EPSILON if epsilon_raw is _MISSING else _number(epsilon_raw, "epsilon")
    )
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon!r}")

    robust = False if robust_raw is _MISSING else _flag(robust_raw, "robust")

    anomalies_only = False
    if anomalies_raw is not _MISSING:
        anomalies_only = _flag(anomalies_raw, "anomalies_only")
    if include_normal_raw is not _MISSING:
        if anomalies_raw is not _MISSING:
            raise TypeError(
                "trackTempoJitter() got conflicting arguments: anomalies_only, include_normal"
            )
        anomalies_only = not _flag(include_normal_raw, "include_normal")

    return _Options(
        tempo=tempo,
        expected_interval_s=expected_interval,
        block_time_s=block_time,
        window=window,
        min_samples=min_samples,
        z_threshold=z_threshold,
        severe_threshold=severe_threshold,
        epsilon=epsilon,
        robust=robust,
        anomalies_only=anomalies_only,
    )


def _netuid(value: Any, where: str) -> int:
    """Return ``value`` as a non-negative int netuid (plain int or digit string)."""
    if isinstance(value, bool):
        raise TypeError(f"{where}: netuid must be an int or digit string, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{where}: netuid must be >= 0, got {value}")
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit():
            return int(text)
        raise ValueError(f"{where}: netuid {value!r} is not a digit string")
    raise TypeError(f"{where}: netuid must be an int or digit string, got {type(value).__name__}")


def _epoch_seconds(value: Any, where: str) -> float:
    """Return a timestamp as finite seconds since the Unix epoch."""
    if isinstance(value, bool):
        raise TypeError(f"{where}: timestamp must be a number or ISO-8601 string, got bool")
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds):
            raise ValueError(f"{where}: timestamp must be finite, got {value!r}")
        return seconds
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{where}: timestamp must not be empty")
        if text[-1] in "Zz":
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"{where}: timestamp {value!r} is not ISO-8601") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        try:
            return moment.timestamp()
        except (OverflowError, OSError, ValueError):
            raise ValueError(f"{where}: timestamp {value!r} is out of range") from None
    raise TypeError(
        f"{where}: timestamp must be a number or ISO-8601 string, got {type(value).__name__}"
    )


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _iso(epoch_seconds: float) -> str:
    """Format epoch seconds as UTC ISO-8601 with a ``Z`` suffix.

    The microsecond is rounded half-to-even on the float value so the printed
    time is the nearest representable instant (``120.20000000000002`` prints
    as ``...:00.200000Z`` rather than exposing binary float noise).
    """
    micros = round(epoch_seconds * 1_000_000)
    return (_EPOCH + timedelta(microseconds=micros)).isoformat().replace("+00:00", "Z")


def _first_field(source: Any, names: tuple[str, ...]) -> tuple[str | None, Any]:
    """Return the first field of ``source`` found among ``names`` as ``(name, value)``.

    ``source`` is a mapping (looked up by key) or an object (looked up by
    attribute); a name that is present with value ``None`` still counts as
    present.
    """
    for name in names:
        if isinstance(source, Mapping):
            if name in source:
                return name, source[name]
        elif hasattr(source, name):
            return name, getattr(source, name)
    return None, None


@dataclass(frozen=True)
class _Observation:
    """Validated block observation before it is placed in a subnet timeline."""

    netuid: int
    block: int | None
    seconds: float
    interval: float | None


def _normalize_observation(observation: Any, index: int) -> _Observation:
    """Validate one raw observation and return its normalized form."""
    where = f"observation {index}"
    if isinstance(observation, tuple) and not isinstance(observation, Mapping):
        if len(observation) != 2:
            raise TypeError(
                f"{where}: a tuple observation must be a (timestamp, netuid) pair, "
                f"got length {len(observation)}"
            )
        seconds_raw, netuid_raw = observation
        netuid = _netuid(netuid_raw, where)
        return _Observation(
            netuid=netuid,
            block=None,
            seconds=_epoch_seconds(seconds_raw, f"{where} subnet {netuid}"),
            interval=None,
        )

    if not isinstance(observation, Mapping) and not any(
        hasattr(observation, name) for name in _NETUID_KEYS + _TIMESTAMP_KEYS
    ):
        raise TypeError(
            f"{where}: must be a mapping or an object with netuid/timestamp attributes, "
            f"got {type(observation).__name__}"
        )

    netuid_name, netuid_raw = _first_field(observation, _NETUID_KEYS)
    if netuid_name is None:
        raise ValueError(f"{where}: missing required field 'netuid'")
    netuid = _netuid(netuid_raw, where)

    block_name, block_raw = _first_field(observation, _BLOCK_KEYS)
    block: int | None = None
    if block_name is not None and block_raw is not None:
        if isinstance(block_raw, bool) or not isinstance(block_raw, int):
            raise TypeError(
                f"{where} subnet {netuid}: block must be an int, got {type(block_raw).__name__}"
            )
        if block_raw < 0:
            raise ValueError(f"{where} subnet {netuid}: block must be >= 0, got {block_raw}")
        block = block_raw

    timestamp_name, timestamp_raw = _first_field(observation, _TIMESTAMP_KEYS)
    if timestamp_name is None or timestamp_raw is None:
        raise ValueError(f"{where} subnet {netuid}: missing required field 'timestamp'")
    seconds = _epoch_seconds(timestamp_raw, f"{where} subnet {netuid}")

    interval_name, interval_raw = _first_field(observation, _INTERVAL_KEYS)
    interval: float | None = None
    if interval_name is not None and interval_raw is not None:
        interval = _number(interval_raw, f"{where} subnet {netuid} interval")
        if interval <= 0:
            raise ValueError(f"{where} subnet {netuid}: interval must be > 0, got {interval!r}")
        if block is None:
            raise ValueError(
                f"{where} subnet {netuid}: an explicit interval requires a 'block' number"
            )

    return _Observation(netuid=netuid, block=block, seconds=seconds, interval=interval)


@dataclass(frozen=True)
class _Interval:
    """One elapsed interval between two consecutive blocks of a subnet."""

    sequence: int
    previous_block: int | None
    block: int | None
    previous_seconds: float
    seconds: float
    duration: float


def _intervals_for(observations: list[_Observation], netuid: int) -> list[_Interval]:
    """Order one subnet's observations and derive its intervals in seconds."""
    with_block = [item for item in observations if item.block is not None]
    if 0 < len(with_block) < len(observations):
        raise ValueError(
            f"subnet {netuid}: block must be given for every observation or for none"
        )
    use_block = bool(with_block)
    if use_block:
        keyed = sorted(
            enumerate(observations), key=lambda pair: (pair[1].block, pair[1].seconds, pair[0])
        )
    else:
        keyed = sorted(enumerate(observations), key=lambda pair: (pair[1].seconds, pair[0]))
    ordered = [item for _, item in keyed]

    if use_block:
        blocks = [item.block for item in ordered]
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"subnet {netuid}: duplicate block numbers")
        for previous, current in zip(ordered, ordered[1:]):
            if current.seconds < previous.seconds:
                raise ValueError(
                    f"subnet {netuid}: block {current.block} is timestamped before "
                    f"block {previous.block}"
                )

    intervals: list[_Interval] = []
    for position, (previous, current) in enumerate(zip(ordered, ordered[1:])):
        if current.interval is not None:
            duration = current.interval
        else:
            duration = current.seconds - previous.seconds
            if duration <= 0:
                raise ValueError(
                    f"subnet {netuid}: interval ending at block {current.block!r} "
                    f"must be > 0, got {duration!r}"
                )
        intervals.append(
            _Interval(
                sequence=position,
                previous_block=previous.block,
                block=current.block,
                previous_seconds=previous.seconds,
                seconds=current.seconds,
                duration=duration,
            )
        )
    return intervals


def _baseline(window_values: list[float], robust: bool) -> tuple[float, float, float, float]:
    """Return ``(mean, stdev, center, scale)`` for one baseline window.

    ``center`` and ``scale`` are what the z-score is computed from: the mean
    and sample standard deviation, or -- in robust mode -- the median and the
    scaled median absolute deviation.
    """
    mean = statistics.fmean(window_values)
    # A one-interval baseline has no sample spread; any dispersion-using
    # statistic then falls back to ``epsilon``.
    stdev = statistics.stdev(window_values) if len(window_values) > 1 else 0.0
    if not robust:
        return mean, stdev, mean, stdev
    ordered = sorted(window_values)
    center = statistics.median(ordered)
    mad = statistics.median([abs(value - center) for value in ordered])
    return mean, stdev, center, MAD_SCALE * mad


def _score_interval(
    netuid: int,
    interval: _Interval,
    history: list[float],
    options: _Options,
) -> TempoJitterAnomaly:
    """Score one interval against the ``history`` of the same subnet."""
    expected = options.expected
    jitter = interval.duration - expected
    baseline = history[-options.window :] if options.window > 0 else history
    window_size = len(baseline)

    baseline_mean: float | None = None
    baseline_std: float | None = None
    z_score: float | None = None
    outcome = OUTCOME_WARMUP

    if window_size >= options.min_samples:
        mean, stdev, center, scale = _baseline(baseline, options.robust)
        baseline_mean = mean
        baseline_std = stdev
        z_score = (interval.duration - center) / (scale if scale > 0 else options.epsilon)
        if not math.isfinite(z_score):
            # Only reachable when both the dispersion and epsilon underflow
            # (extreme inputs); report no score rather than an infinity.
            z_score = None
        elif abs(z_score) >= options.z_threshold:
            outcome = OUTCOME_ANOMALY
            if options.severe_threshold is not None and abs(z_score) >= options.severe_threshold:
                outcome = OUTCOME_SEVERE
        else:
            outcome = OUTCOME_NORMAL

    jitter_pct = 100.0 * jitter / expected
    return TempoJitterAnomaly(
        netuid=netuid,
        block=interval.block,
        previous_block=interval.previous_block,
        sequence=interval.sequence,
        timestamp=_iso(interval.seconds),
        previous_timestamp=_iso(interval.previous_seconds),
        interval_s=_clean(interval.duration),
        expected_interval_s=_clean(expected),
        jitter_s=_clean(jitter),
        jitter_pct=_clean(jitter_pct),
        window_size=window_size,
        baseline_mean_s=None if baseline_mean is None else _clean(baseline_mean),
        baseline_std_s=None if baseline_std is None else _clean(baseline_std),
        z_score=None if z_score is None else _clean(z_score),
        outcome=outcome,
        z_threshold=_clean(options.z_threshold),
        severe_threshold=(
            None if options.severe_threshold is None else _clean(options.severe_threshold)
        ),
        absolute_deviation_s=_clean(abs(jitter)),
        expected_tempo=options.tempo,
    )


def trackTempoJitter(
    block_times: Iterable[Any],
    options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> list[TempoJitterAnomaly]:
    """Flag anomalous block intervals per subnet with rolling z-scores.

    ``block_times`` is an iterable of block observations (see the module
    docstring for the accepted shapes; a two-item ``(timestamp, netuid)``
    pair is accepted when no block numbers are needed).  Each subnet is
    tracked independently: observations are grouped by ``netuid`` and ordered
    by ``block`` (or by timestamp when blocks are absent), and every interval
    after the subnet's first block is scored against the preceding intervals
    of the same subnet.

    Options are read from the ``options`` mapping and the keyword arguments
    (a keyword wins over the mapping):

    * ``tempo`` (alias ``epoch_tempo``) -- subnet tempo in blocks, default
      :data:`DEFAULT_TEMPO`; the expected interval is
      ``tempo * block_time_s`` seconds.
    * ``block_time_s`` (alias ``block_time``) -- expected seconds per block,
      default :data:`DEFAULT_BLOCK_TIME_S`.
    * ``expected_interval_s`` (alias ``expected_block_time_s``) -- expected
      seconds per block directly; mutually exclusive with ``tempo``.
    * ``window`` (aliases ``window_size``, ``lookback``) -- number of
      preceding intervals forming the baseline, ``0`` for all of them;
      default :data:`DEFAULT_WINDOW`.
    * ``min_samples`` (alias ``min_periods``) -- minimum baseline size before
      a z-score is reported; default :data:`DEFAULT_MIN_SAMPLES`.
    * ``z_threshold`` (alias ``threshold``) -- inclusive ``|z|`` anomaly
      threshold; default :data:`DEFAULT_Z_THRESHOLD`.
    * ``severe_threshold`` (alias ``severe_z_threshold``) -- optional inclusive
      ``|z|`` severe threshold, not below ``z_threshold``.
    * ``epsilon`` (alias ``min_scale_s``) -- dispersion substituted when the
      baseline has none; default :data:`DEFAULT_EPSILON`.
    * ``robust`` (alias ``use_median``) -- use median / MAD instead of mean /
      sample standard deviation; default ``False``.
    * ``anomalies_only`` / ``include_normal`` -- return only flagged records
      when ``anomalies_only=True`` (equivalently ``include_normal=False``);
      default returns every interval.  Giving both flags is an error.

    Returns :class:`TempoJitterAnomaly` records ordered by ascending
    ``netuid``, then ``sequence``, then ``block``.  The inputs are never
    mutated.

    Raises:
        TypeError: for a non-iterable ``block_times`` (or a string), a
            malformed observation, a non-mapping ``options``, badly typed
            option values, or unknown or conflicting options or aliases.
        ValueError: for missing fields, negative netuids or blocks, invalid
            timestamps or intervals, duplicate block numbers, blocks that go
            backwards in time, partially missing blocks within a subnet, or
            out-of-range option values.
    """
    parsed = _parse_options(_collect_options(options, kwargs))

    if isinstance(block_times, (str, bytes, bytearray, Mapping)):
        raise TypeError("block_times must be an iterable of block observations")
    try:
        raw_items = list(block_times)
    except TypeError:
        raise TypeError(
            "block_times must be an iterable of block observations, "
            f"got {type(block_times).__name__}"
        ) from None

    by_netuid: dict[int, list[_Observation]] = {}
    for index, raw in enumerate(raw_items):
        observation = _normalize_observation(raw, index)
        by_netuid.setdefault(observation.netuid, []).append(observation)

    records: list[TempoJitterAnomaly] = []
    for netuid in sorted(by_netuid):
        history: list[float] = []
        for interval in _intervals_for(by_netuid[netuid], netuid):
            record = _score_interval(netuid, interval, history, parsed)
            history.append(interval.duration)
            if parsed.anomalies_only and not record.is_anomaly:
                continue
            records.append(record)
    return records


#: Snake-case alias for :func:`trackTempoJitter`.
track_tempo_jitter = trackTempoJitter
