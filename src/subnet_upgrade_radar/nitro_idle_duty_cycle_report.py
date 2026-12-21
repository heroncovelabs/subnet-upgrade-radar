"""Autoscaler duty-cycle analysis for Nitro host pools (stdlib only).

An *autoscaler log* is a sequence of samples.  Each sample is a
:class:`AutoscalerSample` (or an equivalent mapping with the keys
``"timestamp_s"``, ``"running_hosts"`` and ``"busy_hosts"``) recording how
many hosts the autoscaler kept running at ``timestamp_s`` and how many of
them were busy serving work.  A sample holds until the next sample, so the
log describes a step function over time.  The window ends at ``end_s`` when
given; otherwise the last sample only marks the end of the window and its
host counts cover no time.

From the log :func:`analyze_duty_cycle` computes:

* ``busy_host_hours`` -- host-hours spent serving work;
* ``running_host_hours`` -- host-hours the autoscaler actually kept running;
* ``idle_host_hours`` -- running minus busy host-hours (the idle waste);
* ``duty_cycle_pct`` -- ``100 * busy / running`` (``None`` when nothing ran);
* ``idle_waste_cost`` -- idle host-hours priced at ``hourly_rate``;
* the host-hours and cost of two counterfactual strategies serving the same
  busy load:

  - ``min_hot=1`` -- scale to the busy count but never below one hot host,
    i.e. ``max(busy, 1)`` hosts per step;
  - a *static warm pool* of ``static_pool_size`` hosts that never shrinks,
    i.e. ``max(busy, static_pool_size)`` hosts per step.  The pool size
    defaults to the peak busy count (classic provision-for-peak sizing);

* ``savings`` -- static warm pool cost minus ``min_hot=1`` cost, and
  ``savings_pct`` relative to the static cost (``None`` when it is zero).

Timestamps and host counts are non-negative ``int`` values; ``bool`` is never
accepted as a number.  ``hourly_rate`` is a finite non-negative ``int``,
``Decimal`` or decimal ``str`` (``float`` is rejected because its binary
representation is not exact).  All arithmetic is exact
:class:`~fractions.Fraction` math, and reported numbers are rounded
half-to-even: hours to :data:`HOURS_DECIMALS`, costs to
:data:`COST_DECIMALS` and percentages to :data:`PERCENT_DECIMALS` places.
No clock, randomness or Decimal context influences a result.

:func:`render_duty_cycle_markdown` renders a Graded report suitable for a
public repo or private repo issue, signed by "The Ormas team".
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "COST_DECIMALS",
    "HOURS_DECIMALS",
    "PERCENT_DECIMALS",
    "SECONDS_PER_HOUR",
    "SIGNATURE",
    "AutoscalerSample",
    "DutyCycleReport",
    "analyze_duty_cycle",
    "render_duty_cycle_markdown",
]

SECONDS_PER_HOUR = 3600

HOURS_DECIMALS = 4
"""Decimal places kept on reported host-hours."""

COST_DECIMALS = 2
"""Decimal places kept on reported costs."""

PERCENT_DECIMALS = 2
"""Decimal places kept on reported percentages."""

SIGNATURE = "The Ormas team"
"""Signature appended to rendered reports."""

_SAMPLE_KEYS = ("timestamp_s", "running_hosts", "busy_hosts")


def _require_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _parse_rate(value: Any) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal, str)):
        raise TypeError(
            f"hourly_rate must be an int, Decimal or decimal str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"hourly_rate is not a decimal number: {value!r}") from None
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"hourly_rate must be finite, got {value}")
    if value < 0:
        raise ValueError(f"hourly_rate must be non-negative, got {value}")
    return Fraction(value)


def _quantize(value: Fraction, decimals: int) -> Decimal:
    scaled = round(value * 10**decimals)  # Fraction rounding is half-to-even.
    return Decimal(f"{scaled}e-{decimals}").quantize(Decimal(f"1e-{decimals}"))


def _percent(part: Fraction, whole: Fraction) -> Decimal | None:
    if whole == 0:
        return None
    return _quantize(100 * part / whole, PERCENT_DECIMALS)


@dataclass(frozen=True)
class AutoscalerSample:
    """Host counts observed by the autoscaler at one point in time."""

    timestamp_s: int
    running_hosts: int
    busy_hosts: int

    def __post_init__(self) -> None:
        for key in _SAMPLE_KEYS:
            _require_count(key, getattr(self, key))
        if self.busy_hosts > self.running_hosts:
            raise ValueError(
                f"busy_hosts ({self.busy_hosts}) exceeds running_hosts "
                f"({self.running_hosts}) at timestamp_s={self.timestamp_s}"
            )


@dataclass(frozen=True)
class DutyCycleReport:
    """Duty-cycle totals and strategy cost comparison for one window."""

    window_hours: Decimal
    peak_busy_hosts: int
    busy_host_hours: Decimal
    running_host_hours: Decimal
    idle_host_hours: Decimal
    duty_cycle_pct: Decimal | None
    idle_waste_cost: Decimal
    min_hot_host_hours: Decimal
    min_hot_cost: Decimal
    static_pool_size: int
    static_pool_host_hours: Decimal
    static_pool_cost: Decimal
    savings: Decimal
    savings_pct: Decimal | None


def _coerce_sample(raw: Any, index: int) -> AutoscalerSample:
    if isinstance(raw, AutoscalerSample):
        return raw
    if isinstance(raw, Mapping):
        missing = [key for key in _SAMPLE_KEYS if key not in raw]
        if missing:
            raise ValueError(f"sample {index} is missing keys: {', '.join(missing)}")
        return AutoscalerSample(**{key: raw[key] for key in _SAMPLE_KEYS})
    raise TypeError(
        f"sample {index} must be an AutoscalerSample or mapping, got {type(raw).__name__}"
    )


def analyze_duty_cycle(
    samples: Iterable[AutoscalerSample | Mapping[str, Any]],
    hourly_rate: int | Decimal | str,
    *,
    end_s: int | None = None,
    static_pool_size: int | None = None,
) -> DutyCycleReport:
    """Analyze an autoscaler log and compare ``min_hot=1`` to a static warm pool.

    Samples may arrive in any order but timestamps must be distinct.  Raises
    :class:`TypeError` for wrongly typed input and :class:`ValueError` for an
    empty or zero-length window, duplicate timestamps, ``busy_hosts`` above
    ``running_hosts``, an ``end_s`` that does not follow the last sample, or a
    negative rate or pool size.
    """
    if isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of samples")
    rate = _parse_rate(hourly_rate)
    log = sorted(
        (_coerce_sample(raw, index) for index, raw in enumerate(samples)),
        key=lambda sample: sample.timestamp_s,
    )
    if not log:
        raise ValueError("autoscaler log is empty")
    for previous, current in zip(log, log[1:]):
        if previous.timestamp_s == current.timestamp_s:
            raise ValueError(f"duplicate timestamp_s {current.timestamp_s}")

    if end_s is None:
        if len(log) < 2:
            raise ValueError("a single sample needs end_s to bound the window")
        end = log[-1].timestamp_s
        steps = log[:-1]
    else:
        end = _require_count("end_s", end_s)
        if end <= log[-1].timestamp_s:
            raise ValueError(
                f"end_s ({end}) must be after the last sample ({log[-1].timestamp_s})"
            )
        steps = log

    peak_busy = max(sample.busy_hosts for sample in steps)
    if static_pool_size is None:
        pool_size = peak_busy
    else:
        pool_size = _require_count("static_pool_size", static_pool_size)

    busy_s = running_s = min_hot_s = static_s = 0
    boundaries = [sample.timestamp_s for sample in steps[1:]] + [end]
    for sample, stop in zip(steps, boundaries):
        duration = stop - sample.timestamp_s
        busy_s += sample.busy_hosts * duration
        running_s += sample.running_hosts * duration
        min_hot_s += max(sample.busy_hosts, 1) * duration
        static_s += max(sample.busy_hosts, pool_size) * duration

    def hours(host_seconds: int) -> Fraction:
        return Fraction(host_seconds, SECONDS_PER_HOUR)

    min_hot_cost = hours(min_hot_s) * rate
    static_cost = hours(static_s) * rate
    savings = static_cost - min_hot_cost
    return DutyCycleReport(
        window_hours=_quantize(hours(end - log[0].timestamp_s), HOURS_DECIMALS),
        peak_busy_hosts=peak_busy,
        busy_host_hours=_quantize(hours(busy_s), HOURS_DECIMALS),
        running_host_hours=_quantize(hours(running_s), HOURS_DECIMALS),
        idle_host_hours=_quantize(hours(running_s - busy_s), HOURS_DECIMALS),
        duty_cycle_pct=_percent(Fraction(busy_s), Fraction(running_s)),
        idle_waste_cost=_quantize(hours(running_s - busy_s) * rate, COST_DECIMALS),
        min_hot_host_hours=_quantize(hours(min_hot_s), HOURS_DECIMALS),
        min_hot_cost=_quantize(min_hot_cost, COST_DECIMALS),
        static_pool_size=pool_size,
        static_pool_host_hours=_quantize(hours(static_s), HOURS_DECIMALS),
        static_pool_cost=_quantize(static_cost, COST_DECIMALS),
        savings=_quantize(savings, COST_DECIMALS),
        savings_pct=_percent(savings, static_cost),
    )


def _format_pct(value: Decimal | None) -> str:
    return "n/a" if value is None else f"{value}%"


def render_duty_cycle_markdown(report: DutyCycleReport, *, title: str = "Nitro idle duty cycle") -> str:
    """Render ``report`` as a Graded Markdown summary signed by the Ormas team."""
    if not isinstance(report, DutyCycleReport):
        raise TypeError(f"report must be a DutyCycleReport, got {type(report).__name__}")
    rows = [
        ("Window hours", str(report.window_hours)),
        ("Peak busy hosts", str(report.peak_busy_hosts)),
        ("Busy host-hours", str(report.busy_host_hours)),
        ("Running host-hours", str(report.running_host_hours)),
        ("Idle host-hours", str(report.idle_host_hours)),
        ("Duty cycle", _format_pct(report.duty_cycle_pct)),
        ("Idle waste cost", str(report.idle_waste_cost)),
        ("min_hot=1 host-hours", str(report.min_hot_host_hours)),
        ("min_hot=1 cost", str(report.min_hot_cost)),
        (f"Static warm pool ({report.static_pool_size}) host-hours", str(report.static_pool_host_hours)),
        (f"Static warm pool ({report.static_pool_size}) cost", str(report.static_pool_cost)),
        ("Savings of min_hot=1", f"{report.savings} ({_format_pct(report.savings_pct)})"),
    ]
    lines = [f"## Graded report: {title}", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
