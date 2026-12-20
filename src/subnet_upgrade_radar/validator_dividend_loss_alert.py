"""Validator dividend-loss alerts across subnets (stdlib only, read-only).

A :class:`LossAlert` pairs the dividends a validator was expected to earn on a
subnet with the dividends it actually observed.  :func:`loss_pct` reports the
shortfall as a percentage of the expected amount, :func:`classify` maps that
percentage to a severity, and :func:`render_alerts` formats a batch of alerts
as a deterministic Markdown table.

Severity tiers (on the rounded loss percentage):

* ``"info"`` -- below 5%.
* ``"warn"`` -- 5% up to, but not including, 20%.
* ``"critical"`` -- 20% or more.

Everything here is pure: no I/O, no clocks and no randomness.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CRITICAL_THRESHOLD_PCT",
    "SEVERITY_CRITICAL",
    "SEVERITY_INFO",
    "SEVERITY_WARN",
    "WARN_THRESHOLD_PCT",
    "LossAlert",
    "classify",
    "loss_pct",
    "render_alerts",
]

SEVERITY_INFO = "info"
SEVERITY_WARN = "warn"
SEVERITY_CRITICAL = "critical"

WARN_THRESHOLD_PCT = 5.0
"""Smallest loss percentage classified as ``warn``."""

CRITICAL_THRESHOLD_PCT = 20.0
"""Smallest loss percentage classified as ``critical``."""

_TITLE = "# Validator dividend loss alerts"
_HEADER = "| Validator | Subnet | Expected | Observed | Loss % | Severity |"
_DIVIDER = "| --- | ---: | ---: | ---: | ---: | --- |"
_EMPTY = "_No dividend loss alerts._"


def _dividend(value: object, field: str) -> float:
    """Return ``value`` as a finite non-negative float, rejecting bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be an int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class LossAlert:
    """Expected versus observed dividends for one validator on one subnet.

    ``validator_id`` is a non-empty string (for example a hotkey),
    ``subnet_id`` a non-negative netuid and both dividend amounts are finite
    non-negative numbers.  Invalid fields raise ``TypeError`` or ``ValueError``.
    """

    validator_id: str
    subnet_id: int
    expected_dividends: float
    observed_dividends: float

    def __post_init__(self) -> None:
        if not isinstance(self.validator_id, str):
            raise TypeError(
                f"validator_id must be a str, got {type(self.validator_id).__name__}"
            )
        if not self.validator_id.strip():
            raise ValueError("validator_id must not be empty")
        if isinstance(self.subnet_id, bool) or not isinstance(self.subnet_id, int):
            raise TypeError(f"subnet_id must be an int, got {type(self.subnet_id).__name__}")
        if self.subnet_id < 0:
            raise ValueError(f"subnet_id must be non-negative, got {self.subnet_id}")
        _dividend(self.expected_dividends, "expected_dividends")
        _dividend(self.observed_dividends, "observed_dividends")


def loss_pct(alert: LossAlert) -> float:
    """Return the dividend shortfall as a percentage of expected, to 2 decimals.

    The result is ``(expected - observed) / expected * 100`` when expected is
    positive and ``0.0`` otherwise.  Observing more than expected yields a
    negative percentage.
    """
    expected = float(alert.expected_dividends)
    if expected <= 0:
        return 0.0
    observed = float(alert.observed_dividends)
    # Adding 0.0 turns a rounded -0.0 into 0.0 so it never renders as "-0.00".
    return round((expected - observed) / expected * 100, 2) + 0.0


def classify(alert: LossAlert) -> str:
    """Return ``info``, ``warn`` or ``critical`` for the alert's loss percentage."""
    pct = loss_pct(alert)
    if pct >= CRITICAL_THRESHOLD_PCT:
        return SEVERITY_CRITICAL
    if pct >= WARN_THRESHOLD_PCT:
        return SEVERITY_WARN
    return SEVERITY_INFO


def _cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_alerts(alerts: Iterable[LossAlert]) -> str:
    """Render alerts as a Markdown table, largest loss first.

    Rows are sorted by descending :func:`loss_pct`, then ascending
    ``validator_id`` and ``subnet_id``.  An empty batch renders a short
    placeholder line instead of a table.  The output ends with a newline.

    Raises:
        TypeError: if any item is not a :class:`LossAlert`.
    """
    items = list(alerts)
    for item in items:
        if not isinstance(item, LossAlert):
            raise TypeError(f"alerts must contain LossAlert items, got {type(item).__name__}")
    if not items:
        return f"{_TITLE}\n\n{_EMPTY}\n"
    ordered = sorted(items, key=lambda a: (-loss_pct(a), a.validator_id, a.subnet_id))
    lines = [_TITLE, "", _HEADER, _DIVIDER]
    for alert in ordered:
        lines.append(
            f"| {_cell(alert.validator_id)} | {alert.subnet_id} "
            f"| {float(alert.expected_dividends):.4f} | {float(alert.observed_dividends):.4f} "
            f"| {loss_pct(alert):.2f} | {classify(alert)} |"
        )
    return "\n".join(lines) + "\n"
