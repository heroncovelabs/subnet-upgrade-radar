"""Audit of miner payout smoothing weights over a horizon window (stdlib only).

A payout smoothing schedule is injected as an ordered sequence of windows,
oldest first.  Each window is a mapping of miner hotkey (non-empty ``str``)
to its normalized payout weight (``int`` or ``float``; ``bool`` is rejected).

:func:`audit_payout_smoothing` inspects the trailing ``horizon`` windows and
reports, per window:

* ``nan_weight`` -- a weight is NaN;
* ``infinite_weight`` -- a weight is positive or negative infinity;
* ``negative_weight`` -- a finite weight is below zero;
* ``empty_window`` -- the window holds no miners;
* ``sum_mismatch`` -- the finite weights do not sum to ``1.0`` within
  ``tolerance``.

When every audited window is clean, the smoothed weight vector (the mean of
each miner's weight across the horizon, a missing miner counting as zero) is
computed and checked against the same rules.  Sums use :func:`math.fsum` and
findings are ordered by window then miner, so equal inputs always produce
equal reports.

Structurally invalid input (wrong container or key/value types, a
non-positive horizon, a horizon longer than the schedule, a bad tolerance)
raises ``TypeError`` or ``ValueError`` instead of producing a report.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_TOLERANCE",
    "FINDING_CODES",
    "SIGNATURE",
    "SMOOTHED_WINDOW_INDEX",
    "SmoothingAuditReport",
    "WeightFinding",
    "WindowAudit",
    "audit_payout_smoothing",
    "render_audit_markdown",
]

DEFAULT_TOLERANCE = 1e-9
"""Maximum absolute deviation of a window's weight sum from ``1.0``."""

SMOOTHED_WINDOW_INDEX = -1
"""Window index used for findings on the smoothed horizon vector."""

SIGNATURE = "The Ormas team"
"""Signature appended to rendered external text."""

FINDING_CODES = (
    "nan_weight",
    "infinite_weight",
    "negative_weight",
    "empty_window",
    "sum_mismatch",
)
"""Every finding code the audit can emit."""


@dataclass(frozen=True)
class WeightFinding:
    """One normalization violation inside a window."""

    window_index: int
    miner: str
    code: str
    detail: str


@dataclass(frozen=True)
class WindowAudit:
    """Audit result for a single window (or the smoothed vector)."""

    window_index: int
    miner_count: int
    weight_sum: float | None
    findings: tuple[WeightFinding, ...]

    @property
    def passed(self) -> bool:
        return not self.findings


@dataclass(frozen=True)
class SmoothingAuditReport:
    """Deterministic payout smoothing audit over a horizon window."""

    horizon: int
    tolerance: float
    windows: tuple[WindowAudit, ...]
    smoothed: WindowAudit | None
    smoothed_weights: tuple[tuple[str, float], ...]

    @property
    def findings(self) -> tuple[WeightFinding, ...]:
        audits = self.windows + ((self.smoothed,) if self.smoothed is not None else ())
        return tuple(finding for audit in audits for finding in audit.findings)

    @property
    def passed(self) -> bool:
        return not self.findings


def _validate_window(window: Any, index: int) -> dict[str, float]:
    """Return ``window`` as a ``{miner: float}`` dict, rejecting bad types."""
    if not isinstance(window, Mapping):
        raise TypeError(f"window {index} must be a mapping, got {type(window).__name__}")
    weights: dict[str, float] = {}
    for miner, weight in window.items():
        if not isinstance(miner, str) or not miner.strip():
            raise TypeError(f"window {index} has an invalid miner key {miner!r}")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(
                f"weight for {miner!r} in window {index} must be a number, "
                f"got {type(weight).__name__}"
            )
        weights[miner] = float(weight)
    return weights


def _audit_weights(weights: Mapping[str, float], index: int, tolerance: float) -> WindowAudit:
    """Check one weight vector for NaN, infinite, negative and sum violations."""
    findings: list[WeightFinding] = []
    for miner in sorted(weights):
        weight = weights[miner]
        if math.isnan(weight):
            findings.append(WeightFinding(index, miner, "nan_weight", f"{miner} weight is NaN"))
        elif math.isinf(weight):
            findings.append(
                WeightFinding(index, miner, "infinite_weight", f"{miner} weight is {weight!r}")
            )
        elif weight < 0:
            detail = f"{miner} weight {weight!r} is negative"
            findings.append(WeightFinding(index, miner, "negative_weight", detail))

    if not weights:
        findings.append(WeightFinding(index, "", "empty_window", "window holds no miners"))
        return WindowAudit(index, 0, None, tuple(findings))

    if any(not math.isfinite(weight) for weight in weights.values()):
        return WindowAudit(index, len(weights), None, tuple(findings))

    total = math.fsum(weights.values())
    if abs(total - 1.0) > tolerance:
        findings.append(
            WeightFinding(index, "", "sum_mismatch", f"weights sum to {total!r}, expected 1.0")
        )
    return WindowAudit(index, len(weights), total, tuple(findings))


def _smooth(windows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Return each miner's mean weight across ``windows`` (missing counts as 0)."""
    miners = sorted({miner for window in windows for miner in window})
    count = len(windows)
    return {
        miner: math.fsum(window.get(miner, 0.0) for window in windows) / count
        for miner in miners
    }


def audit_payout_smoothing(
    windows: Sequence[Mapping[str, Any]],
    horizon: int,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SmoothingAuditReport:
    """Audit the trailing ``horizon`` windows of a payout smoothing schedule.

    Raises ``TypeError`` for a non-sequence schedule, a non-mapping window, a
    non-string or blank miner key, a non-numeric weight, or a non-integer
    horizon; ``ValueError`` for an empty schedule, a horizon below one or
    longer than the schedule, or a tolerance that is negative or non-finite.
    """
    if isinstance(windows, (str, bytes, Mapping)) or not isinstance(windows, Sequence):
        raise TypeError("windows must be a sequence of weight mappings")
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise TypeError(f"horizon must be an int, got {type(horizon).__name__}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError(f"tolerance must be a number, got {type(tolerance).__name__}")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance!r}")
    if not windows:
        raise ValueError("windows must not be empty")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    if horizon > len(windows):
        raise ValueError(f"horizon {horizon} exceeds the {len(windows)} available windows")

    start = len(windows) - horizon
    trailing = [_validate_window(windows[index], index) for index in range(start, len(windows))]
    audits = tuple(
        _audit_weights(weights, start + offset, float(tolerance))
        for offset, weights in enumerate(trailing)
    )

    smoothed: WindowAudit | None = None
    smoothed_weights: tuple[tuple[str, float], ...] = ()
    if all(audit.passed for audit in audits):
        mean = _smooth(trailing)
        smoothed = _audit_weights(mean, SMOOTHED_WINDOW_INDEX, float(tolerance))
        smoothed_weights = tuple(mean.items())

    return SmoothingAuditReport(
        horizon=horizon,
        tolerance=float(tolerance),
        windows=audits,
        smoothed=smoothed,
        smoothed_weights=smoothed_weights,
    )


def render_audit_markdown(report: SmoothingAuditReport) -> str:
    """Render ``report`` as a short Markdown summary for the public repo."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Payout smoothing audit: {status}",
        "",
        f"- Horizon: {report.horizon} window(s)",
        f"- Tolerance: {report.tolerance!r}",
        f"- Findings: {len(report.findings)}",
    ]
    if report.findings:
        lines += ["", "| Window | Miner | Code | Detail |", "| --- | --- | --- | --- |"]
        for finding in report.findings:
            smoothed = finding.window_index == SMOOTHED_WINDOW_INDEX
            window = "smoothed" if smoothed else str(finding.window_index)
            miner = finding.miner or "-"
            lines.append(f"| {window} | {miner} | {finding.code} | {finding.detail} |")
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"
