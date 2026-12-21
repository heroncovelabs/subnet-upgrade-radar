"""Gateway release canary gate evaluator (Graded, public repo tooling).

Pure stdlib and deterministic. Compares baseline vs candidate samples for
health latency, store write latency and 5xx counters, and returns a verdict of
``promote`` or ``rollback``.

Fail-closed: missing, malformed, non-finite, negative or boolean values, bad
thresholds, or any exceeded limit all yield ``rollback``. Only a fully valid
comparison inside every limit yields ``promote``.

Signed: The Ormas team.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["CanaryThresholds", "CanaryVerdict", "evaluate_release_canary"]

METRICS = ("health_latency_ms", "store_write_latency_ms", "http_5xx_count")


@dataclass(frozen=True)
class CanaryThresholds:
    """Limits for the candidate relative to baseline."""

    max_health_latency_ratio: float = 1.25
    max_store_write_latency_ratio: float = 1.25
    max_5xx_increase: int = 0


@dataclass(frozen=True)
class CanaryVerdict:
    verdict: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "checks": {k: dict(v) for k, v in self.checks.items()},
        }


def _read(name: str, data: Any, errors: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(data, Mapping):
        errors.append(f"invalid_input: {name} must be a mapping")
        return out
    for key in METRICS:
        if key not in data:
            errors.append(f"invalid_input: {name}.{key} missing")
            continue
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"invalid_input: {name}.{key} must be a number")
        elif not math.isfinite(value):
            errors.append(f"invalid_input: {name}.{key} must be finite")
        elif value < 0:
            errors.append(f"invalid_input: {name}.{key} must be non-negative")
        else:
            out[key] = float(value)
    return out


def _valid_number(value: Any, positive: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    return value > 0 if positive else value >= 0


def _fail(reasons: list[str]) -> CanaryVerdict:
    return CanaryVerdict("rollback", tuple(sorted(reasons)), {})


def _latency_check(
    key: str, base: float, cand: float, limit: float, reasons: list[str]
) -> dict[str, Any]:
    if base == 0.0:
        ratio = 1.0 if cand == 0.0 else None
    else:
        ratio = cand / base
    passed = ratio is not None and ratio <= limit
    if not passed:
        shown = "unbounded" if ratio is None else f"{ratio:.4f}"
        reasons.append(f"rollback: {key} ratio {shown} exceeds limit {limit}")
    return {"baseline": base, "candidate": cand, "ratio": ratio, "limit": limit, "passed": passed}


def evaluate_release_canary(
    baseline: Any,
    candidate: Any,
    thresholds: CanaryThresholds | None = None,
) -> CanaryVerdict:
    """Compare candidate against baseline and return a fail-closed verdict."""
    th = thresholds if thresholds is not None else CanaryThresholds()
    errors: list[str] = []
    if not isinstance(th, CanaryThresholds):
        return _fail(["invalid_input: thresholds must be CanaryThresholds"])
    if not _valid_number(th.max_health_latency_ratio, True):
        errors.append("invalid_input: max_health_latency_ratio must be positive")
    if not _valid_number(th.max_store_write_latency_ratio, True):
        errors.append("invalid_input: max_store_write_latency_ratio must be positive")
    if not _valid_number(th.max_5xx_increase, False):
        errors.append("invalid_input: max_5xx_increase must be non-negative")
    base = _read("baseline", baseline, errors)
    cand = _read("candidate", candidate, errors)
    if errors:
        return _fail(errors)

    reasons: list[str] = []
    checks: dict[str, dict[str, Any]] = {
        "health_latency_ms": _latency_check(
            "health_latency_ms",
            base["health_latency_ms"],
            cand["health_latency_ms"],
            float(th.max_health_latency_ratio),
            reasons,
        ),
        "store_write_latency_ms": _latency_check(
            "store_write_latency_ms",
            base["store_write_latency_ms"],
            cand["store_write_latency_ms"],
            float(th.max_store_write_latency_ratio),
            reasons,
        ),
    }
    increase = cand["http_5xx_count"] - base["http_5xx_count"]
    ok5 = increase <= float(th.max_5xx_increase)
    if not ok5:
        reasons.append(
            f"rollback: http_5xx_count increased by {increase:g} "
            f"exceeding limit {float(th.max_5xx_increase):g}"
        )
    checks["http_5xx_count"] = {
        "baseline": base["http_5xx_count"],
        "candidate": cand["http_5xx_count"],
        "increase": increase,
        "limit": float(th.max_5xx_increase),
        "passed": ok5,
    }
    verdict = "rollback" if reasons else "promote"
    return CanaryVerdict(verdict, tuple(sorted(reasons)), checks)
