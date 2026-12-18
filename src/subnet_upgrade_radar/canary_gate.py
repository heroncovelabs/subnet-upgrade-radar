"""Canary gate: compare canary node metrics against baseline nodes.

Pure stdlib. Produces a deterministic decision of ``proceed``, ``hold`` or
``rollback`` from four metrics: error_rate, p95_latency_ms, missed_blocks and
peer_count.

Decision precedence: rollback > hold > proceed.

* rollback: error_rate increased by more than ``max_error_delta``.
* hold: p95 latency ratio (canary / baseline) above ``max_latency_ratio``,
  canary missed more blocks than baseline, or canary has fewer peers than
  baseline.
* proceed: none of the above.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

__all__ = ["evaluate_canary_upgrade"]

REQUIRED_METRICS = ("error_rate", "p95_latency_ms", "missed_blocks", "peer_count")


def _validate(name: str, metrics: Any) -> dict[str, float]:
    if not isinstance(metrics, Mapping):
        raise TypeError(f"{name} metrics must be a mapping")
    out: dict[str, float] = {}
    for key in REQUIRED_METRICS:
        if key not in metrics:
            raise ValueError(f"{name} metrics missing required key: {key}")
        value = metrics[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}.{key} must be a number")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name}.{key} must be finite")
        if value < 0:
            raise ValueError(f"{name}.{key} must be non-negative")
        out[key] = value
    if out["error_rate"] > 1.0:
        raise ValueError(f"{name}.error_rate must be within [0, 1]")
    return out


def _latency_ratio(baseline: float, canary: float) -> float | None:
    """Return canary/baseline ratio; None when baseline is zero and canary is not."""
    if baseline == 0.0:
        return 1.0 if canary == 0.0 else None
    return canary / baseline


def evaluate_canary_upgrade(
    baseline_metrics: Mapping[str, Any],
    canary_metrics: Mapping[str, Any],
    *,
    max_error_delta: float = 0.01,
    max_latency_ratio: float = 1.25,
) -> dict:
    """Evaluate a canary upgrade against baseline metrics.

    Returns a dict with keys ``decision`` ("proceed" | "hold" | "rollback"),
    ``reasons`` (sorted list of strings describing triggered checks) and
    ``checks`` (per-metric comparison details).
    """
    if max_error_delta < 0:
        raise ValueError("max_error_delta must be non-negative")
    if max_latency_ratio <= 0:
        raise ValueError("max_latency_ratio must be positive")

    base = _validate("baseline", baseline_metrics)
    canary = _validate("canary", canary_metrics)

    rollback_reasons: list[str] = []
    hold_reasons: list[str] = []

    error_delta = canary["error_rate"] - base["error_rate"]
    error_check = {
        "baseline": base["error_rate"],
        "canary": canary["error_rate"],
        "delta": error_delta,
        "limit": max_error_delta,
        "breached": error_delta > max_error_delta,
    }
    if error_check["breached"]:
        rollback_reasons.append(
            f"error_rate increased by {error_delta:.6f} (limit {max_error_delta:.6f})"
        )

    ratio = _latency_ratio(base["p95_latency_ms"], canary["p95_latency_ms"])
    latency_breached = ratio is None or ratio > max_latency_ratio
    latency_check = {
        "baseline": base["p95_latency_ms"],
        "canary": canary["p95_latency_ms"],
        "ratio": ratio,
        "limit": max_latency_ratio,
        "breached": latency_breached,
    }
    if latency_breached:
        shown = "infinite" if ratio is None else f"{ratio:.4f}"
        hold_reasons.append(
            f"p95_latency_ms ratio {shown} exceeds limit {max_latency_ratio:.4f}"
        )

    missed_delta = canary["missed_blocks"] - base["missed_blocks"]
    missed_check = {
        "baseline": base["missed_blocks"],
        "canary": canary["missed_blocks"],
        "delta": missed_delta,
        "breached": missed_delta > 0,
    }
    if missed_delta > 0:
        hold_reasons.append(f"missed_blocks increased by {missed_delta:g}")

    peer_delta = canary["peer_count"] - base["peer_count"]
    peer_check = {
        "baseline": base["peer_count"],
        "canary": canary["peer_count"],
        "delta": peer_delta,
        "breached": peer_delta < 0,
    }
    if peer_delta < 0:
        hold_reasons.append(f"peer_count decreased by {-peer_delta:g}")

    if rollback_reasons:
        decision = "rollback"
        reasons = rollback_reasons + hold_reasons
    elif hold_reasons:
        decision = "hold"
        reasons = hold_reasons
    else:
        decision = "proceed"
        reasons = []

    return {
        "decision": decision,
        "reasons": sorted(reasons),
        "checks": {
            "error_rate": error_check,
            "p95_latency_ms": latency_check,
            "missed_blocks": missed_check,
            "peer_count": peer_check,
        },
    }
