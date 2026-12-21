"""Epoch weight-vector history analyzer for SN76 (stdlib only).

Takes an injected, in-memory list of epoch snapshots and reports:

* per-UID weight drift between consecutive epochs (on normalized weights);
* sudden zero-drops (a UID with positive weight that falls to exactly zero);
* the holdout stake percentage of each epoch: the share of total stake held
  by UIDs that receive zero weight in that epoch.

A snapshot is a mapping ``{"epoch": int, "weights": {uid: weight},
"stakes": {uid: stake}}``; ``stakes`` is optional (holdout is then ``0.0``).
Weights and stakes must be finite and non-negative. Weights are normalized to
sum to one per epoch; a UID missing from an epoch counts as weight ``0``.
Snapshots are processed in ascending epoch order; duplicate epochs are rejected.

Malformed input raises ``TypeError`` or ``ValueError``. Output is
deterministic: UIDs ascending, rounded to :data:`DECIMALS` places.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DECIMALS",
    "DEFAULT_DROP_MIN_WEIGHT",
    "UidDrift",
    "ZeroDrop",
    "EpochHoldout",
    "HistoryReport",
    "analyze_epoch_weight_history",
]

DECIMALS = 6
DEFAULT_DROP_MIN_WEIGHT = 0.0


@dataclass(frozen=True)
class UidDrift:
    uid: int
    epoch: int
    previous_weight: float
    weight: float
    drift: float  # signed change in normalized weight


@dataclass(frozen=True)
class ZeroDrop:
    uid: int
    epoch: int
    previous_weight: float


@dataclass(frozen=True)
class EpochHoldout:
    epoch: int
    holdout_uids: tuple
    holdout_stake_pct: float


@dataclass(frozen=True)
class HistoryReport:
    drifts: tuple
    zero_drops: tuple
    holdouts: tuple
    total_drift: dict  # uid -> sum of absolute drift


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} must be finite and non-negative")
    return value


def _uid(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("uid must be an int")
    if value < 0:
        raise ValueError("uid must be non-negative")
    return value


def _vector(raw: Any, what: str) -> dict:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{what} must be a mapping")
    return {_uid(k): _number(v, f"{what}[{k!r}]") for k, v in raw.items()}


def _normalize(weights: dict) -> dict:
    total = sum(weights.values())
    if total <= 0:
        return {uid: 0.0 for uid in weights}
    return {uid: w / total for uid, w in weights.items()}


def analyze_epoch_weight_history(
    snapshots: Sequence, min_drop_weight: float = DEFAULT_DROP_MIN_WEIGHT
) -> HistoryReport:
    """Analyze a sequence of epoch snapshots (see module docstring).

    ``min_drop_weight``: a zero-drop is only reported when the previous
    normalized weight is strictly greater than this value (default ``0``).
    """
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Sequence):
        raise TypeError("snapshots must be a sequence")
    min_drop = _number(min_drop_weight, "min_drop_weight")

    parsed = []
    seen = set()
    for snap in snapshots:
        if not isinstance(snap, Mapping):
            raise TypeError("each snapshot must be a mapping")
        if "epoch" not in snap or "weights" not in snap:
            raise ValueError("snapshot requires 'epoch' and 'weights'")
        epoch = snap["epoch"]
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an int")
        if epoch in seen:
            raise ValueError(f"duplicate epoch {epoch}")
        seen.add(epoch)
        weights = _vector(snap["weights"], "weights")
        stakes = _vector(snap.get("stakes", {}), "stakes")
        parsed.append((epoch, _normalize(weights), stakes))
    parsed.sort(key=lambda item: item[0])

    drifts, drops, holdouts = [], [], []
    total_drift: dict = {}

    for epoch, weights, stakes in parsed:
        total_stake = sum(stakes.values())
        held = sorted(uid for uid in stakes if weights.get(uid, 0.0) == 0.0)
        pct = 0.0
        if total_stake > 0:
            pct = 100.0 * sum(stakes[u] for u in held) / total_stake
        holdouts.append(EpochHoldout(epoch, tuple(held), round(pct, DECIMALS)))

    for (_, prev, _), (epoch, cur, _s) in zip(parsed, parsed[1:]):
        for uid in sorted(set(prev) | set(cur)):
            p, c = prev.get(uid, 0.0), cur.get(uid, 0.0)
            delta = c - p
            drifts.append(
                UidDrift(uid, epoch, round(p, DECIMALS), round(c, DECIMALS),
                         round(delta, DECIMALS))
            )
            total_drift[uid] = round(total_drift.get(uid, 0.0) + abs(delta), DECIMALS)
            if c == 0.0 and p > min_drop:
                drops.append(ZeroDrop(uid, epoch, round(p, DECIMALS)))

    return HistoryReport(
        tuple(drifts), tuple(drops), tuple(holdouts), dict(sorted(total_drift.items()))
    )
