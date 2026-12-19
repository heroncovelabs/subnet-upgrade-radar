"""Deterministic 0-100 subnet health scoring from chain snapshots (stdlib only).

:func:`score_subnet_health` turns one snapshot of the four signals below into a
transparent, reproducible health score. Each signal yields a normalised
sub-score between 0.0 and 1.0, which is multiplied by a fixed weight; the
weighted sub-scores are summed and scaled to 0-100.

Weights (they sum to 1.0):

* ``validator_count``   -- 0.30: more active validators means a more
  decentralised, resilient subnet. Full sub-score at
  :data:`FULL_VALIDATOR_COUNT` validators or more, 0 for none.
* ``emission_share``    -- 0.25: the fraction of total network emission the
  subnet attracts, in ``[0, 1]``. Full sub-score at
  :data:`FULL_EMISSION_SHARE` or more, 0 for none.
* ``registration_cost`` -- 0.20: the TAO registration cost of a slot. A cost
  near :data:`REGISTRATION_COST_TARGET` signals healthy demand, while free
  slots (no skin in the game) or runaway costs are penalised. The sub-score
  peaks at the target and falls linearly to 0 at
  :data:`REGISTRATION_COST_BAND` away from it on either side.
* ``upgrade_recency``   -- 0.25: the age in blocks since the last runtime
  upgrade. A fresh upgrade scores 1.0; the sub-score decays linearly to 0.0
  once the upgrade is :data:`UPGRADE_RECENCY_WINDOW_BLOCKS` blocks old.

The module also reports the *named factors that moved the total*: for every
signal whose sub-score is not 1.0, a :class:`HealthFactor` explains how many
points of the 100-point total were lost and why. When every sub-score is
perfect the ``factors`` tuple is empty.

Severity bands for the final score: ``healthy`` (75-100), ``fair`` (50-74),
``weak`` (25-49), ``critical`` (0-24).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "BAND_CRITICAL",
    "BAND_FAIR",
    "BAND_HEALTHY",
    "BAND_WEAK",
    "DEFAULT_WEIGHTS",
    "FULL_EMISSION_SHARE",
    "FULL_VALIDATOR_COUNT",
    "HealthFactor",
    "HealthSubScore",
    "REGISTRATION_COST_BAND",
    "REGISTRATION_COST_TARGET",
    "SubnetHealthScore",
    "UPGRADE_RECENCY_WINDOW_BLOCKS",
    "band_for_score",
    "score_subnet_health",
]

MAX_SCORE = 100.0

#: Validator count at or above which the validator sub-score is saturated.
FULL_VALIDATOR_COUNT = 64
#: Emission share (fraction of total network emission) that saturates the sub-score.
FULL_EMISSION_SHARE = 0.05
#: Registration cost that earns the full registration-cost sub-score (TAO).
REGISTRATION_COST_TARGET = 1.0
#: Distance from the target at which the sub-score reaches 0; with the default
#: target of 1.0 the sub-score is 0 at cost 0 and at cost 2.0.
REGISTRATION_COST_BAND = 1.0
#: Upgrade age in blocks at which the recency sub-score reaches 0.
UPGRADE_RECENCY_WINDOW_BLOCKS = 7_200

#: Fixed weights of the four sub-scores, in declaration order.
DEFAULT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("validator_count", 0.30),
    ("emission_share", 0.25),
    ("registration_cost", 0.20),
    ("upgrade_recency", 0.25),
)

BAND_HEALTHY = "healthy"
BAND_FAIR = "fair"
BAND_WEAK = "weak"
BAND_CRITICAL = "critical"

_REQUIRED_FIELDS = (
    "validator_count",
    "emission_share",
    "registration_cost",
    "upgrade_recency",
)

_POINTS_EPSILON = 1e-9


def _require_number(snapshot: Mapping[str, Any], field: str) -> float:
    if field not in snapshot:
        raise ValueError(f"snapshot missing required field: {field}")
    value = snapshot[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if number < 0:
        raise ValueError(f"{field} must be non-negative")
    return number


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _validator_sub_score(count: float) -> tuple[float, str]:
    sub = _clamp01(count / FULL_VALIDATOR_COUNT)
    if count == 0:
        return 0.0, "no validators registered on the subnet"
    if count < FULL_VALIDATOR_COUNT:
        return sub, f"only {count:g} of {FULL_VALIDATOR_COUNT} validators for full credit"
    return 1.0, f"{count:g} validators meets the {FULL_VALIDATOR_COUNT} target"


def _emission_sub_score(share: float) -> tuple[float, str]:
    if share > 1.0:
        raise ValueError("emission_share must be in [0, 1]")
    sub = _clamp01(share / FULL_EMISSION_SHARE)
    if share == 0:
        return 0.0, "subnet receives no emission share"
    if share < FULL_EMISSION_SHARE:
        return (
            sub,
            f"emission share {share:g} is below the {FULL_EMISSION_SHARE:g} target",
        )
    return 1.0, f"emission share {share:g} meets the {FULL_EMISSION_SHARE:g} target"


def _registration_cost_sub_score(cost: float) -> tuple[float, str]:
    distance = abs(cost - REGISTRATION_COST_TARGET)
    sub = _clamp01(1.0 - distance / REGISTRATION_COST_BAND)
    if sub >= 1.0:
        return 1.0, f"registration cost {cost:g} is at the {REGISTRATION_COST_TARGET:g} target"
    if cost < REGISTRATION_COST_TARGET:
        return (
            sub,
            f"registration cost {cost:g} is below the {REGISTRATION_COST_TARGET:g} target "
            "(low demand or free slots)",
        )
    return (
        sub,
        f"registration cost {cost:g} is above the {REGISTRATION_COST_TARGET:g} target "
        "(prohibitively expensive)",
    )


def _upgrade_recency_sub_score(age: float) -> tuple[float, str]:
    sub = _clamp01(1.0 - age / UPGRADE_RECENCY_WINDOW_BLOCKS)
    if age == 0:
        return 1.0, "upgrade landed in the current block"
    if age < UPGRADE_RECENCY_WINDOW_BLOCKS:
        return (
            sub,
            f"last upgrade was {age:g} blocks ago (window {UPGRADE_RECENCY_WINDOW_BLOCKS})",
        )
    return (
        0.0,
        f"last upgrade was {age:g} blocks ago, older than the "
        f"{UPGRADE_RECENCY_WINDOW_BLOCKS}-block window",
    )


def band_for_score(score: float) -> str:
    """Map a 0-100 health score to its descriptive band."""
    if score >= 75:
        return BAND_HEALTHY
    if score >= 50:
        return BAND_FAIR
    if score >= 25:
        return BAND_WEAK
    return BAND_CRITICAL


@dataclass(frozen=True)
class HealthSubScore:
    """One transparent weighted component of the health score.

    Attributes:
        name: Signal name (``validator_count``, ``emission_share``,
            ``registration_cost`` or ``upgrade_recency``).
        value: Raw input value from the snapshot.
        sub_score: Normalised sub-score in ``[0.0, 1.0]``.
        weight: Weight of this signal in the weighted average.
        weighted_points: ``sub_score * weight * 100`` contribution to the total.
        max_points: ``weight * 100``, the most this signal can contribute.
        detail: Human-readable explanation of the sub-score.
    """

    name: str
    value: float
    sub_score: float
    weight: float
    weighted_points: float
    max_points: float
    detail: str


@dataclass(frozen=True)
class HealthFactor:
    """A named factor that moved the total score (i.e. cost it some points).

    Attributes:
        name: Signal name, matching :class:`HealthSubScore.name`.
        points_lost: Positive number of 0-100 points this signal cost.
        reason: Human-readable explanation of why points were lost.
    """

    name: str
    points_lost: float
    reason: str


@dataclass(frozen=True)
class SubnetHealthScore:
    """Result of :func:`score_subnet_health`.

    Attributes:
        netuid: Subnet identifier when supplied in the snapshot, else ``None``.
        score: Final score in ``[0.0, 100.0]``, rounded to 2 decimal places.
        band: One of ``healthy``, ``fair``, ``weak`` or ``critical``.
        sub_scores: Weighted sub-scores in fixed declaration order.
        factors: Named factors that moved the total, ordered by
            ``points_lost`` descending then declaration order.
        reasons: ``detail`` strings of every sub-score, in declaration order.
    """

    netuid: int | None
    score: float
    band: str
    sub_scores: tuple[HealthSubScore, ...]
    factors: tuple[HealthFactor, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return a plain, JSON-friendly dictionary view of the score."""
        return {
            "netuid": self.netuid,
            "score": self.score,
            "band": self.band,
            "sub_scores": [
                {
                    "name": s.name,
                    "value": s.value,
                    "sub_score": s.sub_score,
                    "weight": s.weight,
                    "weighted_points": s.weighted_points,
                    "max_points": s.max_points,
                    "detail": s.detail,
                }
                for s in self.sub_scores
            ],
            "factors": [
                {
                    "name": f.name,
                    "points_lost": f.points_lost,
                    "reason": f.reason,
                }
                for f in self.factors
            ],
            "reasons": list(self.reasons),
        }


def _optional_netuid(snapshot: Mapping[str, Any]) -> int | None:
    if "netuid" not in snapshot or snapshot["netuid"] is None:
        return None
    netuid = snapshot["netuid"]
    if isinstance(netuid, bool) or not isinstance(netuid, int):
        raise ValueError(f"netuid must be an integer, got {type(netuid).__name__}")
    if netuid < 0:
        raise ValueError("netuid must be non-negative")
    return netuid


def score_subnet_health(snapshot: Mapping[str, Any]) -> SubnetHealthScore:
    """Score a subnet's health from a snapshot mapping.

    ``snapshot`` must contain the numeric, finite, non-negative fields
    ``validator_count``, ``emission_share`` (in ``[0, 1]``),
    ``registration_cost`` and ``upgrade_recency`` (blocks since last upgrade).
    An optional integer ``netuid`` is echoed back on the result.

    Returns:
        A :class:`SubnetHealthScore` with the weighted sub-scores, the named
        factors that moved the total, and a descriptive band.

    Raises:
        ValueError: if the snapshot is not a mapping, a required field is
            missing, non-numeric, boolean, negative or non-finite, or
            ``netuid`` is not a non-negative integer.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("snapshot must be a mapping")

    netuid = _optional_netuid(snapshot)
    values = {field: _require_number(snapshot, field) for field in _REQUIRED_FIELDS}

    calculators = {
        "validator_count": _validator_sub_score,
        "emission_share": _emission_sub_score,
        "registration_cost": _registration_cost_sub_score,
        "upgrade_recency": _upgrade_recency_sub_score,
    }

    sub_scores: list[HealthSubScore] = []
    factors: list[HealthFactor] = []
    reasons: list[str] = []

    for name, weight in DEFAULT_WEIGHTS:
        value = values[name]
        sub, detail = calculators[name](value)
        max_points = weight * MAX_SCORE
        weighted_points = sub * max_points
        sub_scores.append(
            HealthSubScore(
                name=name,
                value=value,
                sub_score=sub,
                weight=weight,
                weighted_points=weighted_points,
                max_points=max_points,
                detail=detail,
            )
        )
        reasons.append(detail)
        lost = max_points - weighted_points
        if lost > _POINTS_EPSILON:
            factors.append(HealthFactor(name=name, points_lost=lost, reason=detail))

    factors.sort(key=lambda factor: -factor.points_lost)

    total = max(0.0, min(MAX_SCORE, sum(s.weighted_points for s in sub_scores)))
    # Rounded to 2 dp after summing the full-precision weighted sub-scores.
    rounded_total = round(total + 0.0, 2)

    return SubnetHealthScore(
        netuid=netuid,
        score=rounded_total,
        band=band_for_score(rounded_total),
        sub_scores=tuple(sub_scores),
        factors=tuple(factors),
        reasons=tuple(reasons),
    )
