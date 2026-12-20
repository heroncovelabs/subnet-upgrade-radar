"""Subnet deregistration risk scoring with weighted bands (stdlib only).

Each subnet is a mapping::

    {
        "netuid": 7,
        "emission_share": 0.004,
        "age_blocks": 120_000,
        "immunity_remaining_blocks": 0,
    }

``netuid`` is a non-negative ``int``; ``emission_share`` a finite fraction in
``[0, 1]`` of recent network emission; ``age_blocks`` the non-negative number
of blocks since the netuid was registered; ``immunity_remaining_blocks`` the
non-negative number of blocks left in its immunity period.  ``bool`` is never
accepted as a number.

:func:`scoreDeregistrationRisk` maps every factor to a risk in ``[0, 1]``
through a fixed band table (the first band whose exclusive upper bound exceeds
the value wins) and combines them with :data:`WEIGHTS`:

* ``emission`` -- a small emission share is the main deregistration trigger;
* ``age`` -- young netuids have no track record to fall back on;
* ``immunity`` -- an expired or expiring immunity period exposes the subnet.

The weighted score is rounded to :data:`SCORE_DECIMALS` places and labelled
with the first :data:`LEVELS` entry whose threshold it reaches.  Records are
ranked by higher score, then lower netuid, so the output never depends on
input order.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "AGE_BANDS",
    "EMISSION_BANDS",
    "IMMUNITY_BANDS",
    "LEVELS",
    "SCORE_DECIMALS",
    "WEIGHTS",
    "DeregistrationRiskScore",
    "scoreDeregistrationRisk",
    "score_deregistration_risk",
]

#: Decimal places kept on every reported score.
SCORE_DECIMALS = 6

#: Blocks per day on Finney (12 second block time).
_DAY = 7_200

#: ``(exclusive upper bound, risk)`` bands for the recent emission share.
EMISSION_BANDS: tuple[tuple[float, float], ...] = (
    (0.001, 1.0),
    (0.005, 0.75),
    (0.01, 0.5),
    (0.02, 0.25),
    (math.inf, 0.0),
)

#: ``(exclusive upper bound, risk)`` bands for netuid age in blocks.
AGE_BANDS: tuple[tuple[float, float], ...] = (
    (7 * _DAY, 1.0),
    (30 * _DAY, 0.6),
    (90 * _DAY, 0.3),
    (math.inf, 0.0),
)

#: ``(exclusive upper bound, risk)`` bands for remaining immunity blocks.
IMMUNITY_BANDS: tuple[tuple[float, float], ...] = (
    (1, 1.0),
    (_DAY, 0.75),
    (7 * _DAY, 0.4),
    (math.inf, 0.0),
)

#: Weight of each factor in the combined score; they sum to ``1``.
WEIGHTS: Mapping[str, float] = {"emission": 0.5, "age": 0.2, "immunity": 0.3}

#: ``(minimum score, level)`` pairs, checked from the top.
LEVELS: tuple[tuple[float, str], ...] = (
    (0.75, "critical"),
    (0.5, "high"),
    (0.25, "medium"),
    (0.0, "low"),
)


@dataclass(frozen=True)
class DeregistrationRiskScore:
    """Deregistration risk for one subnet.

    Attributes:
        rank: 1-based position, riskiest first.
        netuid: Subnet the score belongs to.
        score: Weighted risk in ``[0, 1]``.
        level: ``"critical"``, ``"high"``, ``"medium"`` or ``"low"``.
        emission_risk: Band risk of the recent emission share.
        age_risk: Band risk of the netuid age.
        immunity_risk: Band risk of the remaining immunity period.
    """

    rank: int
    netuid: int
    score: float
    level: str
    emission_risk: float
    age_risk: float
    immunity_risk: float


def _band(value: float, bands: tuple[tuple[float, float], ...]) -> float:
    for upper, risk in bands:
        if value < upper:
            return risk
    raise AssertionError("band tables end with an infinite bound")


def _level(score: float) -> str:
    for threshold, level in LEVELS:
        if score >= threshold:
            return level
    raise AssertionError("scores are never negative")


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")
    return float(value)


def _score(subnet: Any) -> DeregistrationRiskScore:
    if not isinstance(subnet, Mapping):
        raise TypeError("subnets must be mappings")
    for key in ("netuid", "emission_share", "age_blocks", "immunity_remaining_blocks"):
        if key not in subnet:
            raise ValueError(f"subnet is missing {key!r}")
    netuid = subnet["netuid"]
    if isinstance(netuid, bool) or not isinstance(netuid, int) or netuid < 0:
        raise ValueError("netuid must be a non-negative integer")
    share = _number(subnet["emission_share"], f"subnet {netuid} emission_share")
    if share > 1:
        raise ValueError(f"subnet {netuid} emission_share must be within [0, 1]")
    age = _number(subnet["age_blocks"], f"subnet {netuid} age_blocks")
    immunity = _number(
        subnet["immunity_remaining_blocks"], f"subnet {netuid} immunity_remaining_blocks"
    )

    risks = {
        "emission": _band(share, EMISSION_BANDS),
        "age": _band(age, AGE_BANDS),
        "immunity": _band(immunity, IMMUNITY_BANDS),
    }
    weighted = math.fsum(WEIGHTS[name] * risk for name, risk in risks.items())
    # Adding 0.0 folds a rounded -0.0 into 0.0.
    score = round(weighted, SCORE_DECIMALS) + 0.0
    return DeregistrationRiskScore(
        rank=0,
        netuid=netuid,
        score=score,
        level=_level(score),
        emission_risk=risks["emission"],
        age_risk=risks["age"],
        immunity_risk=risks["immunity"],
    )


def scoreDeregistrationRisk(subnets: Iterable[Mapping[str, Any]]) -> list[DeregistrationRiskScore]:
    """Score every subnet's deregistration risk and rank them riskiest first.

    Returns an empty list when there are no subnets. Raises ``TypeError`` or
    ``ValueError`` on a malformed subnet or a duplicate netuid.
    """
    scores: list[DeregistrationRiskScore] = []
    seen: set[int] = set()
    for subnet in subnets:
        score = _score(subnet)
        if score.netuid in seen:
            raise ValueError(f"duplicate subnet {score.netuid}")
        seen.add(score.netuid)
        scores.append(score)
    scores.sort(key=lambda s: (-s.score, s.netuid))
    return [replace(s, rank=position) for position, s in enumerate(scores, start=1)]


score_deregistration_risk = scoreDeregistrationRisk
