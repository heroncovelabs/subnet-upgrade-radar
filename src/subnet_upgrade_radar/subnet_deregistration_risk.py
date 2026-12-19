"""Subnet deregistration (pruning) risk tiers from chain snapshots (stdlib only).

When the subnet limit is reached, registering a new subnet prunes the existing
subnet with the lowest moving EMA price among those whose immunity period has
ended. :func:`assess_deregistration_risk` ranks a set of
:class:`SubnetRiskSnapshot` records by how close each subnet is to that
pruning threshold and assigns one of four deterministic tiers:

* ``critical`` -- the exposed (non-immune) subnet with the lowest EMA price,
  i.e. the next pruning candidate.
* ``elevated`` -- the other exposed subnets ranked within the bottom
  :data:`ELEVATED_PRICE_RANK` by EMA price.
* ``watch`` -- exposed subnets within the bottom :data:`WATCH_PRICE_RANK`,
  and immune subnets whose immunity ends within :data:`IMMUNITY_WATCH_BLOCKS`.
* ``safe`` -- everything else.

Exposed subnets with fewer than :data:`LOW_ACTIVE_UIDS` active UIDs are
escalated one tier (``safe`` to ``watch``, ``watch`` to ``elevated``); only the
lowest-priced subnet is ever ``critical``.

Exposed subnets are ranked by ``(ema_price, active_uids, netuid)`` so ties are
broken towards the emptier, then lower-numbered subnet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "SubnetRiskSnapshot",
    "SubnetRiskAssessment",
    "assess_deregistration_risk",
]

TIER_SAFE = "safe"
TIER_WATCH = "watch"
TIER_ELEVATED = "elevated"
TIER_CRITICAL = "critical"
TIERS = (TIER_SAFE, TIER_WATCH, TIER_ELEVATED, TIER_CRITICAL)
_SEVERITY = {tier: level for level, tier in enumerate(TIERS)}

ELEVATED_PRICE_RANK = 3
"""Exposed subnets at or below this EMA price rank (1-based) are elevated."""

WATCH_PRICE_RANK = 10
"""Exposed subnets at or below this EMA price rank (1-based) are watched."""

LOW_ACTIVE_UIDS = 16
"""Exposed subnets with fewer active UIDs than this are escalated one tier."""

IMMUNITY_WATCH_BLOCKS = 7200
"""Immune subnets losing immunity within this many blocks (~1 day) are watched."""


@dataclass(frozen=True)
class SubnetRiskSnapshot:
    """Chain state of one subnet relevant to pruning.

    Attributes:
        netuid: Subnet identifier.
        immunity_end_block: First block at which the subnet can be pruned.
        ema_price: Moving EMA price of the subnet's alpha token.
        active_uids: Number of active UIDs registered on the subnet.
    """

    netuid: int
    immunity_end_block: int
    ema_price: float
    active_uids: int


@dataclass(frozen=True)
class SubnetRiskAssessment:
    """Deregistration risk of one subnet.

    Attributes:
        netuid: Subnet identifier.
        tier: ``safe``, ``watch``, ``elevated`` or ``critical``.
        risk_rank: 1-based position in the overall ranking (1 = most at risk).
        price_rank: 1-based EMA price rank among exposed subnets, or ``None``
            while the subnet is still immune.
        blocks_until_exposed: Blocks left in the immunity period (0 once exposed).
        reasons: Human-readable explanations for the tier, in a fixed order.
    """

    netuid: int
    tier: str
    risk_rank: int
    price_rank: int | None
    blocks_until_exposed: int
    reasons: tuple[str, ...]


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _validate(snapshot: Any) -> SubnetRiskSnapshot:
    if not isinstance(snapshot, SubnetRiskSnapshot):
        raise TypeError("each snapshot must be a SubnetRiskSnapshot")
    _non_negative_int(snapshot.netuid, "netuid")
    label = f"subnet {snapshot.netuid}"
    _non_negative_int(snapshot.immunity_end_block, f"{label} immunity_end_block")
    _non_negative_int(snapshot.active_uids, f"{label} active_uids")
    price = snapshot.ema_price
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise TypeError(f"{label} ema_price must be a number")
    if not math.isfinite(price) or price < 0:
        raise ValueError(f"{label} ema_price must be a finite non-negative number")
    return snapshot


def _escalate(tier: str) -> str:
    """Raise ``tier`` one level, never past ``elevated``."""
    return TIERS[min(_SEVERITY[tier] + 1, _SEVERITY[TIER_ELEVATED])]


def assess_deregistration_risk(
    snapshots: Iterable[SubnetRiskSnapshot], *, current_block: int
) -> list[SubnetRiskAssessment]:
    """Rank subnets by deregistration risk at ``current_block``.

    Returns one :class:`SubnetRiskAssessment` per snapshot, ordered from most
    to least at risk: by tier severity, then exposed before immune subnets,
    then EMA price rank (exposed) or remaining immunity (immune), with
    ``ema_price``, ``active_uids`` and ``netuid`` as final tie-breakers.

    Raises:
        TypeError: if an input has the wrong type.
        ValueError: if a value is negative or non-finite, or a netuid repeats.
    """
    current_block = _non_negative_int(current_block, "current_block")
    validated = [_validate(snapshot) for snapshot in snapshots]
    seen: set[int] = set()
    for snapshot in validated:
        if snapshot.netuid in seen:
            raise ValueError(f"duplicate netuid {snapshot.netuid}")
        seen.add(snapshot.netuid)

    exposed = sorted(
        (s for s in validated if s.immunity_end_block <= current_block),
        key=lambda s: (s.ema_price, s.active_uids, s.netuid),
    )
    price_ranks = {s.netuid: rank for rank, s in enumerate(exposed, start=1)}

    entries = []
    for snapshot in validated:
        price_rank = price_ranks.get(snapshot.netuid)
        remaining = max(snapshot.immunity_end_block - current_block, 0)
        reasons: list[str] = []
        if price_rank is None:
            if remaining <= IMMUNITY_WATCH_BLOCKS:
                tier = TIER_WATCH
                reasons.append(f"immunity ends in {remaining} blocks")
            else:
                tier = TIER_SAFE
                reasons.append(f"immune for {remaining} more blocks")
        else:
            reasons.append(f"EMA price rank {price_rank} of {len(exposed)} exposed")
            if price_rank == 1:
                tier = TIER_CRITICAL
                reasons.append("lowest EMA price: next pruning candidate")
            elif price_rank <= ELEVATED_PRICE_RANK:
                tier = TIER_ELEVATED
            elif price_rank <= WATCH_PRICE_RANK:
                tier = TIER_WATCH
            else:
                tier = TIER_SAFE
            if snapshot.active_uids < LOW_ACTIVE_UIDS:
                reasons.append(f"only {snapshot.active_uids} active UIDs")
                if tier != TIER_CRITICAL:
                    tier = _escalate(tier)
        sort_key = (
            -_SEVERITY[tier],
            price_rank is None,
            price_rank if price_rank is not None else remaining,
            snapshot.ema_price,
            snapshot.active_uids,
            snapshot.netuid,
        )
        entries.append((sort_key, snapshot, tier, price_rank, remaining, reasons))

    entries.sort(key=lambda entry: entry[0])
    return [
        SubnetRiskAssessment(
            netuid=snapshot.netuid,
            tier=tier,
            risk_rank=risk_rank,
            price_rank=price_rank,
            blocks_until_exposed=remaining,
            reasons=tuple(reasons),
        )
        for risk_rank, (_, snapshot, tier, price_rank, remaining, reasons) in enumerate(
            entries, start=1
        )
    ]
