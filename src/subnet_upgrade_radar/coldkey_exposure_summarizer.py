"""Summarize coldkey stake exposure across subnets (stdlib only).

Holdings are injected as an iterable of mappings, one per stake position::

    {"coldkey": "5C...", "netuid": 1, "stake": 120.5}

``coldkey`` is a non-empty ``str``, ``netuid`` a non-negative ``int`` and
``stake`` a finite non-negative ``int``, ``float``, ``Decimal`` or decimal
``str`` (``bool`` is rejected).  Several positions of one coldkey on the same
subnet (e.g. delegated to different hotkeys) are added together.

:func:`summarizeColdkeyExposure` returns one :class:`ColdkeyExposureSummary`
per coldkey with:

* ``total_stake`` and ``subnet_count`` -- stake held and subnets touched;
* ``exposures`` -- per-subnet :class:`SubnetExposure` records, largest stake
  first (ties broken by netuid), each with its share of the coldkey's total;
* ``top_netuid`` / ``top_share`` -- the largest position and its share;
* ``hhi`` -- Herfindahl-Hirschman index (sum of squared shares) in ``(0, 1]``;
  ``1`` means everything sits on one subnet;
* ``tier`` -- ``"diversified"``, ``"moderate"``, ``"concentrated"`` or
  ``"critical"`` by ``top_share`` according to :data:`EXPOSURE_TIERS`, or
  ``"none"`` when the coldkey holds no stake at all.

Shares are computed exactly with :class:`fractions.Fraction` and only rounded
to :data:`SHARE_DECIMALS` places for the report.  Summaries are ordered by
total stake descending, then coldkey, so equal inputs always give equal
reports regardless of input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "EXPOSURE_TIERS",
    "SHARE_DECIMALS",
    "ColdkeyExposureSummary",
    "SubnetExposure",
    "summarizeColdkeyExposure",
]

SHARE_DECIMALS = 6
"""Decimal places kept on reported ratios (shares and ``hhi``)."""

EXPOSURE_TIERS = (
    (Fraction(1, 4), "diversified"),
    (Fraction(1, 2), "moderate"),
    (Fraction(4, 5), "concentrated"),
)
"""Upper (exclusive) top-share bound of each tier; anything above is ``"critical"``."""


@dataclass(frozen=True)
class SubnetExposure:
    """A coldkey's combined stake on one subnet."""

    netuid: int
    stake: float
    share: float


@dataclass(frozen=True)
class ColdkeyExposureSummary:
    """Deterministic cross-subnet stake exposure summary for one coldkey."""

    coldkey: str
    total_stake: float
    subnet_count: int
    top_netuid: int | None
    top_share: float
    hhi: float
    tier: str
    exposures: tuple[SubnetExposure, ...]


def _stake(value: Any, coldkey: str) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"stake of {coldkey!r} must be an int, float, Decimal or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"stake of {coldkey!r} is not a number: {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"stake of {coldkey!r} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"stake of {coldkey!r} must be finite, got {value!r}")
    stake = Fraction(value)
    if stake < 0:
        raise ValueError(f"stake of {coldkey!r} must be non-negative, got {value!r}")
    return stake


def _group(holdings: Iterable[Mapping[str, Any]]) -> dict[str, dict[int, Fraction]]:
    """Return ``{coldkey: {netuid: stake}}`` from validated holding records."""
    if isinstance(holdings, (str, bytes, Mapping)) or not isinstance(holdings, Iterable):
        raise TypeError("holdings must be an iterable of holding mappings")
    grouped: dict[str, dict[int, Fraction]] = {}
    for record in holdings:
        if not isinstance(record, Mapping):
            raise TypeError(f"each holding must be a mapping, got {type(record).__name__}")
        for key in ("coldkey", "netuid", "stake"):
            if key not in record:
                raise ValueError(f"holding is missing {key!r}")
        coldkey, netuid = record["coldkey"], record["netuid"]
        if not isinstance(coldkey, str) or not coldkey.strip():
            raise ValueError(f"coldkey must be a non-empty string, got {coldkey!r}")
        if isinstance(netuid, bool) or not isinstance(netuid, int) or netuid < 0:
            raise ValueError(f"netuid of {coldkey!r} must be a non-negative integer, got {netuid!r}")
        stake = _stake(record["stake"], coldkey)
        subnets = grouped.setdefault(coldkey.strip(), {})
        subnets[netuid] = subnets.get(netuid, Fraction(0)) + stake
    return grouped


def _tier(top_share: Fraction) -> str:
    for bound, name in EXPOSURE_TIERS:
        if top_share < bound:
            return name
    return "critical"


def _ratio(value: Fraction) -> float:
    return round(float(value), SHARE_DECIMALS)


def _summarize(coldkey: str, subnets: dict[int, Fraction]) -> ColdkeyExposureSummary:
    total = sum(subnets.values(), Fraction(0))
    ranked = sorted(subnets.items(), key=lambda item: (-item[1], item[0]))
    if total == 0:
        return ColdkeyExposureSummary(
            coldkey=coldkey,
            total_stake=0.0,
            subnet_count=len(ranked),
            top_netuid=None,
            top_share=0.0,
            hhi=0.0,
            tier="none",
            exposures=tuple(SubnetExposure(netuid, 0.0, 0.0) for netuid, _ in ranked),
        )
    shares = [(netuid, stake, stake / total) for netuid, stake in ranked]
    top_netuid, _, top_share = shares[0]
    return ColdkeyExposureSummary(
        coldkey=coldkey,
        total_stake=float(total),
        subnet_count=len(ranked),
        top_netuid=top_netuid,
        top_share=_ratio(top_share),
        hhi=_ratio(sum((share * share for _, _, share in shares), Fraction(0))),
        tier=_tier(top_share),
        exposures=tuple(
            SubnetExposure(netuid, float(stake), _ratio(share)) for netuid, stake, share in shares
        ),
    )


def summarizeColdkeyExposure(
    holdings: Iterable[Mapping[str, Any]],
) -> list[ColdkeyExposureSummary]:
    """Summarize each coldkey's stake exposure across subnets.

    Returns an empty list when there are no holdings.  Raises ``TypeError``
    for non-iterable input, non-mapping records or badly typed stakes, and
    ``ValueError`` for missing fields, empty coldkeys, invalid netuids, and
    negative, NaN, infinite or unparsable stakes.
    """
    grouped = _group(holdings)
    summaries = [_summarize(coldkey, subnets) for coldkey, subnets in grouped.items()]
    summaries.sort(key=lambda summary: (-summary.total_stake, summary.coldkey))
    return summaries
