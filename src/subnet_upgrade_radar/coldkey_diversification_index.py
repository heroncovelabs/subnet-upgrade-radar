"""Diversification index for one coldkey's stake across subnets (stdlib only).

Holdings are injected either as a mapping ``{netuid: stake}`` or as an
iterable of position mappings::

    {"netuid": 1, "stake": 120.5}

``netuid`` is a non-negative ``int`` and ``stake`` a finite non-negative
``int``, ``float``, ``Decimal`` or decimal ``str`` (``bool`` is rejected).
Several positions on the same subnet (e.g. delegated to different hotkeys) are
added together; subnets whose combined stake is zero are ignored.

:func:`computeColdkeyDiversification` returns a
:class:`ColdkeyDiversificationReport` with:

* ``total_stake`` and ``subnet_count`` -- stake held and subnets with stake;
* ``shares`` -- per-subnet :class:`SubnetShare` records, largest stake first
  (ties broken by netuid);
* ``hhi`` -- Herfindahl-Hirschman index (sum of squared shares) in ``(0, 1]``;
* ``effective_count`` -- inverse Herfindahl ``1 / hhi``, the number of equally
  sized positions that would give the same concentration;
* ``entropy`` -- Shannon entropy of the shares in bits;
* ``entropy_effective_count`` -- ``2 ** entropy`` (Hill number of order 1);
* ``evenness`` -- ``entropy / log2(subnet_count)`` in ``[0, 1]`` (Pielou),
  ``0`` when fewer than two subnets hold stake;
* ``diversification_index`` -- ``1 - hhi`` (Gini-Simpson) in ``[0, 1)``;
  ``0`` means everything sits on one subnet.

``hhi`` and ``effective_count`` are computed exactly with
:class:`fractions.Fraction`; entropy is summed with :func:`math.fsum` over
shares in report order.  Reported ratios are rounded to :data:`RATIO_DECIMALS`
places, so equal inputs always give equal reports regardless of input order.
An empty or all-zero holding set yields a report with every measure at ``0``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "RATIO_DECIMALS",
    "ColdkeyDiversificationReport",
    "SubnetShare",
    "computeColdkeyDiversification",
]

RATIO_DECIMALS = 6
"""Decimal places kept on reported ratios and derived measures."""


@dataclass(frozen=True)
class SubnetShare:
    """Combined stake on one subnet and its share of the coldkey's total."""

    netuid: int
    stake: float
    share: float


@dataclass(frozen=True)
class ColdkeyDiversificationReport:
    """Deterministic cross-subnet diversification measures for one coldkey."""

    total_stake: float
    subnet_count: int
    hhi: float
    effective_count: float
    entropy: float
    entropy_effective_count: float
    evenness: float
    diversification_index: float
    shares: tuple[SubnetShare, ...]


def _stake(value: Any, netuid: int) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"stake on netuid {netuid} must be an int, float, Decimal or str, "
            f"got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"stake on netuid {netuid} is not a number: {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"stake on netuid {netuid} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"stake on netuid {netuid} must be finite, got {value!r}")
    stake = Fraction(value)
    if stake < 0:
        raise ValueError(f"stake on netuid {netuid} must be non-negative, got {value!r}")
    return stake


def _netuid(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"netuid must be a non-negative integer, got {value!r}")
    return value


def _positions(holdings: Any) -> Iterable[tuple[Any, Any]]:
    """Yield raw ``(netuid, stake)`` pairs from either supported input shape."""
    if isinstance(holdings, Mapping):
        yield from holdings.items()
        return
    if isinstance(holdings, (str, bytes)) or not isinstance(holdings, Iterable):
        raise TypeError("holdings must be a {netuid: stake} mapping or an iterable of positions")
    for record in holdings:
        if not isinstance(record, Mapping):
            raise TypeError(f"each position must be a mapping, got {type(record).__name__}")
        for key in ("netuid", "stake"):
            if key not in record:
                raise ValueError(f"position is missing {key!r}")
        yield record["netuid"], record["stake"]


def _group(holdings: Any) -> dict[int, Fraction]:
    """Return ``{netuid: stake}`` with validated, summed, positive stakes."""
    grouped: dict[int, Fraction] = {}
    for raw_netuid, raw_stake in _positions(holdings):
        netuid = _netuid(raw_netuid)
        grouped[netuid] = grouped.get(netuid, Fraction(0)) + _stake(raw_stake, netuid)
    return {netuid: stake for netuid, stake in grouped.items() if stake > 0}


def _round(value: float) -> float:
    return round(value, RATIO_DECIMALS)


def computeColdkeyDiversification(holdings: Any) -> ColdkeyDiversificationReport:
    """Compute diversification measures for one coldkey's subnet holdings.

    Raises ``TypeError`` for unsupported input shapes, non-mapping positions
    or badly typed stakes, and ``ValueError`` for missing fields, invalid
    netuids, and negative, NaN, infinite or unparsable stakes.
    """
    grouped = _group(holdings)
    if not grouped:
        return ColdkeyDiversificationReport(
            total_stake=0.0,
            subnet_count=0,
            hhi=0.0,
            effective_count=0.0,
            entropy=0.0,
            entropy_effective_count=0.0,
            evenness=0.0,
            diversification_index=0.0,
            shares=(),
        )
    total = sum(grouped.values(), Fraction(0))
    ranked = sorted(grouped.items(), key=lambda item: (-item[1], item[0]))
    shares = [(netuid, stake, stake / total) for netuid, stake in ranked]
    hhi = sum((share * share for _, _, share in shares), Fraction(0))
    entropy = math.fsum(float(share) * math.log2(1 / share) for _, _, share in shares)
    count = len(shares)
    evenness = min(entropy / math.log2(count), 1.0) if count > 1 else 0.0
    return ColdkeyDiversificationReport(
        total_stake=float(total),
        subnet_count=count,
        hhi=_round(float(hhi)),
        effective_count=_round(float(1 / hhi)),
        entropy=_round(entropy),
        entropy_effective_count=_round(2.0**entropy),
        evenness=_round(evenness),
        diversification_index=_round(float(1 - hhi)),
        shares=tuple(
            SubnetShare(netuid, float(stake), _round(float(share))) for netuid, stake, share in shares
        ),
    )
