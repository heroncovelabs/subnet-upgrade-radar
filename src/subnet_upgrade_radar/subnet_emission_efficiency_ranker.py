"""Rank subnets by emission per unit of stake (stdlib only).

Subnets are injected as an iterable of mappings, each with a non-negative
``int`` ``netuid`` plus a finite non-negative ``emission`` and ``stake``
(``int``, ``float``, ``Decimal`` or decimal ``str``; ``bool`` is rejected).
Netuids must be unique.

:func:`rankEmissionEfficiency` returns one :class:`EmissionEfficiencyRank`
per subnet, ordered from most to least efficient:

* ``rank`` -- 1-based position in the ranking;
* ``netuid`` -- the subnet identifier;
* ``emission`` / ``stake`` -- the supplied values as floats;
* ``efficiency`` -- ``emission / stake`` rounded to
  :data:`EFFICIENCY_DECIMALS` places, or ``None`` when the subnet has no
  stake and its efficiency is undefined.

Efficiencies are compared exactly with :class:`fractions.Fraction`; equal
efficiencies are tie-broken by ascending ``netuid``, and subnets with zero
stake are ranked last (also by ascending ``netuid``), so equal inputs always
give equal rankings regardless of input order.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "EFFICIENCY_DECIMALS",
    "EmissionEfficiencyRank",
    "rankEmissionEfficiency",
]

EFFICIENCY_DECIMALS = 9
"""Decimal places kept on the reported ``efficiency``."""


@dataclass(frozen=True)
class EmissionEfficiencyRank:
    """Position of one subnet in the emission efficiency ranking."""

    rank: int
    netuid: int
    emission: float
    stake: float
    efficiency: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _amount(value: Any, field: str, netuid: int) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    label = f"{field} of subnet {netuid}"
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"{label} must be an int, float, Decimal or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{label} is not a number: {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    amount = Fraction(value)
    if amount < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return amount


def _normalize(subnets: Iterable[Mapping[str, Any]]) -> dict[int, tuple[Fraction, Fraction]]:
    """Return ``{netuid: (emission, stake)}`` from validated subnet records."""
    if isinstance(subnets, (str, bytes, Mapping)) or not isinstance(subnets, Iterable):
        raise TypeError("subnets must be an iterable of subnet mappings")
    amounts: dict[int, tuple[Fraction, Fraction]] = {}
    for record in subnets:
        if not isinstance(record, Mapping):
            raise TypeError(f"each subnet must be a mapping, got {type(record).__name__}")
        if not {"netuid", "emission", "stake"} <= record.keys():
            raise ValueError("each subnet needs 'netuid', 'emission' and 'stake'")
        netuid = record["netuid"]
        if isinstance(netuid, bool) or not isinstance(netuid, int):
            raise TypeError(f"subnet netuid must be an int, got {type(netuid).__name__}")
        if netuid < 0:
            raise ValueError(f"subnet netuid must be non-negative, got {netuid!r}")
        if netuid in amounts:
            raise ValueError(f"duplicate subnet netuid {netuid}")
        amounts[netuid] = (
            _amount(record["emission"], "emission", netuid),
            _amount(record["stake"], "stake", netuid),
        )
    return amounts


def rankEmissionEfficiency(
    subnets: Iterable[Mapping[str, Any]],
) -> list[EmissionEfficiencyRank]:
    """Rank subnets by emission per unit of stake, most efficient first.

    Raises ``TypeError`` for non-iterable input, non-mapping records and badly
    typed netuids or amounts, and ``ValueError`` for missing fields, negative
    or duplicate netuids, and negative, NaN, infinite or unparsable amounts.
    """
    efficiencies = {
        netuid: (emission / stake if stake else None, emission, stake)
        for netuid, (emission, stake) in _normalize(subnets).items()
    }
    ordered = sorted(
        efficiencies.items(),
        key=lambda item: (item[1][0] is None, -(item[1][0] or 0), item[0]),
    )
    return [
        EmissionEfficiencyRank(
            rank=rank,
            netuid=netuid,
            emission=float(emission),
            stake=float(stake),
            efficiency=None if efficiency is None else round(float(efficiency), EFFICIENCY_DECIMALS),
        )
        for rank, (netuid, (efficiency, emission, stake)) in enumerate(ordered, 1)
    ]
