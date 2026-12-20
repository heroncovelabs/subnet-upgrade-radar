"""Gini and Herfindahl-Hirschman concentration of emission shares (stdlib only).

The emission share vector is injected as a sequence of finite non-negative
numbers (``int``, ``float``, ``Decimal`` or ``Fraction``; ``bool`` is
rejected), one per subnet or participant.  Shares need not sum to one: they
are normalized by their total, so raw emission amounts work as well as
fractions or percentages.

:func:`computeEmissionConcentration` returns a :class:`ConcentrationIndex`
with:

* ``participant_count`` -- number of shares supplied;
* ``gini`` -- Gini coefficient in ``[0, 1)``: ``0`` means emission is spread
  perfectly evenly, values near ``1`` mean one participant receives nearly
  all of it;
* ``hhi`` -- Herfindahl-Hirschman index on the conventional ``0..10000``
  scale (sum of squared percentage shares);
* ``effective_participants`` -- ``10000 / hhi``, the number of equal-sized
  participants that would give the same HHI;
* ``level`` -- ``"unconcentrated"``, ``"moderate"`` or ``"high"`` according
  to the HHI thresholds in :data:`HHI_LEVELS`.

All indices are computed exactly with :class:`fractions.Fraction` and only
rounded for the report, so equal inputs always give equal results regardless
of input order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Rational
from typing import Any

__all__ = [
    "HHI_LEVELS",
    "HHI_SCALE",
    "RATIO_DECIMALS",
    "ConcentrationIndex",
    "computeEmissionConcentration",
]

RATIO_DECIMALS = 6
"""Decimal places kept on reported indices."""

HHI_SCALE = 10000
"""HHI of a single participant holding all emission."""

HHI_LEVELS = (
    (1500, "unconcentrated"),
    (2500, "moderate"),
)
"""Upper (exclusive) HHI bound of each level; anything at or above is ``"high"``."""


@dataclass(frozen=True)
class ConcentrationIndex:
    """Deterministic emission concentration summary."""

    participant_count: int
    gini: float
    hhi: float
    effective_participants: float
    level: str


def _share(value: Any, index: int) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Rational)):
        raise TypeError(f"share at index {index} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"share at index {index} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"share at index {index} must be finite, got {value!r}")
    share = Fraction(value)
    if share < 0:
        raise ValueError(f"share at index {index} must be non-negative, got {value!r}")
    return share


def _gini(ascending: list[Fraction], total: Fraction) -> Fraction:
    """Return the exact Gini coefficient of shares sorted in ascending order."""
    count = len(ascending)
    weighted = sum((2 * rank - count - 1) * share for rank, share in enumerate(ascending, 1))
    return Fraction(weighted) / (count * total)


def _level(hhi: Fraction) -> str:
    for bound, label in HHI_LEVELS:
        if hhi < bound:
            return label
    return "high"


def computeEmissionConcentration(shares: Sequence[Any]) -> ConcentrationIndex:
    """Return the Gini/HHI concentration of an emission share vector.

    Raises ``TypeError`` for a non-sequence or non-numeric share and
    ``ValueError`` for an empty vector, a negative or non-finite share, or a
    vector whose shares are all zero.
    """
    if isinstance(shares, (str, bytes, Mapping)) or not isinstance(shares, Sequence):
        raise TypeError("shares must be a sequence of numbers")
    values = [_share(value, index) for index, value in enumerate(shares)]
    if not values:
        raise ValueError("shares must not be empty")
    total = sum(values, Fraction(0))
    if total == 0:
        raise ValueError("shares must not all be zero")

    gini = _gini(sorted(values), total)
    hhi = HHI_SCALE * sum((value / total) ** 2 for value in values)
    return ConcentrationIndex(
        participant_count=len(values),
        gini=round(float(gini), RATIO_DECIMALS),
        hhi=round(float(hhi), RATIO_DECIMALS),
        effective_participants=round(float(HHI_SCALE / hhi), RATIO_DECIMALS),
        level=_level(hhi),
    )
