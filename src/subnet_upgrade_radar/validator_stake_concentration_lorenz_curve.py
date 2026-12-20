"""Lorenz curve of validator stake shares across a subnet (stdlib only).

Validators are injected exactly as for
:func:`~subnet_upgrade_radar.validator_stake_gini_calculator.calculateValidatorStakeGini`:
an iterable of mappings, each with a unique non-empty string ``hotkey`` and a
finite non-negative ``stake`` (``int``, ``float``, ``Decimal`` or decimal
``str``; ``bool`` is rejected).

:func:`buildStakeLorenzCurve` returns a :class:`StakeLorenzReport` with:

* ``validator_count`` / ``total_stake`` -- size and total stake of the subnet;
* ``curve`` -- the Lorenz curve as :class:`LorenzPoint` vertices, starting at
  ``(0, 0)`` and adding validators from smallest to largest stake, so the last
  point is ``(1, 1)``.  With zero total stake the curve is the line of equality;
* ``gini`` -- ``1 - 2 * (area under the curve)``, in ``[0, 1)``;
* ``normalized_gini`` -- ``gini`` scaled by ``n / (n - 1)`` so that one
  validator holding everything scores ``1`` regardless of subnet size
  (``0`` for fewer than two validators);
* ``top_k_shares`` -- fraction of total stake held by the ``k`` largest
  validators for each ``k`` in :data:`TOP_K`.

Everything is computed exactly with :class:`fractions.Fraction` and only
rounded to :data:`RATIO_DECIMALS` places for the report, so equal inputs always
give equal reports regardless of input order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from .validator_stake_gini_calculator import _normalize

__all__ = [
    "RATIO_DECIMALS",
    "TOP_K",
    "LorenzPoint",
    "StakeLorenzReport",
    "buildStakeLorenzCurve",
]

RATIO_DECIMALS = 6
"""Decimal places kept on every reported ratio."""

TOP_K = (1, 3, 5, 10)
"""Validator counts for which the top-k stake share is reported."""


@dataclass(frozen=True)
class LorenzPoint:
    """Cumulative share of validators (x) against cumulative share of stake (y)."""

    population_share: float
    stake_share: float


@dataclass(frozen=True)
class StakeLorenzReport:
    """Deterministic Lorenz curve and concentration summary for one subnet."""

    validator_count: int
    total_stake: float
    curve: tuple[LorenzPoint, ...]
    gini: float
    normalized_gini: float
    top_k_shares: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _ratio(value: Fraction) -> float:
    return round(float(value), RATIO_DECIMALS)


def _lorenz(ascending: list[Fraction], total: Fraction) -> list[tuple[Fraction, Fraction]]:
    """Return exact Lorenz vertices for stakes sorted in ascending order."""
    count = len(ascending)
    points = [(Fraction(0), Fraction(0))]
    held = Fraction(0)
    for rank, stake in enumerate(ascending, 1):
        held += stake
        share = held / total if total else Fraction(rank, count)
        points.append((Fraction(rank, count), share))
    return points


def _gini(points: list[tuple[Fraction, Fraction]]) -> Fraction:
    """Return ``1 - 2 * area`` under the curve, integrated with the trapezoid rule."""
    area = sum(
        (x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(points, points[1:])
    )
    return 1 - 2 * Fraction(area) if len(points) > 1 else Fraction(0)


def buildStakeLorenzCurve(validators: Iterable[Mapping[str, Any]]) -> StakeLorenzReport:
    """Build the stake Lorenz curve, Gini coefficients and top-k shares of a subnet.

    Raises ``TypeError`` for non-iterable input, non-mapping records or badly
    typed stakes, and ``ValueError`` for missing fields, empty or duplicate
    hotkeys, and negative, NaN, infinite or unparsable stakes.
    """
    stakes = _normalize(validators)
    count = len(stakes)
    total = sum(stakes.values(), Fraction(0))
    ascending = sorted(stakes.values())
    points = _lorenz(ascending, total)
    gini = _gini(points)
    normalized = gini * count / (count - 1) if count > 1 else Fraction(0)
    descending = ascending[::-1]
    top_k_shares = {
        k: _ratio(sum(descending[:k], Fraction(0)) / total) if total else 0.0 for k in TOP_K
    }
    return StakeLorenzReport(
        validator_count=count,
        total_stake=float(total),
        curve=tuple(LorenzPoint(_ratio(x), _ratio(y)) for x, y in points),
        gini=_ratio(gini),
        normalized_gini=_ratio(normalized),
        top_k_shares=top_k_shares,
    )
