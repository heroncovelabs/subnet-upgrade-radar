"""Gini coefficient of validator stake across a subnet (stdlib only).

Validators are injected as an iterable of mappings, each with a non-empty
string ``hotkey`` and a finite non-negative ``stake`` (``int``, ``float``,
``Decimal`` or decimal ``str``; ``bool`` is rejected).  Hotkeys must be
unique.

:func:`calculateValidatorStakeGini` returns a :class:`StakeGiniReport` with:

* ``validator_count`` -- number of validators supplied;
* ``total_stake`` -- sum of all stake;
* ``gini`` -- Gini coefficient in ``[0, 1)``: ``0`` means stake is spread
  perfectly evenly, values near ``1`` mean one validator holds nearly all of
  it.  An empty subnet or one with zero total stake has a Gini of ``0``;
* ``top_hotkey`` / ``top_share`` -- the largest validator (ties broken by
  hotkey) and its fraction of total stake;
* ``nakamoto_coefficient`` -- the fewest validators that together hold more
  than half of all stake;
* ``concentration`` -- ``"low"``, ``"moderate"``, ``"high"`` or ``"severe"``
  according to :data:`CONCENTRATION_BANDS`.

The Gini coefficient is computed exactly with :class:`fractions.Fraction` and
only rounded to :data:`RATIO_DECIMALS` places for the report, so equal inputs
always give equal reports regardless of input order.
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
    "CONCENTRATION_BANDS",
    "RATIO_DECIMALS",
    "StakeGiniReport",
    "calculateValidatorStakeGini",
]

RATIO_DECIMALS = 6
"""Decimal places kept on reported ratios (``gini`` and ``top_share``)."""

CONCENTRATION_BANDS = (
    (Fraction(3, 10), "low"),
    (Fraction(1, 2), "moderate"),
    (Fraction(7, 10), "high"),
)
"""Upper (exclusive) Gini bound of each band; anything above is ``"severe"``."""


@dataclass(frozen=True)
class StakeGiniReport:
    """Deterministic stake concentration summary for one subnet."""

    validator_count: int
    total_stake: float
    gini: float
    top_hotkey: str | None
    top_share: float
    nakamoto_coefficient: int
    concentration: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _stake(value: Any, hotkey: str) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"stake of {hotkey!r} must be an int, float, Decimal or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"stake of {hotkey!r} is not a number: {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"stake of {hotkey!r} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"stake of {hotkey!r} must be finite, got {value!r}")
    stake = Fraction(value)
    if stake < 0:
        raise ValueError(f"stake of {hotkey!r} must be non-negative, got {value!r}")
    return stake


def _normalize(validators: Iterable[Mapping[str, Any]]) -> dict[str, Fraction]:
    """Return ``{hotkey: stake}`` from validated validator records."""
    if isinstance(validators, (str, bytes, Mapping)) or not isinstance(validators, Iterable):
        raise TypeError("validators must be an iterable of validator mappings")
    stakes: dict[str, Fraction] = {}
    for record in validators:
        if not isinstance(record, Mapping):
            raise TypeError(f"each validator must be a mapping, got {type(record).__name__}")
        if "hotkey" not in record or "stake" not in record:
            raise ValueError("each validator needs 'hotkey' and 'stake'")
        hotkey = record["hotkey"]
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ValueError(f"validator hotkey must be a non-empty string, got {hotkey!r}")
        if hotkey in stakes:
            raise ValueError(f"duplicate validator hotkey {hotkey!r}")
        stakes[hotkey] = _stake(record["stake"], hotkey)
    return stakes


def _gini(ascending: list[Fraction], total: Fraction) -> Fraction:
    """Return the exact Gini coefficient of stakes sorted in ascending order."""
    count = len(ascending)
    weighted = sum((2 * rank - count - 1) * stake for rank, stake in enumerate(ascending, 1))
    return Fraction(weighted) / (count * total)


def _nakamoto(descending: list[Fraction], total: Fraction) -> int:
    """Return the fewest validators whose combined stake exceeds half the total."""
    held = Fraction(0)
    for count, stake in enumerate(descending, 1):
        held += stake
        if held * 2 > total:
            return count
    return 0


def _band(gini: Fraction) -> str:
    for bound, name in CONCENTRATION_BANDS:
        if gini < bound:
            return name
    return "severe"


def _ratio(value: Fraction) -> float:
    return round(float(value), RATIO_DECIMALS)


def calculateValidatorStakeGini(validators: Iterable[Mapping[str, Any]]) -> StakeGiniReport:
    """Compute the stake Gini coefficient and concentration summary of a subnet.

    Raises ``TypeError`` for non-iterable input, non-mapping records or badly
    typed stakes, and ``ValueError`` for missing fields, empty or duplicate
    hotkeys, and negative, NaN, infinite or unparsable stakes.
    """
    stakes = _normalize(validators)
    total = sum(stakes.values(), Fraction(0))
    if total == 0:
        return StakeGiniReport(
            validator_count=len(stakes),
            total_stake=0.0,
            gini=0.0,
            top_hotkey=None,
            top_share=0.0,
            nakamoto_coefficient=0,
            concentration="low",
        )
    ranked = sorted(stakes.items(), key=lambda item: (-item[1], item[0]))
    descending = [stake for _, stake in ranked]
    gini = _gini(descending[::-1], total)
    top_hotkey, top_stake = ranked[0]
    return StakeGiniReport(
        validator_count=len(stakes),
        total_stake=float(total),
        gini=_ratio(gini),
        top_hotkey=top_hotkey,
        top_share=_ratio(top_stake / total),
        nakamoto_coefficient=_nakamoto(descending, total),
        concentration=_band(gini),
    )
