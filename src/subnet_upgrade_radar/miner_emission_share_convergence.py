"""Miner emission-share convergence monitor (stdlib only).

Compares, per miner UID, the share of an epoch's alpha emission each UID
actually received (the *realized* share) against the share its earned
consensus weight entitles it to (the *target* share).  Both inputs are
injected as mappings of ``uid -> amount`` with finite non-negative numbers
(``int``, ``float``, ``Decimal`` or ``Fraction``; ``bool`` is rejected).
Amounts are normalized by their totals, so raw alpha (or rao) amounts and raw
weights work as well as fractions.  A UID missing from one mapping counts as
zero on that side.

:func:`assess_epoch_convergence` returns an :class:`EpochConvergence` with one
:class:`UidShareGap` per UID (sorted by UID) plus:

* ``total_variation`` -- half the sum of absolute share gaps, in ``[0, 1]``:
  the fraction of epoch emission that went to the "wrong" UIDs;
* ``max_abs_gap`` / ``worst_uid`` -- the largest single-UID gap and its UID
  (lowest UID wins ties);
* ``converged`` -- ``True`` when every UID's gap is within ``tolerance``.

:func:`assess_convergence_trend` takes epochs in chronological order and
classifies the trend of ``total_variation`` from first to last epoch as
``"converging"``, ``"diverging"`` or ``"stable"``.

All arithmetic is exact with :class:`fractions.Fraction`; values are only
rounded for the report, so equal inputs always give equal results.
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
    "DEFAULT_TOLERANCE",
    "RATIO_DECIMALS",
    "ConvergenceTrend",
    "EpochConvergence",
    "UidShareGap",
    "assess_convergence_trend",
    "assess_epoch_convergence",
]

RATIO_DECIMALS = 6
"""Decimal places kept on reported shares and gaps."""

DEFAULT_TOLERANCE = Fraction(1, 100)
"""Default absolute share gap (one percentage point) still deemed converged."""


@dataclass(frozen=True)
class UidShareGap:
    """Realized versus target emission share of one UID."""

    uid: int
    realized_share: float
    target_share: float
    gap: float
    status: str
    """``"over"``, ``"under"`` or ``"within"`` the tolerance band."""


@dataclass(frozen=True)
class EpochConvergence:
    """Deterministic per-epoch convergence summary."""

    uid_count: int
    gaps: tuple[UidShareGap, ...]
    total_variation: float
    max_abs_gap: float
    worst_uid: int
    converged: bool


@dataclass(frozen=True)
class ConvergenceTrend:
    """Direction of total variation across consecutive epochs."""

    epoch_count: int
    total_variations: tuple[float, ...]
    change: float
    direction: str
    """``"converging"``, ``"diverging"`` or ``"stable"``."""
    converged_now: bool


def _amount(value: Any, label: str) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Rational)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    amount = Fraction(value)
    if amount < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return amount


def _tolerance(value: Any) -> Fraction:
    tolerance = _amount(value, "tolerance")
    if tolerance > 1:
        raise ValueError(f"tolerance must be at most 1, got {value!r}")
    return tolerance


def _shares(amounts: Any, name: str) -> dict[int, Fraction]:
    """Validate a ``uid -> amount`` mapping and normalize it to shares."""
    if not isinstance(amounts, Mapping):
        raise TypeError(f"{name} must be a mapping of uid to amount")
    values: dict[int, Fraction] = {}
    for uid, value in amounts.items():
        if isinstance(uid, bool) or not isinstance(uid, int):
            raise TypeError(f"{name} uid must be an int, got {type(uid).__name__}")
        if uid < 0:
            raise ValueError(f"{name} uid must be non-negative, got {uid}")
        values[uid] = _amount(value, f"{name}[{uid}]")
    if not values:
        raise ValueError(f"{name} must not be empty")
    total = sum(values.values(), Fraction(0))
    if total == 0:
        raise ValueError(f"{name} must not all be zero")
    return {uid: value / total for uid, value in values.items()}


def _report(value: Fraction) -> float:
    return round(float(value), RATIO_DECIMALS)


def _status(gap: Fraction, tolerance: Fraction) -> str:
    if gap > tolerance:
        return "over"
    if gap < -tolerance:
        return "under"
    return "within"


def assess_epoch_convergence(
    realized_alpha: Mapping[int, Any],
    target_weights: Mapping[int, Any],
    tolerance: Any = DEFAULT_TOLERANCE,
) -> EpochConvergence:
    """Compare realized epoch alpha shares with target earned-weight shares.

    ``tolerance`` is the absolute share gap (``0..1``) still deemed converged.

    Raises ``TypeError`` for a non-mapping input, a non-int UID or a
    non-numeric amount, and ``ValueError`` for an empty or all-zero mapping, a
    negative UID, a negative or non-finite amount, or a tolerance outside
    ``[0, 1]``.
    """
    limit = _tolerance(tolerance)
    realized = _shares(realized_alpha, "realized_alpha")
    target = _shares(target_weights, "target_weights")

    exact_gaps: list[tuple[int, Fraction]] = []
    gaps: list[UidShareGap] = []
    for uid in sorted(realized.keys() | target.keys()):
        realized_share = realized.get(uid, Fraction(0))
        target_share = target.get(uid, Fraction(0))
        gap = realized_share - target_share
        exact_gaps.append((uid, gap))
        gaps.append(
            UidShareGap(
                uid=uid,
                realized_share=_report(realized_share),
                target_share=_report(target_share),
                gap=_report(gap),
                status=_status(gap, limit),
            )
        )

    worst_uid, worst_gap = max(exact_gaps, key=lambda item: (abs(item[1]), -item[0]))
    total_variation = sum((abs(gap) for _, gap in exact_gaps), Fraction(0)) / 2
    return EpochConvergence(
        uid_count=len(gaps),
        gaps=tuple(gaps),
        total_variation=_report(total_variation),
        max_abs_gap=_report(abs(worst_gap)),
        worst_uid=worst_uid,
        converged=abs(worst_gap) <= limit,
    )


def assess_convergence_trend(
    epochs: Sequence[EpochConvergence],
    stable_band: Any = Fraction(1, 1000),
) -> ConvergenceTrend:
    """Classify how total variation moved from the first to the last epoch.

    ``epochs`` must be in chronological order.  A change in total variation
    whose magnitude is at most ``stable_band`` is reported as ``"stable"``.

    Raises ``TypeError`` for a non-sequence or a non-:class:`EpochConvergence`
    item, and ``ValueError`` for fewer than two epochs or a ``stable_band``
    outside ``[0, 1]``.
    """
    if isinstance(epochs, (str, bytes)) or not isinstance(epochs, Sequence):
        raise TypeError("epochs must be a sequence of EpochConvergence")
    for index, epoch in enumerate(epochs):
        if not isinstance(epoch, EpochConvergence):
            raise TypeError(
                f"epoch at index {index} must be an EpochConvergence, got {type(epoch).__name__}"
            )
    if len(epochs) < 2:
        raise ValueError("epochs must contain at least two entries")
    band = _amount(stable_band, "stable_band")
    if band > 1:
        raise ValueError(f"stable_band must be at most 1, got {stable_band!r}")

    variations = tuple(epoch.total_variation for epoch in epochs)
    change = Fraction(variations[-1]) - Fraction(variations[0])
    if change < -band:
        direction = "converging"
    elif change > band:
        direction = "diverging"
    else:
        direction = "stable"
    return ConvergenceTrend(
        epoch_count=len(epochs),
        total_variations=variations,
        change=_report(change),
        direction=direction,
        converged_now=epochs[-1].converged,
    )
