"""Estimate a per-subnet emission burn rate from epoch observations (stdlib only).

Observations are injected as an iterable of mappings, one per subnet epoch,
each with:

* ``netuid`` -- non-negative ``int`` subnet identifier;
* ``epoch`` -- non-negative ``int`` epoch number;
* ``burn`` -- finite non-negative amount burned during the epoch;
* ``emission`` -- finite non-negative amount emitted during the epoch.

Amounts may be ``int``, ``float``, ``Decimal`` or decimal ``str``; ``bool``
is rejected.  Each ``(netuid, epoch)`` pair may appear only once.

:func:`estimateSubnetBurnRates` returns one :class:`BurnRateEstimate` per
subnet, ordered by ascending ``netuid``:

* ``netuid`` -- the subnet identifier;
* ``epoch_count`` -- number of observed epochs;
* ``first_epoch`` / ``last_epoch`` -- smallest and largest observed epoch;
* ``total_burn`` / ``total_emission`` -- summed amounts, as floats;
* ``burn_rate`` -- ``total_burn / total_emission`` rounded to
  :data:`RATE_DECIMALS` places, or ``None`` when nothing was emitted and the
  rate is undefined;
* ``mean_burn_per_epoch`` -- ``total_burn / epoch_count`` rounded to
  :data:`RATE_DECIMALS` places.

The rate is emission-weighted (pooled totals rather than an average of
per-epoch ratios), so epochs with little emission cannot dominate it.  All
sums and divisions use exact :class:`fractions.Fraction` arithmetic, and the
result does not depend on the order of the observations.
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
    "RATE_DECIMALS",
    "BurnRateEstimate",
    "estimateSubnetBurnRates",
]

RATE_DECIMALS = 9
"""Decimal places kept on ``burn_rate`` and ``mean_burn_per_epoch``."""

_REQUIRED_KEYS = ("netuid", "epoch", "burn", "emission")


@dataclass(frozen=True)
class BurnRateEstimate:
    """Estimated emission burn rate of one subnet across its observed epochs."""

    netuid: int
    epoch_count: int
    first_epoch: int
    last_epoch: int
    total_burn: float
    total_emission: float
    burn_rate: float | None
    mean_burn_per_epoch: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _index(value: Any, field: str) -> int:
    """Return ``value`` as a non-negative int identifier."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return value


def _amount(value: Any, label: str) -> Fraction:
    """Return ``value`` as an exact non-negative Fraction."""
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


def _group(
    observations: Iterable[Mapping[str, Any]],
) -> dict[int, dict[int, tuple[Fraction, Fraction]]]:
    """Return ``{netuid: {epoch: (burn, emission)}}`` from validated observations."""
    if isinstance(observations, (str, bytes, Mapping)) or not isinstance(observations, Iterable):
        raise TypeError("observations must be an iterable of observation mappings")
    grouped: dict[int, dict[int, tuple[Fraction, Fraction]]] = {}
    for record in observations:
        if not isinstance(record, Mapping):
            raise TypeError(f"each observation must be a mapping, got {type(record).__name__}")
        missing = [key for key in _REQUIRED_KEYS if key not in record]
        if missing:
            raise ValueError(f"observation is missing key(s): {', '.join(missing)}")
        netuid = _index(record["netuid"], "observation netuid")
        epoch = _index(record["epoch"], "observation epoch")
        epochs = grouped.setdefault(netuid, {})
        if epoch in epochs:
            raise ValueError(f"duplicate observation for subnet {netuid} epoch {epoch}")
        label = f"subnet {netuid} epoch {epoch}"
        epochs[epoch] = (
            _amount(record["burn"], f"burn of {label}"),
            _amount(record["emission"], f"emission of {label}"),
        )
    return grouped


def _estimate(netuid: int, epochs: dict[int, tuple[Fraction, Fraction]]) -> BurnRateEstimate:
    """Build the :class:`BurnRateEstimate` of one subnet."""
    total_burn = sum((burn for burn, _ in epochs.values()), Fraction(0))
    total_emission = sum((emission for _, emission in epochs.values()), Fraction(0))
    burn_rate = total_burn / total_emission if total_emission else None
    return BurnRateEstimate(
        netuid=netuid,
        epoch_count=len(epochs),
        first_epoch=min(epochs),
        last_epoch=max(epochs),
        total_burn=float(total_burn),
        total_emission=float(total_emission),
        burn_rate=None if burn_rate is None else round(float(burn_rate), RATE_DECIMALS),
        mean_burn_per_epoch=round(float(total_burn / len(epochs)), RATE_DECIMALS),
    )


def estimateSubnetBurnRates(
    observations: Iterable[Mapping[str, Any]],
) -> list[BurnRateEstimate]:
    """Estimate one emission burn rate per subnet, ordered by ascending netuid.

    Raises ``TypeError`` for non-iterable input, non-mapping observations and
    badly typed netuids, epochs or amounts, and ``ValueError`` for missing
    keys, negative netuids or epochs, duplicate ``(netuid, epoch)`` pairs and
    negative, NaN, infinite or unparsable amounts.
    """
    grouped = _group(observations)
    return [_estimate(netuid, grouped[netuid]) for netuid in sorted(grouped)]
