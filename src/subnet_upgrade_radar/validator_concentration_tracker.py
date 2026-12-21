"""Validator stake concentration per subnet across epochs (stdlib, Decimal).

``epochs`` is an iterable of mappings ``{"epoch": int, "subnets": {netuid:
{hotkey: stake}}}``. A stake is a non-negative number (``int``, ``Decimal``,
``float`` or numeric ``str``) or a mapping with a ``stake`` key. Netuids may be
ints or digit strings.

:func:`track_validator_concentration` returns one :class:`ValidatorConcentration`
per (epoch, subnet), sorted by epoch then netuid, holding the top-1, top-5 and
top-10 stake shares (fractions in ``[0, 1]``) and a normalized Herfindahl index
(``0`` = perfectly even, ``1`` = a single validator holds everything). A record
is flagged as a breach when its top-1 share exceeds ``cap``.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

__all__ = ["ValidatorConcentration", "track_validator_concentration"]

_ZERO = Decimal(0)
_ONE = Decimal(1)


@dataclass(frozen=True)
class ValidatorConcentration:
    """Stake concentration of one subnet in one epoch.

    Attributes:
        epoch: Epoch identifier.
        netuid: Subnet id.
        validators: Number of validators with non-zero stake.
        total_stake: Sum of all validator stake.
        top1_share: Share of total stake held by the largest validator.
        top5_share: Share held by the five largest validators.
        top10_share: Share held by the ten largest validators.
        concentration_index: Normalized HHI in ``[0, 1]``.
        breach: True when ``top1_share`` exceeds the configured cap.
    """

    epoch: int
    netuid: int
    validators: int
    total_stake: Decimal
    top1_share: Decimal
    top5_share: Decimal
    top10_share: Decimal
    concentration_index: Decimal
    breach: bool


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal, str, float)):
        raise TypeError(f"{field} must be a number")
    try:
        number = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a number") from None
    if not number.is_finite() or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def _int(value: Any, field: str) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _stakes(netuid: int, validators: Any) -> list[Decimal]:
    if not isinstance(validators, Mapping):
        raise TypeError(f"subnet {netuid} validators must be a mapping")
    stakes = []
    for hotkey, entry in validators.items():
        if isinstance(entry, Mapping):
            entry = entry.get("stake")
        stakes.append(_decimal(entry, f"stake of {hotkey} on subnet {netuid}"))
    return sorted(stakes, reverse=True)


def _record(epoch: int, netuid: int, stakes: list[Decimal], cap: Decimal) -> ValidatorConcentration:
    total = sum(stakes, _ZERO)
    if total == 0:
        return ValidatorConcentration(epoch, netuid, 0, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, False)
    shares = [s / total for s in stakes if s > 0]

    def top(n: int) -> Decimal:
        return sum(shares[:n], _ZERO)

    count = len(shares)
    hhi = sum((s * s for s in shares), _ZERO)
    index = _ONE if count == 1 else (hhi - _ONE / count) / (_ONE - _ONE / count)
    index = min(_ONE, max(_ZERO, index))
    return ValidatorConcentration(
        epoch=epoch,
        netuid=netuid,
        validators=count,
        total_stake=total,
        top1_share=top(1),
        top5_share=top(5),
        top10_share=top(10),
        concentration_index=index,
        breach=top(1) > cap,
    )


def track_validator_concentration(
    epochs: Iterable[Mapping[str, Any]], *, cap: Any
) -> list[ValidatorConcentration]:
    """Measure stake concentration per subnet per epoch and flag cap breaches.

    ``cap`` is the maximum allowed top-1 share as a fraction in ``(0, 1]``.
    Results are sorted by epoch then netuid. Raises ``TypeError``/``ValueError``
    on malformed input, an invalid cap, or a duplicate (epoch, netuid).
    """
    cap_value = _decimal(cap, "cap")
    if cap_value == 0 or cap_value > 1:
        raise ValueError("cap must be in (0, 1]")
    results: dict[tuple[int, int], ValidatorConcentration] = {}
    for item in epochs:
        if not isinstance(item, Mapping):
            raise TypeError("epoch entry must be a mapping")
        epoch = _int(item.get("epoch"), "epoch")
        subnets = item.get("subnets", {})
        if not isinstance(subnets, Mapping):
            raise TypeError("epoch['subnets'] must be a mapping")
        for raw_netuid, validators in subnets.items():
            netuid = _int(raw_netuid, "netuid")
            if (epoch, netuid) in results:
                raise ValueError(f"duplicate epoch {epoch} subnet {netuid}")
            results[(epoch, netuid)] = _record(epoch, netuid, _stakes(netuid, validators), cap_value)
    return [results[key] for key in sorted(results)]
