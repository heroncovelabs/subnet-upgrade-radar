"""Exact fee estimation for runtime-upgrade transactions on Bittensor Finney.

An upgrade transaction pays a base fee plus a per-weight-unit fee, then scales
the total by a caller-supplied multiplier (for example a priority or safety
factor). All arithmetic is exact: the unscaled fee is a Python integer, the
multiplier is a :class:`~decimal.Decimal` applied through its integer ratio, and
the final fee is the floor of that product, so no float or Decimal context
rounding can creep in.

Validation follows :mod:`subnet_upgrade_radar.emission_math`:

* ``weight_units``, ``base_fee_rao`` and ``per_weight_rao`` must be plain
  non-negative ``int`` values. ``bool`` and non-``int`` values raise
  ``TypeError``; negative values raise ``ValueError``.
* ``multiplier`` accepts finite non-negative ``Decimal``, ``int``, ``float`` or
  ``str`` values. ``Decimal`` instances are used directly; ``int``, ``float``
  and ``str`` values are converted with ``Decimal(str(value))`` so binary
  floats are never embedded in the arithmetic. ``bool`` and unsupported types
  raise ``TypeError``; malformed strings, NaN, infinity and negative values
  raise ``ValueError``.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

RAO_PER_TAO = 10**9

__all__ = ["estimate_upgrade_tx_fees"]

_DEFAULT_MULTIPLIER = Decimal(1)
_ZERO = Decimal(0)


def _require_int(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` if it is a plain int (not bool) >= ``minimum``, else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_multiplier(value: Any, name: str = "multiplier") -> Decimal:
    """Return ``value`` as a finite, non-negative ``Decimal``.

    ``Decimal`` values are used directly. ``int``, ``float`` and ``str`` values
    are converted via ``Decimal(str(value))``; ``bool`` and any other type raise
    ``TypeError``. Malformed strings, NaN, infinity and negative values raise
    ``ValueError``.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a Decimal, int, float or str, got bool")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, float, str)):
        try:
            result = Decimal(str(value))
        except (InvalidOperation, ValueError):
            raise ValueError(f"{name} is not a valid decimal number: {value!r}") from None
    else:
        raise TypeError(
            f"{name} must be a Decimal, int, float or str, got {type(value).__name__}"
        )
    if not result.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return result


def _rao_to_tao(rao: int) -> Decimal:
    """Convert a non-negative integer rao amount to TAO with exactly 9 decimals.

    Built from a string so huge amounts never pass through Decimal arithmetic
    and cannot be rounded by the active context precision.
    """
    whole, fraction = divmod(rao, RAO_PER_TAO)
    return Decimal(f"{whole}.{fraction:09d}")


def estimate_upgrade_tx_fees(
    weight_units: int,
    *,
    base_fee_rao: int,
    per_weight_rao: int,
    multiplier: Decimal | int | float | str = _DEFAULT_MULTIPLIER,
) -> dict:
    """Estimate the fee for an upgrade transaction of ``weight_units`` units.

    ``unscaled = base_fee_rao + per_weight_rao * weight_units`` is computed in
    exact integer arithmetic, then ``fee_rao = floor(unscaled * multiplier)``.
    The multiplier is applied via :meth:`Decimal.as_integer_ratio` and integer
    floor division, so huge unscaled values and fractional multipliers stay
    exact and independent of the active Decimal context.

    Returns ``{'fee_rao': int, 'fee_tao': Decimal}`` with ``fee_tao`` equal to
    ``fee_rao`` expressed in TAO with exactly nine decimal places.
    """
    _require_int(weight_units, "weight_units", 0)
    _require_int(base_fee_rao, "base_fee_rao", 0)
    _require_int(per_weight_rao, "per_weight_rao", 0)
    scale = _require_multiplier(multiplier)

    unscaled = base_fee_rao + per_weight_rao * weight_units
    numerator, denominator = scale.as_integer_ratio()
    fee_rao = (unscaled * numerator) // denominator
    return {"fee_rao": fee_rao, "fee_tao": _rao_to_tao(fee_rao)}