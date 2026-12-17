"""Exact integer math for Bittensor Finney subnet emission weight slots.

Emission weights arrive either as legacy ``Vec<u16>`` vectors scaled to
``U16_MAX`` (65535) or as ``Vec<u64>`` vectors scaled to ``U64_MAX``. All
arithmetic here uses Python integers, ``Fraction`` and exactly constructed
``Decimal`` values, so results never drift the way float division does.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any, Sequence

U16_MAX = 2**16 - 1
U64_MAX = 2**64 - 1
RAO_PER_ALPHA = 10**9
SLOT_COUNTS = (5, 6)
DEFAULT_EPOCHS_PER_DAY = 20


def _require_int(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` if it is a plain int (not bool) >= ``minimum``, else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _validate_weights(weights: Any) -> tuple[int, ...]:
    """Check that ``weights`` is a 5- or 6-slot vector of u64-range integers."""
    if isinstance(weights, (str, bytes, bytearray)) or not isinstance(weights, Sequence):
        raise TypeError(f"weights must be a sequence of ints, got {type(weights).__name__}")
    if len(weights) not in SLOT_COUNTS:
        raise ValueError(f"weights must have 5 or 6 slots, got {len(weights)}")
    values = tuple(_require_int(weight, f"weights[{index}]", 0) for index, weight in enumerate(weights))
    if sum(values) > U64_MAX:
        raise ValueError("weights must sum to at most U64_MAX")
    return values


def _weight_scale(values: Sequence[int]) -> int:
    """Infer the fixed-point denominator: U16_MAX if the vector fits u16 totals, else U64_MAX."""
    return U16_MAX if sum(values) <= U16_MAX else U64_MAX


def _rao_to_alpha(rao: int) -> Decimal:
    """Convert a non-negative rao amount to alpha exactly, independent of Decimal context."""
    whole, fraction = divmod(rao, RAO_PER_ALPHA)
    return Decimal(f"{whole}.{fraction:09d}")


def normalize_emission_weights(weights: Sequence[int]) -> tuple[Fraction, ...]:
    """Return each slot's exact share of emission as a ``Fraction``.

    ``weights`` must hold 5 or 6 non-negative integers. Vectors whose total fits
    in ``U16_MAX`` are treated as u16 fixed-point (divided by 65535); larger
    vectors are treated as u64 fixed-point (divided by ``U64_MAX``). Shares sum
    to at most 1; any shortfall is emission the vector leaves unallocated.

    Raises ``TypeError`` for non-sequence or non-int input and ``ValueError``
    for a wrong slot count, negative values, or totals beyond ``U64_MAX``.
    """
    values = _validate_weights(weights)
    scale = _weight_scale(values)
    return tuple(Fraction(value, scale) for value in values)


def compute_epoch_slot_rao(alpha_out_rao: int, tempo: int, weights: Sequence[int]) -> tuple[int, ...]:
    """Return the rao each slot receives over one epoch of ``tempo`` blocks.

    ``alpha_out_rao`` is the per-block alpha emission in rao. Each slot gets
    ``floor(alpha_out_rao * tempo * weight / scale)`` rao, mirroring the
    chain's integer truncation, so slot totals never exceed the epoch emission.
    """
    _require_int(alpha_out_rao, "alpha_out_rao", 0)
    _require_int(tempo, "tempo", 1)
    values = _validate_weights(weights)
    scale = _weight_scale(values)
    epoch_rao = alpha_out_rao * tempo
    return tuple(epoch_rao * value // scale for value in values)


def compute_daily_alpha(
    alpha_out_rao: int,
    tempo: int,
    weights: Sequence[int],
    epochs_per_day: int = DEFAULT_EPOCHS_PER_DAY,
) -> tuple[Decimal, ...]:
    """Return each slot's daily emission in alpha as exact ``Decimal`` values.

    The per-epoch slot rao from :func:`compute_epoch_slot_rao` is multiplied by
    ``epochs_per_day`` (20 on Finney: 7200 blocks / tempo 360) and converted to
    alpha with exactly nine decimal places.
    """
    _require_int(epochs_per_day, "epochs_per_day", 0)
    slot_rao = compute_epoch_slot_rao(alpha_out_rao, tempo, weights)
    return tuple(_rao_to_alpha(rao * epochs_per_day) for rao in slot_rao)


def detect_legacy_u16_bug(weights: Sequence[int]) -> bool:
    """Return True if dividing ``weights`` by 65535 would be the legacy u16 bug.

    A u64-scaled vector totals more than ``U16_MAX``, so a caller still
    normalizing by 65535 would assign shares far above 100%. Returns False for
    genuine u16 vectors. Malformed input raises like
    :func:`normalize_emission_weights`.
    """
    values = _validate_weights(weights)
    return _weight_scale(values) == U64_MAX
