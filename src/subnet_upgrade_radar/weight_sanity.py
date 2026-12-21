"""Sanity-check subnet weight vectors and normalize them to u16 before submission.

Normalization is max-upscaled: the largest raw weight becomes 65535 and every
other weight is scaled proportionally, rounding half up. Arithmetic is exact
(``fractions.Fraction``), so equal inputs always give identical vectors.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Rational, Real
from typing import Any

U16_MAX = 65535


@dataclass(frozen=True)
class WeightCheckResult:
    """Outcome of a weight check.

    When ``ok`` is true, ``uids`` (ascending) and ``weights`` are parallel tuples
    of u16 values and ``errors`` is empty. Otherwise both vectors are empty and
    ``errors`` lists what was wrong.
    """

    ok: bool
    uids: tuple[int, ...] = ()
    weights: tuple[int, ...] = ()
    errors: tuple[str, ...] = ()


def _failure(errors: list[str]) -> WeightCheckResult:
    return WeightCheckResult(ok=False, errors=tuple(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _as_list(values: Any, label: str, errors: list[str]) -> list[Any]:
    """Materialize a vector, rejecting scalars, text, mappings and unordered sets."""
    if isinstance(values, Iterable) and not isinstance(values, (str, bytes, bytearray, Mapping, set, frozenset)):
        return list(values)
    errors.append(f"{label} must be an ordered iterable, got {type(values).__name__}")
    return []


def _check_uids(uids: list[Any], errors: list[str]) -> list[int]:
    checked: list[int] = []
    seen: set[int] = set()
    for index, uid in enumerate(uids):
        if not _is_int(uid):
            errors.append(f"uid at index {index} must be an integer, got {type(uid).__name__}")
        elif not 0 <= uid <= U16_MAX:
            errors.append(f"uid at index {index} is outside the u16 range 0..{U16_MAX}")
        elif int(uid) in seen:
            errors.append(f"duplicate uid {int(uid)} at index {index}")
        else:
            seen.add(int(uid))
            checked.append(int(uid))
    return checked


def _check_weights(raw_weights: list[Any], errors: list[str]) -> list[Fraction]:
    checked: list[Fraction] = []
    for index, value in enumerate(raw_weights):
        if isinstance(value, bool) or not isinstance(value, Real):
            errors.append(f"weight at index {index} must be a real number, got {type(value).__name__}")
            continue
        if isinstance(value, Rational):
            weight = Fraction(int(value.numerator), int(value.denominator))
        else:
            number = float(value)
            if not math.isfinite(number):
                errors.append(f"weight at index {index} must be finite, not NaN or Inf")
                continue
            weight = Fraction(number)
        if weight < 0:
            errors.append(f"weight at index {index} is negative")
        else:
            checked.append(weight)
    return checked


def validate_and_normalize_u16_weights(
    uids: Iterable[int],
    raw_weights: Iterable[int | float | Fraction],
    *,
    max_weight_limit: int = U16_MAX,
    min_allowed_weights: int = 1,
) -> WeightCheckResult:
    """Validate ``uids``/``raw_weights`` and return the normalized u16 vectors.

    ``max_weight_limit`` is a u16 fraction of the total: the largest emitted
    weight divided by the sum of emitted weights may not exceed
    ``max_weight_limit / 65535``. Offending vectors are rejected, not clipped.
    ``min_allowed_weights`` is the minimum number of non-zero emitted weights.
    Weights that are zero, or round to zero, are dropped along with their uid.

    Invalid input never raises; it is reported in ``WeightCheckResult.errors``.
    """
    errors: list[str] = []
    if not _is_int(max_weight_limit) or not 0 < max_weight_limit <= U16_MAX:
        errors.append(f"max_weight_limit must be an integer in 1..{U16_MAX}")
    if not _is_int(min_allowed_weights) or min_allowed_weights < 0:
        errors.append("min_allowed_weights must be a non-negative integer")

    uid_values = _as_list(uids, "uids", errors)
    weight_values = _as_list(raw_weights, "raw_weights", errors)
    if errors:
        return _failure(errors)
    if len(uid_values) != len(weight_values):
        errors.append(f"length mismatch: {len(uid_values)} uids but {len(weight_values)} weights")

    checked_uids = _check_uids(uid_values, errors)
    checked_weights = _check_weights(weight_values, errors)
    if errors:
        return _failure(errors)

    largest = max(checked_weights, default=Fraction(0))
    if largest == 0:
        return _failure(["weights are empty or sum to zero"])

    half = Fraction(1, 2)
    scaled = (math.floor(weight / largest * U16_MAX + half) for weight in checked_weights)
    emitted = sorted((uid, weight) for uid, weight in zip(checked_uids, scaled) if weight > 0)
    weights = tuple(weight for _, weight in emitted)

    if len(weights) < min_allowed_weights:
        errors.append(f"{len(weights)} non-zero weights, at least {int(min_allowed_weights)} required")
    if max(weights) * U16_MAX > int(max_weight_limit) * sum(weights):
        errors.append(f"largest weight share exceeds max_weight_limit {int(max_weight_limit)}/{U16_MAX}")
    if errors:
        return _failure(errors)

    return WeightCheckResult(ok=True, uids=tuple(uid for uid, _ in emitted), weights=weights)
