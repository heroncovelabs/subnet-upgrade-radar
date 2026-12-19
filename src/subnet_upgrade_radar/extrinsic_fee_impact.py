"""Operational fee impact of Subtensor runtime weight/fee parameter changes.

A runtime upgrade can change the dispatch weight or the fee schedule of the
extrinsics that validators and miners submit routinely. This module compares
the cost of a steady call volume under the old and the new parameters over a
30-day window of 12-second blocks.

Parameters are given per extrinsic as a mapping with three plain non-negative
``int`` values::

    {"set_weights": {"base_fee_rao": 125_000, "weight": 2_000_000_000,
                     "fee_per_weight_rao": 1}, ...}

and the fee of one call is ``base_fee_rao + weight * fee_per_weight_rao`` rao.
``set_weights``, ``commit_weights`` and ``reveal_weights`` are validator
operations; ``register`` is a miner operation. Entries for other extrinsics in
the parameter mappings are ignored.

``daily_calls`` maps tracked extrinsic names to plain non-negative ``int``
call counts per day; omitted extrinsics are assumed never to be called, and
only the parameters of called extrinsics are required. All fee arithmetic is
exact integer rao; TAO amounts and percentages are :class:`~decimal.Decimal`
values computed independently of the active Decimal context.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping

__all__ = ["FeeImpactEstimate", "estimate_runtime_fee_impact"]

RAO_PER_TAO = 10**9
BLOCK_TIME_SECONDS = 12
BLOCKS_PER_DAY = 24 * 60 * 60 // BLOCK_TIME_SECONDS
WINDOW_DAYS = 30
WINDOW_BLOCKS = WINDOW_DAYS * BLOCKS_PER_DAY

VALIDATOR_EXTRINSICS = ("set_weights", "commit_weights", "reveal_weights")
MINER_EXTRINSICS = ("register",)
TRACKED_EXTRINSICS = VALIDATOR_EXTRINSICS + MINER_EXTRINSICS
PARAM_KEYS = ("base_fee_rao", "weight", "fee_per_weight_rao")


def _require_int(value: Any, name: str) -> int:
    """Return ``value`` if it is a plain non-negative int (not bool), else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _require_mapping(value: Any, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _rao_to_tao(rao: int) -> Decimal:
    """Convert a signed integer rao amount to TAO with exactly 9 decimals."""
    sign = "-" if rao < 0 else ""
    whole, fraction = divmod(abs(rao), RAO_PER_TAO)
    return Decimal(f"{sign}{whole}.{fraction:09d}")


def _percent_change(old_rao: int, new_rao: int) -> Decimal | None:
    """Return the relative change in percent rounded to 0.01, or None if old is 0."""
    if old_rao == 0:
        return None
    # Hundredths of a percent, rounded half-to-even in exact integer arithmetic.
    hundredths, remainder = divmod((new_rao - old_rao) * 10_000, old_rao)
    if 2 * remainder > old_rao or (2 * remainder == old_rao and hundredths % 2):
        hundredths += 1
    sign, digits, _ = Decimal(hundredths).as_tuple()
    return Decimal((sign, digits, -2))


def _call_fee_rao(params: Mapping, label: str, extrinsic: str) -> int:
    """Return the per-call fee of ``extrinsic`` from a runtime parameter mapping."""
    if extrinsic not in params:
        raise ValueError(f"{label} has no parameters for {extrinsic}")
    entry = _require_mapping(params[extrinsic], f"{label}[{extrinsic!r}]")
    values = {}
    for key in PARAM_KEYS:
        if key not in entry:
            raise ValueError(f"{label}[{extrinsic!r}] is missing {key}")
        values[key] = _require_int(entry[key], f"{label}[{extrinsic!r}][{key!r}]")
    return values["base_fee_rao"] + values["weight"] * values["fee_per_weight_rao"]


@dataclass(frozen=True)
class FeeImpactEstimate:
    """Fee cost of a daily call volume under old and new runtime parameters.

    Attributes:
        window_days: Length of the estimation window in days.
        window_blocks: Number of blocks in the window.
        window_calls: Calls per window for each called extrinsic.
        old_call_fee_rao: Per-call fee under the old parameters.
        new_call_fee_rao: Per-call fee under the new parameters.
        validator_old_rao: Validator spend over the window, old parameters.
        validator_new_rao: Validator spend over the window, new parameters.
        miner_old_rao: Miner spend over the window, old parameters.
        miner_new_rao: Miner spend over the window, new parameters.
    """

    window_days: int
    window_blocks: int
    window_calls: Mapping[str, int]
    old_call_fee_rao: Mapping[str, int]
    new_call_fee_rao: Mapping[str, int]
    validator_old_rao: int
    validator_new_rao: int
    miner_old_rao: int
    miner_new_rao: int

    @property
    def validator_delta_rao(self) -> int:
        return self.validator_new_rao - self.validator_old_rao

    @property
    def miner_delta_rao(self) -> int:
        return self.miner_new_rao - self.miner_old_rao

    @property
    def total_delta_rao(self) -> int:
        return self.validator_delta_rao + self.miner_delta_rao

    @property
    def validator_delta_tao(self) -> Decimal:
        return _rao_to_tao(self.validator_delta_rao)

    @property
    def miner_delta_tao(self) -> Decimal:
        return _rao_to_tao(self.miner_delta_rao)

    @property
    def total_delta_tao(self) -> Decimal:
        return _rao_to_tao(self.total_delta_rao)

    @property
    def validator_change_pct(self) -> Decimal | None:
        """Relative validator spend change in percent, or None if old spend is 0."""
        return _percent_change(self.validator_old_rao, self.validator_new_rao)

    @property
    def miner_change_pct(self) -> Decimal | None:
        """Relative miner spend change in percent, or None if old spend is 0."""
        return _percent_change(self.miner_old_rao, self.miner_new_rao)


def estimate_runtime_fee_impact(
    old_params: Mapping[str, Mapping[str, int]],
    new_params: Mapping[str, Mapping[str, int]],
    *,
    daily_calls: Mapping[str, int],
) -> FeeImpactEstimate:
    """Estimate validator and miner fee spend over a 30-day block window.

    Raises ``TypeError`` for non-mapping inputs or non-int counts/parameters,
    and ``ValueError`` for unknown extrinsics in ``daily_calls``, negative
    values, or missing parameters for an extrinsic that is called.
    """
    _require_mapping(old_params, "old_params")
    _require_mapping(new_params, "new_params")
    _require_mapping(daily_calls, "daily_calls")
    unknown = sorted(str(name) for name in daily_calls if name not in TRACKED_EXTRINSICS)
    if unknown:
        raise ValueError(f"daily_calls has untracked extrinsics: {', '.join(unknown)}")

    window_calls: dict[str, int] = {}
    old_fees: dict[str, int] = {}
    new_fees: dict[str, int] = {}
    for extrinsic in TRACKED_EXTRINSICS:
        calls = _require_int(daily_calls.get(extrinsic, 0), f"daily_calls[{extrinsic!r}]")
        if calls == 0:
            continue
        window_calls[extrinsic] = calls * WINDOW_DAYS
        old_fees[extrinsic] = _call_fee_rao(old_params, "old_params", extrinsic)
        new_fees[extrinsic] = _call_fee_rao(new_params, "new_params", extrinsic)

    def spend(fees: Mapping[str, int], extrinsics: tuple[str, ...]) -> int:
        return sum(fees[name] * window_calls[name] for name in extrinsics if name in fees)

    return FeeImpactEstimate(
        window_days=WINDOW_DAYS,
        window_blocks=WINDOW_BLOCKS,
        window_calls=window_calls,
        old_call_fee_rao=old_fees,
        new_call_fee_rao=new_fees,
        validator_old_rao=spend(old_fees, VALIDATOR_EXTRINSICS),
        validator_new_rao=spend(new_fees, VALIDATOR_EXTRINSICS),
        miner_old_rao=spend(old_fees, MINER_EXTRINSICS),
        miner_new_rao=spend(new_fees, MINER_EXTRINSICS),
    )
