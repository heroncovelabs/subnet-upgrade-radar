"""Deterministic daily alpha emission split simulation in exact integer rao.

Shares are integer basis points (10_000 == 100%), so no floating point is involved.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass, fields

BASIS_POINTS = 10_000
BLOCKS_PER_DAY = 7200


@dataclass(frozen=True)
class AllocationSchedule:
    """Emission shares in basis points; the six shares must sum to BASIS_POINTS."""

    burn_bps: int
    recycle_bps: int
    owner_bps: int
    validator_bps: int
    miner_bps: int
    gamma_bps: int


def _require_int(value: object, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def validate_schedule(schedule: AllocationSchedule) -> None:
    """Raise ValueError unless every share is a non-negative integer and they sum to 100%."""
    if not isinstance(schedule, AllocationSchedule):
        raise ValueError(f"schedule must be an AllocationSchedule, got {type(schedule).__name__}")
    for field in fields(schedule):
        _require_int(getattr(schedule, field.name), field.name)
    total = sum(astuple(schedule))
    if total != BASIS_POINTS:
        raise ValueError(f"shares must sum to {BASIS_POINTS} basis points (100%), got {total}")


def simulate_daily_emissions(
    schedule: AllocationSchedule,
    alpha_per_block_rao: int,
    blocks_per_day: int = BLOCKS_PER_DAY,
) -> dict[str, int]:
    """Split one day of alpha emission into per-bucket rao amounts.

    Returns ``{"burn", "recycle", "owner", "validator", "miner", "gamma"}`` amounts that
    sum exactly to ``alpha_per_block_rao * blocks_per_day``. Each share is rounded down,
    then the leftover rao go one each to the largest fractional remainders, with ties
    resolved in the order listed above.
    """
    validate_schedule(schedule)
    _require_int(alpha_per_block_rao, "alpha_per_block_rao")
    _require_int(blocks_per_day, "blocks_per_day", minimum=1)

    total = alpha_per_block_rao * blocks_per_day
    amounts: dict[str, int] = {}
    remainders: dict[str, int] = {}
    for field in fields(schedule):
        bucket = field.name.removesuffix("_bps")
        amounts[bucket], remainders[bucket] = divmod(total * getattr(schedule, field.name), BASIS_POINTS)

    leftover = total - sum(amounts.values())
    # sorted() is stable, so equal remainders keep field declaration order.
    for bucket in sorted(remainders, key=remainders.__getitem__, reverse=True)[:leftover]:
        amounts[bucket] += 1
    return amounts
