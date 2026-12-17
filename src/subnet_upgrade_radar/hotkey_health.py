"""Hotkey UID immunity and deregistration risk assessment (stdlib only).

When a subnet is full, a new registration replaces the lowest-ranked UID
that is no longer protected by the subnet's immunity period. This module
turns a handful of block/rank numbers into a deterministic health verdict.
"""
from __future__ import annotations

from dataclasses import dataclass

RISK_IMMUNE = "immune"
RISK_CRITICAL = "critical"
RISK_HIGH = "high"
RISK_MODERATE = "moderate"
RISK_LOW = "low"

RISK_BANDS: tuple[str, ...] = (RISK_IMMUNE, RISK_LOW, RISK_MODERATE, RISK_HIGH, RISK_CRITICAL)

# Rank-position fractions (1 = best, 1.0 = worst) at or above which a
# non-immune UID falls into the given band.
_HIGH_RISK_FRACTION = 0.9
_MODERATE_RISK_FRACTION = 0.5


@dataclass(frozen=True)
class ImmunityStatus:
    """Immunity and deregistration-risk verdict for a single UID.

    Attributes:
        remaining_immunity_blocks: Blocks left before immunity expires (0 once expired).
        is_immune: Whether the UID is still protected from deregistration.
        risk_band: One of ``RISK_BANDS``; ``"immune"`` while protected, otherwise
            ``"low"``, ``"moderate"``, ``"high"`` or ``"critical"`` (lowest rank).
        rank_position: 1-based rank of the UID (1 = best).
        total_uids: Number of UIDs ranked in the subnet.
        summary: Deterministic one-line, human-readable description.
    """

    remaining_immunity_blocks: int
    is_immune: bool
    risk_band: str
    rank_position: int
    total_uids: int
    summary: str


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _risk_band(is_immune: bool, rank_position: int, total_uids: int) -> str:
    if is_immune:
        return RISK_IMMUNE
    if rank_position == total_uids:
        return RISK_CRITICAL
    fraction = rank_position / total_uids
    if fraction >= _HIGH_RISK_FRACTION:
        return RISK_HIGH
    if fraction >= _MODERATE_RISK_FRACTION:
        return RISK_MODERATE
    return RISK_LOW


def assess_uid_immunity(
    registered_block: int,
    current_block: int,
    immunity_period_blocks: int,
    rank_position: int,
    total_uids: int,
) -> ImmunityStatus:
    """Assess a UID's remaining immunity and deregistration risk.

    Args:
        registered_block: Block at which the hotkey registered (>= 0).
        current_block: Current chain block (>= ``registered_block``).
        immunity_period_blocks: Subnet immunity period in blocks (>= 0).
        rank_position: 1-based rank of the UID, where 1 is the best and
            ``total_uids`` is the next deregistration candidate.
        total_uids: Number of ranked UIDs in the subnet (>= 1).

    Returns:
        An ``ImmunityStatus``; identical inputs always yield an equal result.

    Raises:
        ValueError: If any argument is not a plain integer or is out of range.
    """
    registered_block = _require_int("registered_block", registered_block, 0)
    current_block = _require_int("current_block", current_block, 0)
    immunity_period_blocks = _require_int("immunity_period_blocks", immunity_period_blocks, 0)
    total_uids = _require_int("total_uids", total_uids, 1)
    rank_position = _require_int("rank_position", rank_position, 1)
    if current_block < registered_block:
        raise ValueError(
            f"current_block ({current_block}) must not precede registered_block ({registered_block})"
        )
    if rank_position > total_uids:
        raise ValueError(f"rank_position ({rank_position}) must not exceed total_uids ({total_uids})")

    remaining = max(0, registered_block + immunity_period_blocks - current_block)
    is_immune = remaining > 0
    band = _risk_band(is_immune, rank_position, total_uids)
    if is_immune:
        state = f"immune for {remaining} more block{'s' if remaining != 1 else ''}"
    else:
        state = "immunity expired"
    summary = f"rank {rank_position}/{total_uids}: {state}; deregistration risk {band}"
    return ImmunityStatus(
        remaining_immunity_blocks=remaining,
        is_immune=is_immune,
        risk_band=band,
        rank_position=rank_position,
        total_uids=total_uids,
        summary=summary,
    )
