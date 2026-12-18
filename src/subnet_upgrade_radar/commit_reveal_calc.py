"""Deterministic commit-reveal epoch arithmetic mirroring Substrate subtensor.

All helpers reproduce the unsigned integer arithmetic used by the subtensor
pallet (``blocks_until_next_epoch`` and ``get_epoch_index``), including
``saturating_add`` on ``u64`` block numbers. Epoch ``e`` of a subnet covers
every block ``b`` with ``(b + netuid + 1) // (tempo + 1) == e``; the epoch
runs on its last block, where ``blocks_until_epoch_end`` returns ``0``.
"""
from __future__ import annotations

from dataclasses import dataclass

U16_MAX = 2**16 - 1
U64_MAX = 2**64 - 1
DEFAULT_TEMPO = 360


@dataclass(frozen=True)
class EpochWindow:
    """The subnet epoch containing ``current_block`` (block bounds inclusive)."""

    netuid: int
    tempo: int
    current_block: int
    epoch_index: int
    start_block: int
    end_block: int
    blocks_until_end: int


def _require_int(name: str, value: object, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _validate(current_block: object, netuid: object, tempo: object) -> tuple[int, int, int]:
    block = _require_int("current_block", current_block, 0, U64_MAX)
    uid = _require_int("netuid", netuid, 0, U16_MAX)
    # Subtensor never runs an epoch for tempo 0, so no window exists.
    period = _require_int("tempo", tempo, 1, U16_MAX)
    return block, uid, period


def _offset_block(block: int, netuid: int) -> int:
    """``block_number.saturating_add(netuid + 1)`` on ``u64``."""
    return min(block + netuid + 1, U64_MAX)


def _epoch_start_block(epoch_index: int, netuid: int, tempo: int) -> int:
    """First block whose epoch index is ``epoch_index`` (clamped to ``u64``)."""
    return min(max(epoch_index * (tempo + 1) - netuid - 1, 0), U64_MAX)


def blocks_until_epoch_end(current_block: int, netuid: int, tempo: int = DEFAULT_TEMPO) -> int:
    """Blocks remaining until the subnet epoch runs (subtensor ``blocks_until_next_epoch``).

    Returns ``0`` on the block where the epoch runs.

    Raises:
        TypeError: if any argument is not an ``int``.
        ValueError: if an argument is outside its subtensor range
            (``current_block`` in ``u64``, ``netuid`` in ``u16``, ``tempo`` in ``1..u16::MAX``).
    """
    block, uid, period = _validate(current_block, netuid, tempo)
    return period - _offset_block(block, uid) % (period + 1)


def compute_epoch_window(current_block: int, netuid: int, tempo: int = DEFAULT_TEMPO) -> EpochWindow:
    """Return the :class:`EpochWindow` of ``netuid`` containing ``current_block``.

    ``epoch_index`` matches subtensor ``get_epoch_index``; ``end_block`` is the
    block on which the epoch runs.

    Raises:
        TypeError: if any argument is not an ``int``.
        ValueError: if an argument is outside its subtensor range.
    """
    block, uid, period = _validate(current_block, netuid, tempo)
    epoch_index = _offset_block(block, uid) // (period + 1)
    remaining = blocks_until_epoch_end(block, uid, period)
    return EpochWindow(
        netuid=uid,
        tempo=period,
        current_block=block,
        epoch_index=epoch_index,
        start_block=_epoch_start_block(epoch_index, uid, period),
        end_block=min(block + remaining, U64_MAX),
        blocks_until_end=remaining,
    )


def next_commit_and_reveal_blocks(
    current_block: int,
    netuid: int,
    tempo: int = DEFAULT_TEMPO,
    reveal_period_epochs: int = 1,
) -> tuple[int, int]:
    """Return ``(commit_block, reveal_block)`` for a commit made at ``current_block``.

    A commit is accepted immediately, so ``commit_block`` equals
    ``current_block``. Subtensor accepts the reveal only during epoch
    ``commit_epoch + reveal_period_epochs``; ``reveal_block`` is the first
    block of that epoch.

    Raises:
        TypeError: if any argument is not an ``int``.
        ValueError: if an argument is out of range or ``reveal_period_epochs < 1``.
    """
    window = compute_epoch_window(current_block, netuid, tempo)
    period_epochs = _require_int("reveal_period_epochs", reveal_period_epochs, 1, U64_MAX)
    reveal_block = _epoch_start_block(window.epoch_index + period_epochs, window.netuid, window.tempo)
    return window.current_block, reveal_block
