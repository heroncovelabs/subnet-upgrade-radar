"""Deterministic tempo boundary schedules and maintenance windows (stdlib only).

A subnet's epoch ("tempo") boundary falls on every block ``b`` where
``(b + netuid + 1) % (tempo + 1) == 0``, matching the Subtensor scheduling rule.
All functions are pure: no clock reads, no randomness, no I/O.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable, Optional


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _is_boundary(block: int, netuid: int, tempo: int) -> bool:
    return (block + netuid + 1) % (tempo + 1) == 0


def compute_upcoming_tempos(
    current_block: int,
    netuid: int,
    tempo: int,
    *,
    count: int = 5,
    block_time_s: float = 12.0,
    now_utc: Optional[datetime] = None,
) -> list[dict]:
    """Return the next ``count`` tempo boundaries strictly after ``current_block``.

    Each entry is a dict with keys: ``netuid``, ``block``, ``blocks_until``,
    ``eta_seconds``, ``eta_utc`` (ISO-8601 string, or ``None`` when ``now_utc``
    is not given). ``now_utc`` is treated as the wall-clock time of
    ``current_block``.
    """
    current_block = _require_int("current_block", current_block, 0)
    netuid = _require_int("netuid", netuid, 0)
    tempo = _require_int("tempo", tempo, 1)
    count = _require_int("count", count, 0)
    if isinstance(block_time_s, bool) or not isinstance(block_time_s, (int, float)):
        raise TypeError("block_time_s must be a number")
    if block_time_s <= 0:
        raise ValueError("block_time_s must be > 0")
    if now_utc is not None and not isinstance(now_utc, datetime):
        raise TypeError("now_utc must be a datetime or None")

    out: list[dict] = []
    block = current_block + 1
    while len(out) < count:
        if _is_boundary(block, netuid, tempo):
            delta = block - current_block
            eta_seconds = delta * float(block_time_s)
            eta_utc = None
            if now_utc is not None:
                eta_utc = (now_utc + timedelta(seconds=eta_seconds)).isoformat()
            out.append(
                {
                    "netuid": netuid,
                    "block": block,
                    "blocks_until": delta,
                    "eta_seconds": eta_seconds,
                    "eta_utc": eta_utc,
                }
            )
        block += 1
    return out


def find_maintenance_window(schedules: Iterable[Any], *, min_gap_blocks: int = 60) -> dict:
    """Find the earliest conflict-free window across subnet boundaries.

    ``schedules`` is an iterable of boundary dicts (each with ``netuid`` and
    ``block``), e.g. the concatenated output of ``compute_upcoming_tempos`` for
    several subnets. Lists/tuples of such dicts are flattened one level.

    All boundary blocks are merged and sorted by ``(block, netuid)``. The
    earliest pair of consecutive boundaries whose gap is ``>= min_gap_blocks``
    defines the window: it is open between ``start_block`` and ``end_block``
    (exclusive of both boundaries). Returns a dict with ``found`` (bool),
    ``start_block``, ``end_block``, ``gap_blocks``, ``netuids`` (sorted unique
    netuids bordering the window); when nothing qualifies ``found`` is False
    and the block fields are ``None``.
    """
    min_gap_blocks = _require_int("min_gap_blocks", min_gap_blocks, 1)

    events: list[tuple[int, int]] = []
    for item in schedules:
        entries = item if isinstance(item, (list, tuple)) else [item]
        for entry in entries:
            if not isinstance(entry, dict) or "block" not in entry or "netuid" not in entry:
                raise ValueError("each schedule entry needs 'netuid' and 'block' keys")
            events.append((_require_int("block", entry["block"], 0),
                           _require_int("netuid", entry["netuid"], 0)))

    events.sort()
    for (b1, n1), (b2, n2) in zip(events, events[1:]):
        gap = b2 - b1
        if gap >= min_gap_blocks:
            return {
                "found": True,
                "start_block": b1,
                "end_block": b2,
                "gap_blocks": gap,
                "netuids": sorted({n1, n2}),
            }
    return {
        "found": False,
        "start_block": None,
        "end_block": None,
        "gap_blocks": 0,
        "netuids": [],
    }
