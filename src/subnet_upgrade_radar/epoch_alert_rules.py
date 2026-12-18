"""Deterministic tiered pre-epoch alerts for tempo boundaries (stdlib only).

``evaluate_epoch_alerts`` inspects upcoming tempo boundary events and emits at
most one alert per event: the most urgent tier whose lead threshold still
covers the remaining blocks.  The default thresholds are 100 (``info``), 30
(``warning``) and 8 (``critical``) blocks.  The 8-block threshold is the MEV
Shield mortal-era boundary: the last point at which a short mortal-era
extrinsic can still be submitted before the epoch turns.

Each alert carries a deterministic ``dedup_key`` derived from the subnet,
boundary block and tier, so repeated evaluations of the same boundary/tier
can be collapsed by the caller.  No clocks, randomness or I/O are involved.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "evaluate_epoch_alerts",
    "DEFAULT_LEAD_BLOCKS",
    "MEV_MORTAL_ERA_BLOCKS",
    "TIER_INFO",
    "TIER_WARNING",
    "TIER_CRITICAL",
]

DEFAULT_LEAD_BLOCKS = (100, 30, 8)
"""Default alert thresholds: early notice, warning, MEV mortal-era boundary."""

MEV_MORTAL_ERA_BLOCKS = 8
"""Largest mortal era MEV Shield accepts; the final pre-epoch boundary."""

TIER_INFO = "info"
TIER_WARNING = "warning"
TIER_CRITICAL = "critical"

_INFO_MIN_LEAD = 100
_WARNING_MIN_LEAD = 30
_MISSING = object()


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _tier_for_lead(lead: int) -> str:
    """Map a lead threshold to its alert tier."""
    if lead >= _INFO_MIN_LEAD:
        return TIER_INFO
    if lead >= _WARNING_MIN_LEAD:
        return TIER_WARNING
    return TIER_CRITICAL


def _normalize_leads(lead_blocks: Iterable[int]) -> tuple[int, ...]:
    if isinstance(lead_blocks, bool) or isinstance(lead_blocks, (str, bytes)):
        raise TypeError("lead_blocks must be an iterable of ints")
    try:
        values = list(lead_blocks)
    except TypeError:
        raise TypeError("lead_blocks must be an iterable of ints") from None
    leads = {_require_int("lead_blocks", value, 1) for value in values}
    return tuple(sorted(leads, reverse=True))


def _event_value(event: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def _event_block(event: Any, current_block: int) -> int:
    for name in ("block", "epoch_block", "boundary_block", "next_epoch_block"):
        value = _event_value(event, name)
        if value is not _MISSING:
            return _require_int("block", value, 0)
    blocks_until = _event_value(event, "blocks_until")
    if blocks_until is not _MISSING:
        delta = _require_int("blocks_until", blocks_until, 0)
        return current_block + delta
    raise ValueError("tempo event requires a 'block' field")


def _event_netuid(event: Any) -> int | None:
    value = _event_value(event, "netuid")
    if value is _MISSING:
        value = _event_value(event, "subnet_id")
    if value is _MISSING or value is None:
        return None
    return _require_int("netuid", value, 0)


def _dedup_key(netuid: int | None, block: int, tier: str) -> str:
    subnet = "*" if netuid is None else str(netuid)
    return f"{subnet}:{block}:{tier}"


def evaluate_epoch_alerts(
    current_block: int,
    tempo_events: Iterable[Any],
    *,
    lead_blocks: Iterable[int] = DEFAULT_LEAD_BLOCKS,
) -> list[dict]:
    """Return tiered pre-epoch alerts for ``tempo_events``.

    ``current_block`` is the block being evaluated.  Each tempo event is a
    mapping (or object) with a ``netuid`` and a boundary ``block``; the
    ``blocks_until`` form emitted by
    :func:`subnet_upgrade_radar.epoch_schedule.compute_upcoming_tempos` is
    accepted as a fallback when ``block`` is absent.

    ``lead_blocks`` are the distances at which alerts fire.  They are
    deduplicated and sorted descending; the smallest threshold that still
    covers the remaining distance selects the alert tier.  Events at or past
    their boundary, and events farther away than every threshold, produce no
    alert.

    Each returned dict has ``netuid``, ``block``, ``blocks_until``,
    ``lead_blocks``, ``tier`` and ``dedup_key``.  Alerts are sorted by
    ``(block, netuid, lead_blocks)``; callers can collapse repeats by
    ``dedup_key``.

    Raises:
        TypeError: for non-int ``current_block``/``lead_blocks`` values.
        ValueError: for negative blocks or lead thresholds below 1.
    """
    current = _require_int("current_block", current_block, 0)
    leads = _normalize_leads(lead_blocks)

    if isinstance(tempo_events, Mapping):
        events = [tempo_events]
    else:
        try:
            events = list(tempo_events)
        except TypeError:
            raise TypeError("tempo_events must be an iterable of mappings") from None

    alerts: list[dict] = []
    for event in events:
        block = _event_block(event, current)
        netuid = _event_netuid(event)
        remaining = block - current
        if remaining <= 0:
            continue

        chosen_lead = None
        for lead in reversed(leads):  # ascending: most urgent first
            if remaining <= lead:
                chosen_lead = lead
                break
        if chosen_lead is None:
            continue

        tier = _tier_for_lead(chosen_lead)
        alerts.append(
            {
                "netuid": netuid,
                "block": block,
                "blocks_until": remaining,
                "lead_blocks": chosen_lead,
                "tier": tier,
                "dedup_key": _dedup_key(netuid, block, tier),
            }
        )

    return sorted(
        alerts,
        key=lambda alert: (
            alert["block"],
            -1 if alert["netuid"] is None else alert["netuid"],
            alert["lead_blocks"],
        ),
    )