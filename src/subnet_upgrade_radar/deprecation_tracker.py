"""Classify deprecated RPC methods/extrinsics by removal proximity."""
from __future__ import annotations

from typing import Any, Mapping

DEFAULT_IMMINENT_WINDOW = 7200  # blocks (~1 day at 12s blocks)


def _block(value: Any, field: str, context: str, required: bool) -> int | None:
    if value is None:
        if required:
            raise ValueError(f"{context}: {field} is required")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}: {field} must be a non-negative integer")
    return value


def track_deprecations(
    items: Any, *, current_block: int, imminent_window: int = DEFAULT_IMMINENT_WINDOW
) -> dict[str, list[dict[str, Any]]]:
    """Classify items ({"name", optional "kind", "removal_block", "replacement"}).

    removal_block <= current_block -> removed_breaking;
    within imminent_window blocks -> imminent_removal; otherwise (or with no
    removal_block) -> active_warning. Each list is sorted by removal_block
    (unscheduled last), then name, then kind.
    """
    current = _block(current_block, "current_block", "track_deprecations", True)
    window = _block(imminent_window, "imminent_window", "track_deprecations", True)
    result: dict[str, list[dict[str, Any]]] = {
        "active_warning": [],
        "imminent_removal": [],
        "removed_breaking": [],
    }
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(items or []):
        context = f"item {index}"
        if not isinstance(item, Mapping):
            raise ValueError(f"{context}: must be a mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{context}: name must be a non-empty string")
        name = name.strip()
        kind = item.get("kind", "")
        if not isinstance(kind, str):
            raise ValueError(f"{context}: kind must be a string")
        kind = kind.strip()
        if (kind, name) in seen:
            raise ValueError(f"{context}: duplicate item {name}")
        seen.add((kind, name))
        removal = _block(item.get("removal_block"), "removal_block", context, False)
        entry = dict(item)
        entry["name"] = name
        if "kind" in item:
            entry["kind"] = kind
        if removal is None:
            entry["blocks_remaining"] = None
            bucket = "active_warning"
        else:
            entry["blocks_remaining"] = max(removal - current, 0)
            if removal <= current:
                bucket = "removed_breaking"
            elif removal - current <= window:
                bucket = "imminent_removal"
            else:
                bucket = "active_warning"
        result[bucket].append(entry)
    for entries in result.values():
        entries.sort(
            key=lambda e: (
                e.get("removal_block") is None,
                e.get("removal_block") or 0,
                e["name"],
                e.get("kind", ""),
            )
        )
    return result
