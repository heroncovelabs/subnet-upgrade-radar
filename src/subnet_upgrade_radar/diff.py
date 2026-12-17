"""Deterministic runtime pallet/call/storage compatibility diffing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class MetadataChange:
    kind: str  # "pallet_removed" | "call_removed" | "storage_removed" | "storage_type_changed"
    pallet: str
    item: str | None
    severity: str  # "breaking" | "info"
    detail: str


def diff_runtime_metadata(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> list[MetadataChange]:
    """Compare two normalized Finney runtime metadata snapshots deterministically."""
    changes: list[MetadataChange] = []
    before_pallets = before.get("pallets") or {}
    after_pallets = after.get("pallets") or {}

    for pallet in sorted(before_pallets):
        if pallet not in after_pallets:
            changes.append(MetadataChange(
                kind="pallet_removed", pallet=pallet, item=None,
                severity="breaking", detail=f"Pallet {pallet} removed in target runtime.",
            ))
            continue
        b_calls = set((before_pallets[pallet] or {}).get("calls") or [])
        a_calls = set((after_pallets[pallet] or {}).get("calls") or [])
        for call in sorted(b_calls - a_calls):
            changes.append(MetadataChange(
                kind="call_removed", pallet=pallet, item=call,
                severity="breaking", detail=f"Extrinsic {pallet}.{call} removed.",
            ))
        b_storage = (before_pallets[pallet] or {}).get("storage") or {}
        a_storage = (after_pallets[pallet] or {}).get("storage") or {}
        for item in sorted(b_storage):
            if item not in a_storage:
                changes.append(MetadataChange(
                    kind="storage_removed", pallet=pallet, item=item,
                    severity="breaking", detail=f"Storage item {pallet}.{item} removed.",
                ))
            elif b_storage[item] != a_storage[item]:
                changes.append(MetadataChange(
                    kind="storage_type_changed", pallet=pallet, item=item,
                    severity="breaking",
                    detail=f"Storage {pallet}.{item} changed from {b_storage[item]} to {a_storage[item]}.",
                ))
    return changes
