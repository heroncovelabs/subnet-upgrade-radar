"""Track pallet, extrinsic call, and storage item lifecycles across runtime spec versions."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, TypedDict

KINDS = ("pallet", "call", "storage")

_Key = tuple[str, str, str]  # (pallet, kind, item); item is "" for pallets


class LifecycleRecord(TypedDict):
    """Lifecycle of one symbol across the indexed spec versions."""

    kind: str  # "pallet" | "call" | "storage"
    pallet: str
    item: Optional[str]  # None for pallet records
    first_seen: int
    last_seen: int
    type_changed_at: list[int]  # spec versions where a storage value type changed
    removed_at: Optional[int]  # first spec version after last_seen, None if still present
    type: Optional[str]  # latest storage value type, None for pallets and calls


def _spec_version(snapshot: Any, position: int) -> int:
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"snapshot #{position} must be a mapping, got {type(snapshot).__name__}")
    version = snapshot.get("spec_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"snapshot #{position} must have an integer spec_version")
    return version


def _symbols(snapshot: Mapping[str, Any], version: int) -> dict[_Key, Optional[str]]:
    """Map every symbol present in a normalized snapshot to its storage type (None if untyped)."""
    pallets = snapshot.get("pallets") or {}
    if not isinstance(pallets, Mapping):
        raise ValueError(f"spec {version}: pallets must be a mapping")
    present: dict[_Key, Optional[str]] = {}
    for pallet, body in pallets.items():
        if not isinstance(pallet, str) or not pallet:
            raise ValueError(f"spec {version}: pallet names must be non-empty strings")
        body = body or {}
        if not isinstance(body, Mapping):
            raise ValueError(f"spec {version}: pallet {pallet} must be a mapping")
        present[(pallet, "pallet", "")] = None

        calls = body.get("calls") or []
        if not isinstance(calls, (list, tuple)):
            raise ValueError(f"spec {version}: pallet {pallet} calls must be a list")
        for call in calls:
            if not isinstance(call, str) or not call:
                raise ValueError(f"spec {version}: pallet {pallet} call names must be non-empty strings")
            present[(pallet, "call", call)] = None

        storage = body.get("storage") or {}
        if not isinstance(storage, Mapping):
            raise ValueError(f"spec {version}: pallet {pallet} storage must be a mapping")
        for item, value_type in storage.items():
            if not isinstance(item, str) or not item:
                raise ValueError(f"spec {version}: pallet {pallet} storage names must be non-empty strings")
            if not isinstance(value_type, str):
                raise ValueError(f"spec {version}: storage {pallet}.{item} type must be a string")
            present[(pallet, "storage", item)] = value_type
    return present


def build_lifecycle_index(snapshots: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a lifecycle index from normalized snapshots (see ``normalize_substrate_metadata``).

    Snapshots may arrive in any order; they are processed by ascending ``spec_version``.
    Returns ``{"spec_versions": [...], "symbols": [LifecycleRecord, ...]}`` with symbols
    sorted by pallet, then kind (pallet, call, storage), then item name. A symbol that
    disappears and later reappears keeps its original ``first_seen`` and has
    ``removed_at`` cleared. Raises ``ValueError`` on malformed input or duplicate versions.
    """
    if isinstance(snapshots, (str, bytes, Mapping)) or not isinstance(snapshots, Iterable):
        raise ValueError("snapshots must be an iterable of snapshot mappings")
    by_version: dict[int, Mapping[str, Any]] = {}
    for position, snapshot in enumerate(snapshots):
        version = _spec_version(snapshot, position)
        if version in by_version:
            raise ValueError(f"duplicate spec_version {version}")
        by_version[version] = snapshot
    versions = sorted(by_version)

    records: dict[_Key, LifecycleRecord] = {}
    for version in versions:
        for key, value_type in _symbols(by_version[version], version).items():
            record = records.get(key)
            if record is None:
                pallet, kind, item = key
                records[key] = LifecycleRecord(
                    kind=kind, pallet=pallet, item=item or None,
                    first_seen=version, last_seen=version,
                    type_changed_at=[], removed_at=None, type=value_type,
                )
                continue
            if value_type != record["type"]:
                record["type_changed_at"].append(version)
                record["type"] = value_type
            record["last_seen"] = version

    for record in records.values():
        later = [version for version in versions if version > record["last_seen"]]
        record["removed_at"] = later[0] if later else None

    order = sorted(records, key=lambda key: (key[0], KINDS.index(key[1]), key[2]))
    return {"spec_versions": versions, "symbols": [records[key] for key in order]}


def lookup_symbol(
    index: Mapping[str, Any],
    pallet: str,
    item: Optional[str] = None,
    *,
    kind: Optional[str] = None,
) -> Optional[LifecycleRecord]:
    """Return the lifecycle record for ``pallet`` (``item=None``) or ``pallet.item``.

    When a call and a storage item share a name, pass ``kind`` to disambiguate;
    otherwise the call record is returned. Returns None when the symbol is unknown.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    symbols = index.get("symbols") if isinstance(index, Mapping) else None
    if not isinstance(symbols, list):
        raise ValueError("index must be a mapping produced by build_lifecycle_index")
    for record in symbols:
        if not isinstance(record, Mapping):
            continue
        if record.get("pallet") != pallet or record.get("item") != item:
            continue
        if kind is None or record.get("kind") == kind:
            return record  # type: ignore[return-value]
    return None


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "-"
    return str(value).replace("|", "\\|")


def render_deprecation_table(index: Mapping[str, Any]) -> str:
    """Render removed or type-changed symbols as a deterministic Markdown table."""
    symbols = index.get("symbols") if isinstance(index, Mapping) else None
    if not isinstance(symbols, list):
        raise ValueError("index must be a mapping produced by build_lifecycle_index")
    rows = [
        record for record in symbols
        if isinstance(record, Mapping)
        and (record.get("removed_at") is not None or record.get("type_changed_at"))
    ]
    if not rows:
        return "No removed or type-changed symbols.\n"
    lines = [
        "| Kind | Symbol | First seen | Last seen | Type changed at | Removed at |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in rows:
        symbol = record.get("pallet", "")
        if record.get("item"):
            symbol = f"{symbol}.{record['item']}"
        cells = (
            record.get("kind"), symbol, record.get("first_seen"), record.get("last_seen"),
            record.get("type_changed_at"), record.get("removed_at"),
        )
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"
