"""Normalize raw Substrate V14/V15 runtime metadata into diffable snapshots."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

METADATA_VERSIONS = ("V15", "V14")


def _unwrap(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Strip optional {"metadata": {"V14"|"V15": {...}}} envelopes around the pallet list."""
    body: Any = raw.get("metadata", raw)
    if not isinstance(body, Mapping):
        raise ValueError("metadata envelope must be a mapping")
    for version in METADATA_VERSIONS:
        if version in body:
            body = body[version]
            if not isinstance(body, Mapping):
                raise ValueError(f"{version} metadata must be a mapping")
            break
    return body


def _name(value: Any, context: str) -> str:
    name = value.get("name") if isinstance(value, Mapping) else value
    if not isinstance(name, str) or not name:
        raise ValueError(f"{context} must have a non-empty string name")
    return name


def _normalize_calls(calls: Any, pallet: str) -> list[str]:
    """Accept either a list of call names/entries or a {"variants": [...]} call enum."""
    if calls is None:
        return []
    if isinstance(calls, Mapping):
        calls = calls.get("variants") or []
    if not isinstance(calls, list):
        raise ValueError(f"pallet {pallet} calls must be a list or a mapping with variants")
    return sorted({_name(call, f"call in pallet {pallet}") for call in calls})


def _storage_type(entry: Mapping[str, Any], context: str) -> str:
    """Resolve an entry type given as a string, {"Plain": T}, {"Map": {"value": T}}, or "value"."""
    entry_type = entry.get("type", entry.get("value"))
    if isinstance(entry_type, Mapping):
        if "Plain" in entry_type:
            entry_type = entry_type["Plain"]
        elif isinstance(entry_type.get("Map"), Mapping):
            entry_type = entry_type["Map"].get("value")
        else:
            entry_type = entry_type.get("value")
    if not isinstance(entry_type, str) or not entry_type:
        raise ValueError(f"{context} must have a string type")
    return entry_type


def _normalize_storage(storage: Any, pallet: str) -> dict[str, str]:
    if storage is None:
        return {}
    if not isinstance(storage, Mapping):
        raise ValueError(f"pallet {pallet} storage must be a mapping with entries")
    entries = storage.get("entries") or []
    if not isinstance(entries, list):
        raise ValueError(f"pallet {pallet} storage entries must be a list")
    items: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"storage entry in pallet {pallet} must be a mapping")
        name = _name(entry, f"storage entry in pallet {pallet}")
        items[name] = _storage_type(entry, f"storage entry {pallet}.{name}")
    return {name: items[name] for name in sorted(items)}


def normalize_substrate_metadata(
    raw: Mapping[str, Any],
    *,
    spec_version: int | None = None,
) -> dict[str, Any]:
    """Convert raw V14/V15 metadata into the snapshot shape read by diff_runtime_metadata.

    Events and constants are accepted but ignored: the diff only compares calls and storage.
    ``spec_version`` overrides any ``spec_version`` key present in ``raw``.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"raw metadata must be a mapping, got {type(raw).__name__}")
    if spec_version is None:
        spec_version = raw.get("spec_version")
    if spec_version is not None and (isinstance(spec_version, bool) or not isinstance(spec_version, int)):
        raise ValueError("spec_version must be an integer")

    pallets = _unwrap(raw).get("pallets")
    if not isinstance(pallets, list):
        raise ValueError("metadata must contain a pallets list")
    normalized: dict[str, dict[str, Any]] = {}
    for pallet in pallets:
        if not isinstance(pallet, Mapping):
            raise ValueError("each pallet must be a mapping")
        name = _name(pallet, "pallet")
        if name in normalized:
            raise ValueError(f"duplicate pallet {name}")
        normalized[name] = {
            "calls": _normalize_calls(pallet.get("calls"), name),
            "storage": _normalize_storage(pallet.get("storage"), name),
        }
    return {
        "spec_version": spec_version,
        "pallets": {name: normalized[name] for name in sorted(normalized)},
    }


def snapshot_sha256(snapshot: Mapping[str, Any]) -> str:
    """Return the SHA-256 hex digest of the snapshot as canonical key-sorted compact JSON."""
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"snapshot must be a mapping, got {type(snapshot).__name__}")
    try:
        canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"snapshot is not JSON-serializable: {exc}") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
