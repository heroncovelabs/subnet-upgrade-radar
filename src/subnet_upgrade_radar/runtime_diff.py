"""Deterministic Substrate runtime metadata diff covering indices and event signatures.

Each metadata snapshot is a mapping with an optional integer ``spec_version`` and
a ``pallets`` mapping of pallet name to a body with these optional keys:

* ``index``: the pallet's integer index in the runtime (encoded in every call).
* ``calls``: a list of call names, where list position is the call index, or a
  mapping of call name to explicit integer call index.
* ``storage``: a mapping of storage item name to its value type string.
* ``events``: a list of event names (events without fields), or a mapping of
  event name to its list of field type strings.

:func:`diff_runtime_metadata` reports every difference as a change record.
Removals, pallet/call index shifts, storage type changes and event signature
changes are ``breaking`` because they invalidate encoded extrinsics, storage
reads or event decoders; additions are ``info``. Output order never depends on
input ordering, so identical inputs always produce identical reports.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

SEVERITY_BREAKING = "breaking"
SEVERITY_INFO = "info"


class _Pallet:
    """Validated view of one pallet body."""

    def __init__(self, name: str, body: Any, side: str) -> None:
        context = f"{side} pallet {name}"
        if body is None:
            body = {}
        if not isinstance(body, Mapping):
            raise ValueError(f"{context} must be a mapping")
        self.index = _optional_index(body.get("index"), f"{context} index")
        self.calls = _parse_calls(body.get("calls"), context)
        self.storage = _parse_storage(body.get("storage"), context)
        self.events = _parse_events(body.get("events"), context)


def _name(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} names must be non-empty strings")
    return value.strip()


def _optional_index(value: Any, context: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return value


def _parse_calls(calls: Any, context: str) -> dict[str, int]:
    """Return ``{call_name: call_index}`` from a positional list or explicit mapping."""
    if calls is None:
        return {}
    if isinstance(calls, Mapping):
        pairs = [
            (_name(name, f"{context} call"), _optional_index(index, f"{context} call {name} index"))
            for name, index in calls.items()
        ]
        if any(index is None for _, index in pairs):
            raise ValueError(f"{context} calls mapping must give every call an index")
    elif isinstance(calls, (list, tuple)):
        pairs = [(_name(name, f"{context} call"), position) for position, name in enumerate(calls)]
    else:
        raise ValueError(f"{context} calls must be a list or a mapping of name to index")
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError(f"{context} has duplicate call names")
    if len(set(parsed.values())) != len(parsed):
        raise ValueError(f"{context} has duplicate call indices")
    return parsed


def _parse_storage(storage: Any, context: str) -> dict[str, str]:
    if storage is None:
        return {}
    if not isinstance(storage, Mapping):
        raise ValueError(f"{context} storage must be a mapping of name to type")
    parsed: dict[str, str] = {}
    for item, value_type in storage.items():
        item = _name(item, f"{context} storage")
        if item in parsed:
            raise ValueError(f"{context} has duplicate storage names")
        if not isinstance(value_type, str) or not value_type.strip():
            raise ValueError(f"{context} storage {item} type must be a non-empty string")
        parsed[item] = value_type.strip()
    return parsed


def _parse_events(events: Any, context: str) -> dict[str, tuple[str, ...]]:
    """Return ``{event_name: field_types}`` from a list of names or a signature mapping."""
    if events is None:
        return {}
    if isinstance(events, Mapping):
        items = list(events.items())
    elif isinstance(events, (list, tuple)):
        items = [(name, []) for name in events]
    else:
        raise ValueError(f"{context} events must be a list or a mapping of name to field types")
    parsed: dict[str, tuple[str, ...]] = {}
    for name, fields in items:
        name = _name(name, f"{context} event")
        if name in parsed:
            raise ValueError(f"{context} has duplicate event names")
        if fields is None:
            fields = []
        if not isinstance(fields, (list, tuple)) or not all(
            isinstance(field, str) and field.strip() for field in fields
        ):
            raise ValueError(f"{context} event {name} fields must be a list of type strings")
        parsed[name] = tuple(field.strip() for field in fields)
    return parsed


def _parse_metadata(meta: Any, side: str) -> tuple[Optional[int], dict[str, _Pallet]]:
    if not isinstance(meta, Mapping):
        raise ValueError(f"{side} metadata must be a mapping")
    spec_version = meta.get("spec_version")
    if spec_version is not None and (isinstance(spec_version, bool) or not isinstance(spec_version, int)):
        raise ValueError(f"{side} spec_version must be an integer")
    pallets = meta.get("pallets")
    if pallets is None:
        pallets = {}
    if not isinstance(pallets, Mapping):
        raise ValueError(f"{side} pallets must be a mapping of name to pallet body")
    parsed: dict[str, _Pallet] = {}
    for name, body in pallets.items():
        name = _name(name, f"{side} pallet")
        if name in parsed:
            raise ValueError(f"{side} metadata has duplicate pallet names")
        parsed[name] = _Pallet(name, body, side)
    indices = [pallet.index for pallet in parsed.values() if pallet.index is not None]
    if len(set(indices)) != len(indices):
        raise ValueError(f"{side} metadata has duplicate pallet indices")
    return spec_version, parsed


def _change(
    kind: str,
    pallet: str,
    item: Optional[str],
    severity: str,
    before: Any,
    after: Any,
    detail: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "pallet": pallet,
        "item": item,
        "severity": severity,
        "before": before,
        "after": after,
        "detail": detail,
    }


def _signature(fields: tuple[str, ...]) -> str:
    return "(" + ", ".join(fields) + ")"


def _diff_pallet(name: str, before: _Pallet, after: _Pallet) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    # A pallet index is only compared when both snapshots declare one.
    if None not in (before.index, after.index) and before.index != after.index:
        changes.append(_change(
            "pallet_index_changed", name, None, SEVERITY_BREAKING, before.index, after.index,
            f"Pallet {name} index shifted from {before.index} to {after.index}.",
        ))

    for call in sorted(before.calls.keys() | after.calls.keys()):
        old, new = before.calls.get(call), after.calls.get(call)
        if new is None:
            changes.append(_change(
                "call_removed", name, call, SEVERITY_BREAKING, old, None,
                f"Extrinsic {name}.{call} removed.",
            ))
        elif old is None:
            changes.append(_change(
                "call_added", name, call, SEVERITY_INFO, None, new,
                f"Extrinsic {name}.{call} added at index {new}.",
            ))
        elif old != new:
            changes.append(_change(
                "call_index_changed", name, call, SEVERITY_BREAKING, old, new,
                f"Extrinsic {name}.{call} index shifted from {old} to {new}.",
            ))

    for item in sorted(before.storage.keys() | after.storage.keys()):
        old, new = before.storage.get(item), after.storage.get(item)
        if new is None:
            changes.append(_change(
                "storage_removed", name, item, SEVERITY_BREAKING, old, None,
                f"Storage item {name}.{item} removed.",
            ))
        elif old is None:
            changes.append(_change(
                "storage_added", name, item, SEVERITY_INFO, None, new,
                f"Storage item {name}.{item} added with type {new}.",
            ))
        elif old != new:
            changes.append(_change(
                "storage_type_changed", name, item, SEVERITY_BREAKING, old, new,
                f"Storage {name}.{item} changed from {old} to {new}.",
            ))

    for event in sorted(before.events.keys() | after.events.keys()):
        old, new = before.events.get(event), after.events.get(event)
        if new is None:
            changes.append(_change(
                "event_removed", name, event, SEVERITY_BREAKING, list(old), None,
                f"Event {name}.{event} removed.",
            ))
        elif old is None:
            changes.append(_change(
                "event_added", name, event, SEVERITY_INFO, None, list(new),
                f"Event {name}.{event}{_signature(new)} added.",
            ))
        elif old != new:
            changes.append(_change(
                "event_signature_changed", name, event, SEVERITY_BREAKING, list(old), list(new),
                f"Event {name}.{event} signature changed from {_signature(old)} to {_signature(new)}.",
            ))
    return changes


def diff_runtime_metadata(before_meta: Mapping[str, Any], after_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two runtime metadata snapshots and report every difference.

    Returns a dict with ``from_spec_version``/``to_spec_version`` (``None`` when
    absent), ``breaking`` (True if any change is breaking), ``summary`` (counts
    per severity) and ``changes``: records with ``kind``, ``pallet``, ``item``
    (``None`` for pallet-level changes), ``severity``, ``before``, ``after`` and
    ``detail``, sorted by pallet, then pallet/call/storage/event, then item.
    Raises ``ValueError`` on malformed metadata.
    """
    from_version, before = _parse_metadata(before_meta, "before")
    to_version, after = _parse_metadata(after_meta, "after")

    changes: list[dict[str, Any]] = []
    for name in sorted(before.keys() | after.keys()):
        if name not in after:
            changes.append(_change(
                "pallet_removed", name, None, SEVERITY_BREAKING, before[name].index, None,
                f"Pallet {name} removed in target runtime.",
            ))
        elif name not in before:
            changes.append(_change(
                "pallet_added", name, None, SEVERITY_INFO, None, after[name].index,
                f"Pallet {name} added in target runtime.",
            ))
        else:
            changes.extend(_diff_pallet(name, before[name], after[name]))

    breaking = sum(change["severity"] == SEVERITY_BREAKING for change in changes)
    return {
        "from_spec_version": from_version,
        "to_spec_version": to_version,
        "breaking": breaking > 0,
        "summary": {SEVERITY_BREAKING: breaking, SEVERITY_INFO: len(changes) - breaking},
        "changes": changes,
    }
