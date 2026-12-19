"""Classify extrinsic, storage and event changes between two runtime metadata snapshots.

Snapshots use the normalized shape ``{"spec_version": N, "pallets": {...}}``
where each pallet may hold:

* ``calls``: ``{call: [args...]}`` with every argument given as
  ``{"name": N, "type": T}`` or a ``(name, type)`` pair, or a plain list of
  call names when signatures are unknown (only presence is then compared);
* ``storage``: ``{item: type}``;
* ``events``: ``{event: fields}`` or a plain list of event names.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping

BREAKING = "breaking"
WARNING = "warning"
INFO = "info"
SEVERITY_ORDER = (BREAKING, WARNING, INFO)

PALLET_REMOVED = "pallet_removed"
CALL_REMOVED = "call_removed"
CALL_ARGS_CHANGED = "call_args_changed"
CALL_ARGS_REORDERED = "call_args_reordered"
CALL_ARGS_RENAMED = "call_args_renamed"
STORAGE_RENAMED = "storage_renamed"
STORAGE_REMOVED = "storage_removed"
EVENT_ADDED = "event_added"

Signature = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ExtrinsicChange:
    """One classified runtime difference relevant to subnet maintainers."""

    kind: str
    pallet: str
    item: str | None
    severity: str  # "breaking" | "warning" | "info"
    detail: str


def _parse_arg(arg: Any, context: str) -> tuple[str, str]:
    """Accept an argument as {"name": N, "type": T} or a (name, type) pair."""
    if isinstance(arg, Mapping):
        name, type_name = arg.get("name"), arg.get("type")
    elif isinstance(arg, (list, tuple)) and len(arg) == 2:
        name, type_name = arg
    else:
        raise ValueError(f"{context}: argument must be a mapping or a (name, type) pair")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{context}: argument must have a non-empty string name")
    if not isinstance(type_name, str) or not type_name.strip():
        raise ValueError(f"{context}: argument {name.strip()} must have a non-empty string type")
    return name.strip(), type_name.strip()


def _parse_calls(calls: Any, context: str) -> dict[str, Signature | None]:
    """Map call names to signatures; ``None`` marks a call listed without arguments info."""
    if calls is None:
        return {}
    if isinstance(calls, (list, tuple, set, frozenset)):
        return {_name(call, context): None for call in calls}
    if not isinstance(calls, Mapping):
        raise ValueError(f"{context}: calls must be a mapping or a list of names")
    parsed: dict[str, Signature | None] = {}
    for call, args in calls.items():
        call = _name(call, context)
        if not isinstance(args, (list, tuple)) and args is not None:
            raise ValueError(f"{context} call {call}: arguments must be a list")
        parsed[call] = tuple(_parse_arg(arg, f"{context} call {call}") for arg in args or ())
    return parsed


def _parse_names(items: Any, context: str) -> set[str]:
    """Collect item names from a mapping or a plain list."""
    if items is None:
        return set()
    if not isinstance(items, (Mapping, list, tuple, set, frozenset)):
        raise ValueError(f"{context} must be a mapping or a list of names")
    return {_name(item, context) for item in items}


def _parse_storage(storage: Any, context: str) -> dict[str, str]:
    if storage is None:
        return {}
    if not isinstance(storage, Mapping):
        raise ValueError(f"{context}: storage must be a mapping of item name to type")
    return {_name(item, context): str(type_name) for item, type_name in storage.items()}


def _name(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: names must be non-empty strings")
    return value.strip()


def _pallets(meta: Any, side: str) -> Mapping[str, Any]:
    if not isinstance(meta, Mapping):
        raise ValueError(f"{side} metadata must be a mapping")
    pallets = meta.get("pallets") or {}
    if not isinstance(pallets, Mapping):
        raise ValueError(f"{side} metadata pallets must be a mapping")
    for pallet, body in pallets.items():
        _name(pallet, f"{side} metadata")
        if body is not None and not isinstance(body, Mapping):
            raise ValueError(f"{side} pallet {pallet} must be a mapping")
    return pallets


def _format_signature(signature: Signature) -> str:
    return "(" + ", ".join(f"{name}: {type_name}" for name, type_name in signature) + ")"


def _diff_call(pallet: str, call: str, before: Signature, after: Signature) -> ExtrinsicChange | None:
    """Classify a signature change for a call that exists in both runtimes."""
    if before == after:
        return None
    path = f"{pallet}.{call}"
    span = f"from {_format_signature(before)} to {_format_signature(after)}"
    if sorted(before) == sorted(after):
        # Same arguments in a new position: SCALE encoding is positional, so
        # previously built extrinsics now decode into the wrong fields.
        return ExtrinsicChange(
            kind=CALL_ARGS_REORDERED, pallet=pallet, item=call, severity=BREAKING,
            detail=f"Extrinsic {path} arguments reordered {span}.",
        )
    if [type_name for _, type_name in before] == [type_name for _, type_name in after]:
        # Encoding is unchanged; only keyword-based SDK callers need updating.
        return ExtrinsicChange(
            kind=CALL_ARGS_RENAMED, pallet=pallet, item=call, severity=WARNING,
            detail=f"Extrinsic {path} arguments renamed {span}.",
        )
    return ExtrinsicChange(
        kind=CALL_ARGS_CHANGED, pallet=pallet, item=call, severity=BREAKING,
        detail=f"Extrinsic {path} arguments changed {span}.",
    )


def _diff_storage(pallet: str, before: dict[str, str], after: dict[str, str]) -> list[ExtrinsicChange]:
    """Report removed storage, pairing it with a new item as a rename when unambiguous.

    A removed item counts as renamed only when it is the sole removed item of
    its type and exactly one added item shares that type.
    """
    removed = sorted(before.keys() - after.keys())
    added = sorted(after.keys() - before.keys())
    removed_types = Counter(before[item] for item in removed)
    added_by_type: dict[str, list[str]] = {}
    for item in added:
        added_by_type.setdefault(after[item], []).append(item)

    changes: list[ExtrinsicChange] = []
    for item in removed:
        type_name = before[item]
        candidates = added_by_type.get(type_name, [])
        if removed_types[type_name] == 1 and len(candidates) == 1:
            changes.append(ExtrinsicChange(
                kind=STORAGE_RENAMED, pallet=pallet, item=item, severity=BREAKING,
                detail=(
                    f"Storage {pallet}.{item} renamed to {pallet}.{candidates[0]} "
                    f"({type_name})."
                ),
            ))
        else:
            changes.append(ExtrinsicChange(
                kind=STORAGE_REMOVED, pallet=pallet, item=item, severity=BREAKING,
                detail=f"Storage item {pallet}.{item} removed.",
            ))
    return changes


def diff_runtime_extrinsics(
    old_meta: Mapping[str, Any],
    new_meta: Mapping[str, Any],
) -> list[ExtrinsicChange]:
    """Compare two runtime metadata snapshots and classify maintainer-facing changes.

    Detects removed pallets and calls, changed argument types/order (and
    name-only argument renames), renamed or removed storage items, and newly
    added events. Results are sorted by ``(pallet, severity, kind, item)`` with
    severities ordered breaking, warning, info, so output does not depend on
    input mapping order. Raises ``ValueError`` for malformed snapshots.
    """
    old_pallets = _pallets(old_meta, "old")
    new_pallets = _pallets(new_meta, "new")
    changes: list[ExtrinsicChange] = []

    for pallet in sorted(old_pallets.keys() | new_pallets.keys()):
        if pallet not in new_pallets:
            changes.append(ExtrinsicChange(
                kind=PALLET_REMOVED, pallet=pallet, item=None, severity=BREAKING,
                detail=f"Pallet {pallet} removed in target runtime.",
            ))
            continue
        old_body = old_pallets.get(pallet) or {}
        new_body = new_pallets[pallet] or {}

        old_calls = _parse_calls(old_body.get("calls"), f"old pallet {pallet}")
        new_calls = _parse_calls(new_body.get("calls"), f"new pallet {pallet}")
        for call in sorted(old_calls):
            if call not in new_calls:
                changes.append(ExtrinsicChange(
                    kind=CALL_REMOVED, pallet=pallet, item=call, severity=BREAKING,
                    detail=f"Extrinsic {pallet}.{call} removed.",
                ))
            elif old_calls[call] is not None and new_calls[call] is not None:
                change = _diff_call(pallet, call, old_calls[call], new_calls[call])
                if change is not None:
                    changes.append(change)

        changes.extend(_diff_storage(
            pallet,
            _parse_storage(old_body.get("storage"), f"old pallet {pallet}"),
            _parse_storage(new_body.get("storage"), f"new pallet {pallet}"),
        ))

        old_events = _parse_names(old_body.get("events"), f"old pallet {pallet} events")
        new_events = _parse_names(new_body.get("events"), f"new pallet {pallet} events")
        for event in sorted(new_events - old_events):
            changes.append(ExtrinsicChange(
                kind=EVENT_ADDED, pallet=pallet, item=event, severity=INFO,
                detail=f"Event {pallet}.{event} added.",
            ))

    return sorted(changes, key=lambda change: (
        change.pallet, SEVERITY_ORDER.index(change.severity), change.kind, change.item or "",
    ))


def summarize_breaking_extrinsics(changes: list[ExtrinsicChange]) -> dict[str, Any]:
    """Summarize changes for maintainers: severity counts and the breaking items.

    Returns ``{"total", "by_severity", "has_breaking", "breaking"}`` where
    ``breaking`` lists ``"<kind>: <Pallet.item>"`` entries sorted for stable
    output. Raises ``ValueError`` on an unknown severity.
    """
    by_severity = {severity: 0 for severity in SEVERITY_ORDER}
    breaking: list[str] = []
    for change in changes:
        if change.severity not in by_severity:
            raise ValueError(f"unknown severity {change.severity!r} for {change.kind}")
        by_severity[change.severity] += 1
        if change.severity == BREAKING:
            target = change.pallet if change.item is None else f"{change.pallet}.{change.item}"
            breaking.append(f"{change.kind}: {target}")
    return {
        "total": len(changes),
        "by_severity": by_severity,
        "has_breaking": by_severity[BREAKING] > 0,
        "breaking": sorted(breaking),
    }
