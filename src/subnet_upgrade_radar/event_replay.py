"""Replay archived public chain events against a normalized runtime metadata snapshot.

The snapshot is the normalized shape produced by ``normalize_substrate_metadata``,
extended with per-pallet event signatures::

    {"pallets": {"SubtensorModule": {"events": {"WeightsSet": {"netuid": "u16", "uid": "u16"}}}}}

Each archived event is a mapping ``{"pallet": str, "event_name": str, "fields": {name: value}}``.
Issue details never echo field values, so archived payloads cannot leak through reports.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

_INT_TYPE = re.compile(r"([ui])(8|16|32|64|128|256)")
_GENERIC_TYPE = re.compile(r"(Vec|Option|Compact)<(.+)>")
_STRING_TYPES = frozenset({
    "str", "String", "Text", "AccountId", "AccountId32", "T::AccountId",
    "Hash", "H256", "T::Hash", "BlockHash",
})
_BYTE_TYPES = frozenset({"Bytes", "Vec<u8>"})


@dataclass(frozen=True)
class EventIssue:
    """A single incompatibility between an archived event and the target runtime snapshot.

    ``index`` is the event's position in the replayed sequence. ``kind`` is one of
    ``malformed_event``, ``pallet_missing``, ``event_removed``, ``field_missing``,
    ``field_renamed``, ``field_unexpected`` or ``type_mismatch``; ``severity`` is
    ``breaking`` or ``info``. ``pallet``, ``event_name`` and ``field`` are None when
    they do not apply or could not be read from a malformed event.
    """

    index: int
    kind: str
    pallet: str | None
    event_name: str | None
    field: str | None
    severity: str  # "breaking" | "info"
    detail: str


def _value_matches(value: Any, type_name: str) -> bool:
    """Return whether ``value`` fits ``type_name``; unrecognized types are accepted as-is."""
    type_name = type_name.replace(" ", "")
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name in _STRING_TYPES:
        return isinstance(value, str)
    if type_name in _BYTE_TYPES:
        # Byte blobs are archived as hex strings, raw bytes, or lists of u8.
        if isinstance(value, (str, bytes)):
            return True
        type_name = "Vec<u8>"
    int_match = _INT_TYPE.fullmatch(type_name)
    if int_match:
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        bits = int(int_match.group(2))
        if int_match.group(1) == "u":
            return 0 <= value < 2**bits
        return -(2 ** (bits - 1)) <= value < 2 ** (bits - 1)
    generic = _GENERIC_TYPE.fullmatch(type_name)
    if generic:
        wrapper, inner = generic.groups()
        if wrapper == "Option":
            return value is None or _value_matches(value, inner)
        if wrapper == "Vec":
            return isinstance(value, (list, tuple)) and all(_value_matches(item, inner) for item in value)
        return _value_matches(value, inner)
    return True


def _event_signatures(snapshot: Mapping[str, Any]) -> dict[str, dict[str, dict[str, str]]]:
    """Extract {pallet: {event: {field: type}}} from the snapshot, validating its shape."""
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"snapshot must be a mapping, got {type(snapshot).__name__}")
    pallets = snapshot.get("pallets") or {}
    if not isinstance(pallets, Mapping):
        raise ValueError("snapshot pallets must be a mapping")
    signatures: dict[str, dict[str, dict[str, str]]] = {}
    for pallet, body in pallets.items():
        body = body or {}
        if not isinstance(body, Mapping):
            raise ValueError(f"pallet {pallet} must be a mapping")
        events = body.get("events") or {}
        if not isinstance(events, Mapping):
            raise ValueError(f"pallet {pallet} events must be a mapping")
        signatures[pallet] = {}
        for event_name, fields in events.items():
            fields = fields or {}
            if not isinstance(fields, Mapping) or not all(
                isinstance(name, str) and isinstance(type_name, str) for name, type_name in fields.items()
            ):
                raise ValueError(f"event {pallet}.{event_name} fields must map names to type strings")
            signatures[pallet][event_name] = dict(fields)
    return signatures


def _malformed(index: int, detail: str) -> EventIssue:
    return EventIssue(
        index=index, kind="malformed_event", pallet=None, event_name=None, field=None,
        severity="breaking", detail=f"Event #{index} {detail}",
    )


def _replay_event(
    index: int,
    event: Any,
    signatures: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> list[EventIssue]:
    if not isinstance(event, Mapping):
        return [_malformed(index, f"must be a mapping, got {type(event).__name__}.")]
    pallet, event_name = event.get("pallet"), event.get("event_name")
    if not isinstance(pallet, str) or not pallet:
        return [_malformed(index, "must have a non-empty string pallet.")]
    if not isinstance(event_name, str) or not event_name:
        return [_malformed(index, "must have a non-empty string event_name.")]
    fields = event.get("fields")
    if fields is None:
        fields = {}
    if not isinstance(fields, Mapping) or not all(isinstance(name, str) for name in fields):
        return [_malformed(index, "fields must be a mapping keyed by field name.")]

    def issue(kind: str, field: str | None, detail: str, severity: str = "breaking") -> EventIssue:
        return EventIssue(
            index=index, kind=kind, pallet=pallet, event_name=event_name, field=field,
            severity=severity, detail=detail,
        )

    qualified = f"{pallet}.{event_name}"
    if pallet not in signatures:
        return [issue("pallet_missing", None, f"Pallet {pallet} is not in the target runtime.")]
    if event_name not in signatures[pallet]:
        return [issue("event_removed", None, f"Event {qualified} is not in the target runtime.")]

    expected = signatures[pallet][event_name]
    missing = sorted(set(expected) - set(fields))
    unexpected = sorted(set(fields) - set(expected))
    issues: list[EventIssue] = []
    if len(missing) == 1 and len(unexpected) == 1:
        # A single swapped field name is reported as a rename rather than two unrelated issues.
        issues.append(issue(
            "field_renamed", missing[0],
            f"Field {qualified}.{unexpected[0]} appears renamed to {missing[0]}.",
        ))
    else:
        issues.extend(
            issue("field_missing", name, f"Required field {qualified}.{name} is missing.")
            for name in missing
        )
        issues.extend(
            issue("field_unexpected", name, f"Field {qualified}.{name} is not in the target runtime.", "info")
            for name in unexpected
        )
    for name in sorted(set(expected) & set(fields)):
        if not _value_matches(fields[name], expected[name]):
            issues.append(issue(
                "type_mismatch", name,
                f"Field {qualified}.{name} expected {expected[name]}, got {type(fields[name]).__name__}.",
            ))
    return issues


def replay_events_against_snapshot(
    events: Iterable[Mapping[str, Any]],
    snapshot: Mapping[str, Any],
) -> list[EventIssue]:
    """Validate archived chain events against the event signatures in a runtime snapshot.

    Issues are ordered by event position, then field-level issues by sorted field name, so
    identical inputs always yield identical output. Malformed events become
    ``malformed_event`` issues; a malformed snapshot or non-iterable ``events`` raises ValueError.
    """
    signatures = _event_signatures(snapshot)
    if isinstance(events, (str, bytes, Mapping)) or not isinstance(events, Iterable):
        raise ValueError(f"events must be an iterable of mappings, got {type(events).__name__}")
    issues: list[EventIssue] = []
    for index, event in enumerate(events):
        issues.extend(_replay_event(index, event, signatures))
    return issues
