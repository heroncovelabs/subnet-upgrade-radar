"""Classify protocol changes into deterministic impact classes (stdlib only).

Each change is a mapping (or object) with a declared ``kind`` (e.g. ``call_removed``),
optional ``surface``/``surfaces`` naming what it touches (e.g. ``extrinsic``,
``storage``, ``rpc``, ``axon``) and an optional ``id``. The impact class comes from
the kind's base class; a risky change that touches a consumer-facing surface is
escalated to breaking. Identical input always yields identical output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

NONE = "none"
COMPATIBLE = "compatible"
RISKY = "risky"
BREAKING = "breaking"

IMPACT_ORDER = (NONE, COMPATIBLE, RISKY, BREAKING)

KIND_IMPACT: dict[str, str] = {
    "call_removed": BREAKING,
    "call_renamed": BREAKING,
    "call_signature_changed": BREAKING,
    "call_index_shifted": BREAKING,
    "storage_removed": BREAKING,
    "storage_type_changed": BREAKING,
    "event_removed": BREAKING,
    "error_removed": BREAKING,
    "rpc_removed": BREAKING,
    "protocol_version_bumped": BREAKING,
    "default_changed": RISKY,
    "constant_changed": RISKY,
    "behavior_changed": RISKY,
    "call_deprecated": RISKY,
    "rpc_changed": RISKY,
    "fee_changed": RISKY,
    "call_added": COMPATIBLE,
    "storage_added": COMPATIBLE,
    "event_added": COMPATIBLE,
    "error_added": COMPATIBLE,
    "rpc_added": COMPATIBLE,
    "docs_changed": NONE,
    "metadata_cosmetic": NONE,
}

# Surfaces consumers depend on directly; a risky change touching one becomes breaking.
CONSUMER_SURFACES = frozenset({"extrinsic", "storage", "rpc", "axon", "sdk", "consensus"})
UNKNOWN_KIND_IMPACT = RISKY


@dataclass(frozen=True)
class ImpactClassification:
    change_id: str
    kind: str
    surfaces: tuple[str, ...]
    impact: str
    reason: str


def _get(change: Any, key: str) -> Any:
    if isinstance(change, Mapping):
        return change.get(key)
    return getattr(change, key, None)


def _norm(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip().lower()


def _surfaces(change: Any) -> tuple[str, ...]:
    raw = _get(change, "surfaces")
    if raw is None:
        raw = _get(change, "surface")
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise ValueError("surfaces must be a string or a list of strings")
    return tuple(sorted({_norm(s, "surface") for s in raw}))


def _classify_one(change: Any, position: int) -> ImpactClassification:
    kind = _norm(_get(change, "kind"), f"change {position} kind")
    surfaces = _surfaces(change)
    raw_id = _get(change, "id")
    change_id = str(raw_id) if raw_id not in (None, "") else f"change-{position}"

    impact = KIND_IMPACT.get(kind)
    if impact is None:
        impact = UNKNOWN_KIND_IMPACT
        reason = f"unknown kind {kind!r}; assumed {impact}"
    else:
        reason = f"kind {kind!r} is {impact}"
    touched = [s for s in surfaces if s in CONSUMER_SURFACES]
    if impact == RISKY and touched:
        impact = BREAKING
        reason += f"; escalated by surface {touched[0]!r}"
    return ImpactClassification(change_id, kind, surfaces, impact, reason)


def classifyProtocolChangeImpact(changes: Iterable[Any]) -> dict[str, Any]:
    """Return ``{"classifications": [...], "summary": {...}}`` for the given changes."""
    if changes is None or isinstance(changes, (str, bytes, Mapping)):
        raise ValueError("changes must be an iterable of change records")
    items = [_classify_one(c, i) for i, c in enumerate(changes)]
    counts = {name: 0 for name in IMPACT_ORDER}
    for item in items:
        counts[item.impact] += 1
    overall = NONE
    for name in IMPACT_ORDER:
        if counts[name]:
            overall = name
    summary = {
        "total": len(items),
        "counts": counts,
        "overall": overall,
        "breaking": counts[BREAKING] > 0,
        "breaking_ids": [i.change_id for i in items if i.impact == BREAKING],
    }
    return {"classifications": items, "summary": summary}


__all__ = ["ImpactClassification", "classifyProtocolChangeImpact"]
