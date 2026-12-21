"""Dead-letter root cause grouper.

Pure stdlib. Groups dead-letter entries by root cause and classifies each as
``transient`` (infra errors such as HTTP 503 or timeouts, worth retrying) or
``permanent`` (schema/contract errors, needing a fix), else ``unknown``.

Permanent signals take precedence over transient ones, since a contract
violation will not heal by retrying.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

__all__ = ["classify_error", "group_dead_letters", "TRANSIENT", "PERMANENT", "UNKNOWN"]

TRANSIENT = "transient"
PERMANENT = "permanent"
UNKNOWN = "unknown"

_TRANSIENT_STATUS = {429, 502, 503, 504}
_PERMANENT_STATUS = {400, 404, 409, 410, 415, 422}

_PERMANENT_RULES = (
    ("schema_validation", re.compile(r"schema|validation|invalid field|missing (required )?field", re.I)),
    ("contract_violation", re.compile(r"contract|incompatible|unsupported version|breaking change", re.I)),
    ("type_mismatch", re.compile(r"type ?error|type mismatch|cannot decode|decode error|malformed|parse error", re.I)),
)
_TRANSIENT_RULES = (
    ("timeout", re.compile(r"time(d)?[ -]?out|deadline exceeded", re.I)),
    ("service_unavailable", re.compile(r"\b503\b|service unavailable|unavailable", re.I)),
    ("connection_error", re.compile(r"connection (reset|refused|closed)|broken pipe|temporar", re.I)),
)


def _status_of(entry: Mapping[str, Any]) -> int | None:
    value = entry.get("status")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def classify_error(entry: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(category, cause)`` for one dead-letter entry."""
    if not isinstance(entry, Mapping):
        raise TypeError("entry must be a mapping")
    message = str(entry.get("error", "") or "")
    for cause, rx in _PERMANENT_RULES:
        if rx.search(message):
            return PERMANENT, cause
    status = _status_of(entry)
    if status in _PERMANENT_STATUS:
        return PERMANENT, f"http_{status}"
    if status in _TRANSIENT_STATUS:
        return TRANSIENT, "timeout" if status == 504 else f"http_{status}"
    for cause, rx in _TRANSIENT_RULES:
        if rx.search(message):
            return TRANSIENT, cause
    return UNKNOWN, "unclassified"


def group_dead_letters(entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Group entries by (category, cause); output is deterministic."""
    groups: dict[tuple[str, str], list[Any]] = {}
    total = 0
    for entry in entries:
        key = classify_error(entry)
        groups.setdefault(key, []).append(entry.get("id"))
        total += 1
    order = {TRANSIENT: 0, PERMANENT: 1, UNKNOWN: 2}
    ordered = sorted(groups.items(), key=lambda kv: (order[kv[0][0]], -len(kv[1]), kv[0][1]))
    out_groups = [
        {"category": cat, "cause": cause, "count": len(ids), "ids": sorted(ids, key=str)}
        for (cat, cause), ids in ordered
    ]
    counts = {TRANSIENT: 0, PERMANENT: 0, UNKNOWN: 0}
    for g in out_groups:
        counts[g["category"]] += g["count"]
    return {
        "total": total,
        "counts": counts,
        "retryable": counts[TRANSIENT],
        "groups": out_groups,
    }
