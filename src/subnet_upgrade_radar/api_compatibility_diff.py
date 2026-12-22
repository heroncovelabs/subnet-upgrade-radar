"""Diff two subnet API inventories and classify each change (stdlib only).

An inventory is an iterable of :class:`ApiEndpoint` (or mappings with the same
keys: ``path``, ``method``, ``required_fields``, ``response_fields``). An
endpoint is identified by its ``(path, method)`` pair; the method is
case-insensitive.

Classification from a client's point of view:

* ``breaking``: endpoint removed, required request field added, response
  field removed.
* ``additive``: endpoint added, response field added.
* ``neutral``: required request field dropped (the contract is relaxed).

The result is sorted deterministically. No I/O is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

BREAKING = "breaking"
ADDITIVE = "additive"
NEUTRAL = "neutral"


@dataclass(frozen=True)
class ApiEndpoint:
    """One endpoint of a subnet API."""

    path: str
    method: str = "GET"
    required_fields: frozenset[str] = frozenset()
    response_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", str(self.method).strip().upper())
        object.__setattr__(self, "path", str(self.path).strip())
        object.__setattr__(self, "required_fields", frozenset(self.required_fields))
        object.__setattr__(self, "response_fields", frozenset(self.response_fields))


@dataclass(frozen=True)
class ApiChange:
    """A single classified difference between two inventories."""

    kind: str
    path: str
    method: str
    classification: str
    field: str | None = None
    detail: str = ""


def _coerce(item: Any) -> ApiEndpoint:
    if isinstance(item, ApiEndpoint):
        return item
    if isinstance(item, Mapping):
        return ApiEndpoint(
            path=item["path"],
            method=item.get("method", "GET"),
            required_fields=item.get("required_fields") or (),
            response_fields=item.get("response_fields") or (),
        )
    raise TypeError("inventory entries must be ApiEndpoint or mapping")


def _index(inventory: Iterable[Any] | None) -> dict[tuple[str, str], ApiEndpoint]:
    """Index by (path, method); duplicates are merged by union of fields."""
    out: dict[tuple[str, str], ApiEndpoint] = {}
    for item in inventory or ():
        ep = _coerce(item)
        key = (ep.path, ep.method)
        prev = out.get(key)
        if prev is not None:
            ep = ApiEndpoint(
                ep.path,
                ep.method,
                prev.required_fields | ep.required_fields,
                prev.response_fields | ep.response_fields,
            )
        out[key] = ep
    return out


def diff_api_compatibility(
    before: Iterable[Any] | None, after: Iterable[Any] | None
) -> list[ApiChange]:
    """Return the classified changes going from ``before`` to ``after``."""
    old, new = _index(before), _index(after)
    changes: list[ApiChange] = []
    for path, method in sorted(old.keys() | new.keys()):
        a, b = old.get((path, method)), new.get((path, method))
        label = f"{method} {path}"
        if b is None:
            changes.append(ApiChange("endpoint_removed", path, method, BREAKING,
                                     None, f"Endpoint {label} removed."))
            continue
        if a is None:
            changes.append(ApiChange("endpoint_added", path, method, ADDITIVE,
                                     None, f"Endpoint {label} added."))
            continue
        for f in sorted(b.required_fields - a.required_fields):
            changes.append(ApiChange("required_field_added", path, method, BREAKING,
                                     f, f"{label} now requires field {f}."))
        for f in sorted(a.required_fields - b.required_fields):
            changes.append(ApiChange("required_field_removed", path, method, NEUTRAL,
                                     f, f"{label} no longer requires field {f}."))
        for f in sorted(a.response_fields - b.response_fields):
            changes.append(ApiChange("response_field_removed", path, method, BREAKING,
                                     f, f"{label} response field {f} removed."))
        for f in sorted(b.response_fields - a.response_fields):
            changes.append(ApiChange("response_field_added", path, method, ADDITIVE,
                                     f, f"{label} response field {f} added."))
    return changes
