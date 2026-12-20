"""Hyperparameter snapshot diffing for subnet upgrades (stdlib only).

Snapshots are mappings from hyperparameter name (a non-empty string) to a
JSON-like value: ``None``, ``bool``, ``int``, ``float``, ``str``, or nested
lists, tuples, sets, frozensets and string-keyed mappings of those.

:func:`reportHyperparamChanges` compares a ``before`` and an ``after``
snapshot and returns a :class:`HyperparamChangeReport` holding one
:class:`HyperparamChange` per differing key:

* ``kind`` is ``"added"`` when the key only exists in ``after``,
  ``"removed"`` when it only exists in ``before`` and ``"modified"`` when the
  renderings of both values differ;
* ``before`` / ``after`` hold the canonical rendering of each value (``None``
  when the key is absent on that side).

Values are rendered as compact JSON with sorted mapping keys, and sets
rendered as sorted lists, so the output never depends on insertion order.
Because comparison uses those renderings, ``1``, ``1.0`` and ``True`` count
as different values.  Changes are ordered by key.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "HyperparamChange",
    "HyperparamChangeReport",
    "renderHyperparamValue",
    "reportHyperparamChanges",
]

KIND_ADDED = "added"
KIND_REMOVED = "removed"
KIND_MODIFIED = "modified"


@dataclass(frozen=True)
class HyperparamChange:
    """One hyperparameter that differs between two snapshots."""

    key: str
    kind: str
    before: str | None
    after: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HyperparamChangeReport:
    """All changes between two snapshots plus per-kind counts."""

    changes: tuple[HyperparamChange, ...]
    summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "summary": dict(self.summary),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _canonical(value: Any) -> Any:
    """Return a JSON-serialisable, order-independent form of ``value``."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"non-finite float {value!r} cannot be rendered")
        return value
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"nested mapping keys must be strings, got {type(key).__name__}")
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=_dump)
    raise TypeError(f"unsupported hyperparameter value type {type(value).__name__}")


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def renderHyperparamValue(value: Any) -> str:
    """Render ``value`` deterministically as compact, key-sorted JSON.

    Raises ``TypeError`` for unsupported types and ``ValueError`` for NaN or
    infinite floats.
    """
    return _dump(_canonical(value))


def _render_snapshot(snapshot: Mapping[str, Any], name: str) -> dict[str, str]:
    """Validate ``snapshot`` and return ``{key: rendering}``."""
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(snapshot).__name__}")
    rendered: dict[str, str] = {}
    for key, value in snapshot.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} hyperparameter names must be non-empty strings, got {key!r}")
        rendered[key] = renderHyperparamValue(value)
    return rendered


def reportHyperparamChanges(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> HyperparamChangeReport:
    """Diff two hyperparameter snapshots.

    The summary counts ``added``, ``removed``, ``modified`` and ``unchanged``
    keys, with ``total`` being the number of changes.  Raises ``TypeError``
    for non-mapping snapshots or unsupported values and ``ValueError`` for
    empty or non-string names and non-finite floats.
    """
    old = _render_snapshot(before, "before")
    new = _render_snapshot(after, "after")
    changes: list[HyperparamChange] = []
    unchanged = 0
    for key in sorted(old.keys() | new.keys()):
        if key not in old:
            changes.append(
                HyperparamChange(key, KIND_ADDED, None, new[key], f"{key} added with {new[key]}.")
            )
        elif key not in new:
            changes.append(
                HyperparamChange(
                    key, KIND_REMOVED, old[key], None, f"{key} removed (was {old[key]})."
                )
            )
        elif old[key] != new[key]:
            changes.append(
                HyperparamChange(
                    key,
                    KIND_MODIFIED,
                    old[key],
                    new[key],
                    f"{key} changed from {old[key]} to {new[key]}.",
                )
            )
        else:
            unchanged += 1
    summary = {kind: 0 for kind in (KIND_ADDED, KIND_REMOVED, KIND_MODIFIED)}
    for change in changes:
        summary[change.kind] += 1
    summary["unchanged"] = unchanged
    summary["total"] = len(changes)
    return HyperparamChangeReport(changes=tuple(changes), summary=summary)
