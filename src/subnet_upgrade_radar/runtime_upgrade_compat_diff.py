"""Runtime-upgrade compatibility diff and upstream PR reproducer (stdlib only).

Both snapshots are nested mappings describing Subtensor runtime metadata.  A
typical snapshot looks like::

    {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": ["set_weights", "burned_register"],
                "storage": {
                    "SubnetEmissionWeights": "Vec<u16>",
                    "TotalStake": "u64",
                },
            }
        },
    }

:func:`diff_runtime_compat` walks the two snapshots and emits exactly one
:class:`CompatFinding` per leaf path that was added, removed or changed.  Leaf
paths are dotted strings such as

* ``spec_version`` -- scalar root fields
* ``pallets.SubtensorModule.calls.set_weights`` -- one call (list or mapping form)
* ``pallets.SubtensorModule.storage.SubnetEmissionWeights`` -- one storage key
* ``pallets.NewPallet.storage`` -- a whole section added or removed at once

Both the list and mapping spellings of a pallet's ``calls`` and ``storage`` are
understood:

* ``calls`` -- a list of call names (``["set_weights", "burned_register"]``),
  a list of mappings with a ``name`` (plus optional signature keys such as
  ``args``), or a mapping of call name to its signature (an argument type list
  or a nested mapping).
* ``storage`` -- a mapping of storage key to its value type string, or a list
  of mappings with a ``name`` (plus optional ``type``).

Severity rules:

* ``breaking`` -- a storage type changed or was removed, a call signature
  changed or was removed, or any other existing leaf was removed or changed.
* ``additive`` -- a new call, a new storage key, or another new leaf appeared.
  A section that is absent on one side and empty on the other is treated as
  equivalent and reports nothing.

Mappings are joined key by key; lists of plain values are compared as a whole
leaf, while lists of mappings (or lists whose elements line up by length) are
joined position by position with a numeric path segment.  Values are normalised
so identical data compares equal regardless of mapping order.  Findings are
returned sorted by ``(path, severity, before, after)`` and the renderer sorts
its input the same way, so output never depends on input order, the clock or
the environment.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "CompatFinding",
    "SEVERITY_ADDITIVE",
    "SEVERITY_BREAKING",
    "diff_runtime_compat",
    "render_upstream_pr_reproducer",
]

SEVERITY_BREAKING = "breaking"
SEVERITY_ADDITIVE = "additive"

_MISSING = object()
# Call and storage sections whose items are normalised to ``{name: value}``
# mappings even when the snapshot spells them as a list.
_NAMED_SECTIONS = frozenset({"calls", "storage"})
_SIGNATURE_KEYS = (
    "args",
    "arguments",
    "params",
    "parameters",
    "inputs",
    "signature",
    "call_args",
    "call_index",
    "index",
)


@dataclass(frozen=True)
class CompatFinding:
    """One leaf-level difference between two runtime metadata snapshots."""

    path: str
    before: Any
    after: Any
    severity: str


def _normalise(value: Any) -> Any:
    """Return a plain, JSON-serialisable copy of ``value`` that ignores mapping order."""
    if isinstance(value, Mapping):
        return {
            str(key): _normalise(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_normalise(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _is_empty_container(value: Any) -> bool:
    return isinstance(value, (Mapping, list, tuple, set, frozenset)) and len(value) == 0


def _items(value: Any) -> dict[str, Any] | None:
    """Return a mapping view of a named section given as a mapping or a list."""
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if not _is_sequence(value):
        return None
    items: dict[str, Any] = {}
    for entry in value:
        if isinstance(entry, str) and entry.strip():
            items[entry.strip()] = True
        elif isinstance(entry, Mapping):
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                return None
            name = name.strip()
            rest = {key: item for key, item in entry.items() if key != "name"}
            if not rest:
                items[name] = True
            elif len(rest) == 1 and next(iter(rest)) in _SIGNATURE_KEYS:
                items[name] = rest[next(iter(rest))]
            elif "args" in rest:
                items[name] = rest["args"]
            elif len(rest) == 1 and "type" in rest:
                items[name] = rest["type"]
            else:
                items[name] = rest
        else:
            return None
    return items


def _as_section(name: str, value: Any) -> Any:
    if name in _NAMED_SECTIONS and value is not _MISSING:
        view = _items(value)
        if view is not None:
            return view
    return value


def _entry_has_mapping(value: Any) -> bool:
    if isinstance(value, Mapping):
        return True
    return _is_sequence(value) and any(isinstance(entry, Mapping) for entry in value)


def _walk_seq(before: Any, after: Any, path: str, out: list[CompatFinding]) -> None:
    width = max(len(before), len(after))
    for position in range(width):
        child_path = f"{path}.{position}" if path else str(position)
        child_before = before[position] if position < len(before) else _MISSING
        child_after = after[position] if position < len(after) else _MISSING
        _walk(child_before, child_after, child_path, out)


def _walk(
    before: Any,
    after: Any,
    path: str,
    out: list[CompatFinding],
) -> None:
    if before is _MISSING:
        if _is_empty_container(after):
            return
        out.append(
            CompatFinding(path=path, before=None, after=_normalise(after), severity=SEVERITY_ADDITIVE)
        )
        return
    if after is _MISSING:
        if _is_empty_container(before):
            return
        out.append(
            CompatFinding(path=path, before=_normalise(before), after=None, severity=SEVERITY_BREAKING)
        )
        return

    if isinstance(before, Mapping) and isinstance(after, Mapping):
        for key in sorted(set(before) | set(after), key=str):
            name = str(key)
            child_path = f"{path}.{name}" if path else name
            _walk(
                _as_section(name, before.get(key, _MISSING)),
                _as_section(name, after.get(key, _MISSING)),
                child_path,
                out,
            )
        return

    before_seq = _is_sequence(before)
    after_seq = _is_sequence(after)
    if before_seq and after_seq:
        if _entry_has_mapping(before) or _entry_has_mapping(after):
            _walk_seq(before, after, path, out)
            return
        if len(before) == len(after):
            _walk_seq(before, after, path, out)
            return
        # Plain lists of different widths: compare them as one leaf value.
    elif before_seq != after_seq:
        sequence = before if before_seq else after
        other = after if before_seq else before
        if _entry_has_mapping(sequence) and (isinstance(other, Mapping) or other is None):
            # One side lists named entries, the other names them in a mapping.
            view = _items(sequence)
            if view is not None:
                if before_seq:
                    before, after = view, other
                else:
                    before, after = other, view
                _walk(before, after, path, out)
                return

    before_norm = _normalise(before)
    after_norm = _normalise(after)
    if before_norm == after_norm:
        return
    out.append(
        CompatFinding(path=path, before=before_norm, after=after_norm, severity=SEVERITY_BREAKING)
    )


def _sort_key(finding: CompatFinding) -> tuple[str, str, str, str]:
    return (
        finding.path,
        finding.severity,
        json.dumps(finding.before, sort_keys=True, default=str),
        json.dumps(finding.after, sort_keys=True, default=str),
    )


def diff_runtime_compat(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> list[CompatFinding]:
    """Return one :class:`CompatFinding` per added, removed or changed leaf path.

    ``before`` and ``after`` are nested mappings describing runtime metadata
    (``spec_version`` and ``pallets`` with ``storage`` and ``calls``).  Paths are
    dotted, for example ``pallets.SubtensorModule.calls.set_weights``.  Breaking
    changes cover changed or removed storage types and call signatures; additive
    changes cover new calls, new storage keys and other new leaves.  The result
    is sorted by path so identical inputs always yield identical output.
    """
    if before is None:
        before = {}
    if after is None:
        after = {}
    if not isinstance(before, Mapping):
        raise ValueError("before must be a mapping")
    if not isinstance(after, Mapping):
        raise ValueError("after must be a mapping")
    findings: list[CompatFinding] = []
    _walk(before, after, "", findings)
    return sorted(findings, key=_sort_key)


def _coerce_finding(raw: Any, index: int) -> CompatFinding:
    context = f"findings[{index}]"
    if isinstance(raw, CompatFinding):
        finding = raw
    elif isinstance(raw, Mapping):
        missing = [name for name in ("path", "before", "after", "severity") if name not in raw]
        if missing:
            raise ValueError(f"{context} is missing required keys: {', '.join(missing)}")
        finding = CompatFinding(
            path=raw["path"],
            before=raw["before"],
            after=raw["after"],
            severity=raw["severity"],
        )
    else:
        raise ValueError(f"{context} must be a CompatFinding or mapping")
    if not isinstance(finding.path, str) or not finding.path.strip():
        raise ValueError(f"{context} path must be a non-empty string")
    if not isinstance(finding.severity, str) or not finding.severity.strip():
        raise ValueError(f"{context} severity must be a non-empty string")
    return finding


def _single_line(value: str) -> str:
    return " ".join(str(value).split())


def _json_block(value: Any) -> list[str]:
    rendered = json.dumps(_normalise(value), indent=2, sort_keys=True, ensure_ascii=True, default=str)
    return ["```json", rendered, "```"]


def render_upstream_pr_reproducer(
    findings: Iterable[CompatFinding | Mapping[str, Any]] | None,
    title: str,
) -> str:
    """Render deterministic Markdown that reproduces the compatibility findings.

    The document starts with ``# <title>`` and lists every finding with its
    path, severity and before/after values in separate fenced ``json`` blocks.
    Findings are ordered by ``(path, severity, before, after)`` so the output
    does not depend on the order the findings were supplied in.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    heading = _single_line(title)
    if findings is None:
        findings = []
    if isinstance(findings, (str, bytes, Mapping)) or not isinstance(findings, Iterable):
        raise ValueError("findings must be a sequence of CompatFinding objects or mappings")
    parsed = [_coerce_finding(raw, index) for index, raw in enumerate(findings)]
    ordered = sorted(parsed, key=_sort_key)

    breaking = sum(1 for item in ordered if item.severity == SEVERITY_BREAKING)
    additive = sum(1 for item in ordered if item.severity == SEVERITY_ADDITIVE)
    lines: list[str] = [
        f"# {heading}",
        "",
        f"- Findings: {len(ordered)}",
        f"- Breaking: {breaking}",
        f"- Additive: {additive}",
    ]
    if not ordered:
        lines += ["", "No compatibility findings; the runtime metadata snapshots are equivalent."]
    for number, finding in enumerate(ordered, start=1):
        lines += [
            "",
            f"## {number}. `{finding.path}`",
            "",
            f"- Path: `{finding.path}`",
            f"- Severity: **{finding.severity}**",
            "",
            "### Before",
            "",
            *_json_block(finding.before),
            "",
            "### After",
            "",
            *_json_block(finding.after),
        ]
    return "\n".join(lines) + "\n"
