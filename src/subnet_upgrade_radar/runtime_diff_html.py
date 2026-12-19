"""Standalone side-by-side HTML diff of Finney runtime extrinsics and storage (stdlib only).

Each metadata snapshot is a mapping with an optional ``spec_version`` and a
``pallets`` mapping of pallet name to a body with these optional keys:

* ``calls``: a list of extrinsic names, or a mapping of extrinsic name to its
  signature. A signature is a string, ``None``, or a sequence of arguments where
  each argument is a type string, a ``(name, type)`` pair or a
  ``{"name": ..., "type": ...}`` mapping.
* ``storage``: a mapping of storage item name to its value type string.

:func:`diff_runtime_items` classifies every extrinsic and storage item as
``added``, ``removed`` or ``changed`` (signature/type differs); unchanged items
are omitted. :func:`render_runtime_diff_html` renders those rows as a single HTML
page with a "before" and an "after" column. The page has no scripts, external
stylesheets or CDN references, every metadata value is HTML-escaped, and output
order never depends on input ordering, so identical inputs give identical pages.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any, Mapping, Optional, Sequence

__all__ = ["DiffRow", "diff_runtime_items", "render_runtime_diff_html"]

ADDED = "added"
REMOVED = "removed"
CHANGED = "changed"
STATUSES = (ADDED, REMOVED, CHANGED)

SECTIONS = (("extrinsics", "Extrinsics"), ("storage", "Storage items"))

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:1100px;\
padding:1.5rem;color:#1f2328;background:#fff}
h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0;table-layout:fixed}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}code{font-family:ui-monospace,monospace;font-size:.85em;word-break:break-all}
.summary span{display:inline-block;margin-right:1rem;font-weight:600}
tr.added .after{background:#dafbe1}tr.removed .before{background:#ffebe9}
tr.changed .before{background:#fff8c5}tr.changed .after{background:#fff8c5}
.empty{color:#6e7781}.status{font-weight:600;text-transform:uppercase;font-size:.8em}"""


@dataclass(frozen=True)
class DiffRow:
    """One differing item; ``before``/``after`` is ``None`` on the side it is absent from."""

    section: str  # "extrinsics" | "storage"
    status: str  # "added" | "removed" | "changed"
    pallet: str
    item: str
    before: Optional[str]
    after: Optional[str]


def _name(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} names must be non-empty strings")
    return value.strip()


def _format_arg(arg: Any, context: str) -> str:
    if isinstance(arg, str):
        return _name(arg, f"{context} argument type")
    if isinstance(arg, Mapping):
        name, type_name = arg.get("name"), arg.get("type")
    elif isinstance(arg, (list, tuple)) and len(arg) == 2:
        name, type_name = arg
    else:
        raise ValueError(f"{context} arguments must be strings, (name, type) pairs or mappings")
    return f"{_name(name, f'{context} argument')}: {_name(type_name, f'{context} argument type')}"


def _format_signature(signature: Any, context: str) -> str:
    if signature is None:
        return "()"
    if isinstance(signature, str):
        return signature.strip()
    if isinstance(signature, Sequence):
        return "(" + ", ".join(_format_arg(arg, context) for arg in signature) + ")"
    raise ValueError(f"{context} signature must be a string, None or a sequence of arguments")


def _parse_calls(calls: Any, context: str) -> dict[str, str]:
    if calls is None:
        return {}
    if isinstance(calls, Mapping):
        pairs = [
            (_name(name, f"{context} call"), _format_signature(sig, f"{context} call {name}"))
            for name, sig in calls.items()
        ]
    elif isinstance(calls, (list, tuple)):
        pairs = [(_name(name, f"{context} call"), "()") for name in calls]
    else:
        raise ValueError(f"{context} calls must be a list or a mapping of name to signature")
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError(f"{context} has duplicate call names")
    return parsed


def _parse_storage(storage: Any, context: str) -> dict[str, str]:
    if storage is None:
        return {}
    if not isinstance(storage, Mapping):
        raise ValueError(f"{context} storage must be a mapping of name to type")
    parsed: dict[str, str] = {}
    for name, type_name in storage.items():
        key = _name(name, f"{context} storage")
        if key in parsed:
            raise ValueError(f"{context} has duplicate storage names")
        parsed[key] = _name(type_name, f"{context} storage {key} type")
    return parsed


def _parse_snapshot(snapshot: Any, side: str) -> dict[str, dict[str, dict[str, str]]]:
    """Return ``{pallet: {"extrinsics": {...}, "storage": {...}}}`` for one snapshot."""
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"{side} metadata must be a mapping")
    pallets = snapshot.get("pallets")
    if pallets is None:
        return {}
    if not isinstance(pallets, Mapping):
        raise ValueError(f"{side} pallets must be a mapping")
    parsed: dict[str, dict[str, dict[str, str]]] = {}
    for name, body in pallets.items():
        pallet = _name(name, f"{side} pallet")
        context = f"{side} pallet {pallet}"
        if pallet in parsed:
            raise ValueError(f"{side} has duplicate pallet {pallet}")
        if body is None:
            body = {}
        if not isinstance(body, Mapping):
            raise ValueError(f"{context} must be a mapping")
        parsed[pallet] = {
            "extrinsics": _parse_calls(body.get("calls"), context),
            "storage": _parse_storage(body.get("storage"), context),
        }
    return parsed


def diff_runtime_items(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[DiffRow]:
    """Return added, removed and changed extrinsics and storage items, sorted deterministically."""
    old = _parse_snapshot(before, "before")
    new = _parse_snapshot(after, "after")
    rows: list[DiffRow] = []
    for section, _ in SECTIONS:
        for pallet in sorted(set(old) | set(new)):
            old_items = old.get(pallet, {}).get(section, {})
            new_items = new.get(pallet, {}).get(section, {})
            for item in sorted(set(old_items) | set(new_items)):
                was, now = old_items.get(item), new_items.get(item)
                if was is None:
                    status = ADDED
                elif now is None:
                    status = REMOVED
                elif was != now:
                    status = CHANGED
                else:
                    continue
                rows.append(DiffRow(section, status, pallet, item, was, now))
    return rows


def _cell(side: str, pallet: str, item: str, value: Optional[str]) -> str:
    if value is None:
        return f'<td class="{side} empty">&mdash;</td>'
    return f'<td class="{side}"><code>{escape(f"{pallet}.{item}")} {escape(value)}</code></td>'


def _section_html(title: str, rows: list[DiffRow]) -> str:
    if not rows:
        return f'<h2>{title}</h2>\n<p class="empty">No differences.</p>'
    body = "\n".join(
        f'<tr class="{row.status}"><td class="status">{row.status}</td>'
        f"{_cell('before', row.pallet, row.item, row.before)}"
        f"{_cell('after', row.pallet, row.item, row.after)}</tr>"
        for row in rows
    )
    return (
        f"<h2>{title}</h2>\n<table>\n"
        '<colgroup><col style="width:7rem"><col><col></colgroup>\n'
        "<thead><tr><th>Status</th><th>Before</th><th>After</th></tr></thead>\n"
        f"<tbody>\n{body}\n</tbody>\n</table>"
    )


def _spec_label(snapshot: Mapping[str, Any]) -> str:
    spec = snapshot.get("spec_version")
    return "unknown" if spec is None else escape(str(spec))


def render_runtime_diff_html(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    title: str = "Finney runtime diff",
) -> str:
    """Render a standalone side-by-side HTML page of the extrinsic and storage differences."""
    rows = diff_runtime_items(before, after)
    counts = {status: sum(row.status == status for row in rows) for status in STATUSES}
    summary = "".join(
        f'<span class="count-{status}">{status}: {counts[status]}</span>' for status in STATUSES
    )
    sections = "\n".join(
        _section_html(label, [row for row in rows if row.section == section])
        for section, label in SECTIONS
    )
    heading = escape(title)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{heading}</title>\n<style>\n{_STYLE}\n</style>\n</head>\n<body>\n"
        f"<h1>{heading}</h1>\n"
        f'<p class="specs">Spec {_spec_label(before)} &rarr; {_spec_label(after)}</p>\n'
        f'<p class="summary">{summary}</p>\n'
        f"{sections}\n</body>\n</html>\n"
    )
