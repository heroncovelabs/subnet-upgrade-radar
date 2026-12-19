"""Static HTML site for the Bittensor Capability Map (stdlib only).

:func:`build_capability_site` turns a capability map mapping into a mapping of
site-relative paths to HTML documents, one page per view plus an index:

* ``index.html``: overview linking every view with its record count.
* ``capability-stack.html``: capabilities grouped by stack layer.
* ``interface-directory.html``: interfaces (APIs, synapses, SDKs) per subnet.
* ``integration-map.html``: source -> target integration edges.
* ``requests-for-capabilities.html``: open and closed capability requests.
* ``evidence-and-changes.html``: dated evidence and change log, newest first.

The input mapping uses the keys ``capabilities``, ``interfaces``,
``integrations``, ``requests`` and ``evidence``; each holds a list of mappings
(missing keys mean an empty view). Every value is HTML-escaped, including
attribute values, and only ``http(s)`` URLs are ever emitted as links. Rows are
sorted, no wall-clock input is used, and repeated builds are byte-identical.
:func:`write_capability_site` writes the pages into a directory.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from html import escape
from pathlib import Path
from typing import Any

__all__ = ["VIEWS", "build_capability_site", "write_capability_site"]

DEFAULT_TITLE = "Bittensor Capability Map"
UNASSIGNED_LAYER = "Unassigned"

_SAFE_LINK = re.compile(r"^https?://\S+$", re.IGNORECASE)

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:960px;\
padding:1.5rem;color:#1f2328;background:#fff}
nav a{margin-right:.75rem}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}"""


def _text(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if value is None:
        return ""
    return str(value).strip()


def _cell(value: str) -> str:
    return f"<td>{escape(value)}</td>"


def _link_cell(url: str) -> str:
    if _SAFE_LINK.match(url):
        return f'<td><a href="{escape(url)}">{escape(url)}</a></td>'
    return _cell(url)


def _list_cell(record: Mapping[str, Any], key: str) -> str:
    values = record.get(key) or []
    if isinstance(values, str):
        values = [values]
    return _cell(", ".join(sorted(str(v).strip() for v in values)))


def _records(data: Mapping[str, Any], key: str, required: tuple[str, ...]) -> list[Mapping[str, Any]]:
    items = data.get(key) or []
    if isinstance(items, (str, bytes, Mapping)):
        raise ValueError(f"{key} must be a list of mappings")
    records = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{key}[{index}] must be a mapping")
        for field in required:
            if not _text(item, field):
                raise ValueError(f"{key}[{index}] is missing required field {field!r}")
        records.append(item)
    return records


def _table(headers: list[str], rows: list[str], empty: str) -> list[str]:
    if not rows:
        return [f"<p>{escape(empty)}</p>"]
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    return ["<table>", f"<thead><tr>{head}</tr></thead>", "<tbody>", *rows, "</tbody>", "</table>"]


def _render_capability_stack(data: Mapping[str, Any]) -> list[str]:
    records = _records(data, "capabilities", ("id", "name"))
    layers: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        layers.setdefault(_text(record, "layer") or UNASSIGNED_LAYER, []).append(record)
    if not layers:
        return ["<p>No capabilities recorded.</p>"]
    body: list[str] = []
    for layer in sorted(layers):
        rows = [
            "<tr>"
            + _cell(_text(r, "id"))
            + _cell(_text(r, "name"))
            + _cell(_text(r, "subnet"))
            + _cell(_text(r, "status"))
            + _cell(_text(r, "summary"))
            + "</tr>"
            for r in sorted(layers[layer], key=lambda r: (_text(r, "name"), _text(r, "id")))
        ]
        body.append(f"<h2>{escape(layer)}</h2>")
        body += _table(["ID", "Capability", "Subnet", "Status", "Summary"], rows, "")
    return body


def _render_interface_directory(data: Mapping[str, Any]) -> list[str]:
    records = _records(data, "interfaces", ("name",))
    records.sort(key=lambda r: (_text(r, "subnet"), _text(r, "name"), _text(r, "kind")))
    rows = [
        "<tr>"
        + _cell(_text(r, "name"))
        + _cell(_text(r, "kind"))
        + _cell(_text(r, "subnet"))
        + _cell(_text(r, "endpoint"))
        + _list_cell(r, "capabilities")
        + _link_cell(_text(r, "docs_url"))
        + "</tr>"
        for r in records
    ]
    return _table(
        ["Interface", "Kind", "Subnet", "Endpoint", "Capabilities", "Docs"],
        rows,
        "No interfaces recorded.",
    )


def _render_integration_map(data: Mapping[str, Any]) -> list[str]:
    records = _records(data, "integrations", ("source", "target"))
    records.sort(key=lambda r: (_text(r, "source"), _text(r, "target"), _text(r, "kind")))
    rows = [
        "<tr>"
        + _cell(_text(r, "source"))
        + "<td>&rarr;</td>"
        + _cell(_text(r, "target"))
        + _cell(_text(r, "kind"))
        + _cell(_text(r, "description"))
        + "</tr>"
        for r in records
    ]
    return _table(
        ["Source", "", "Target", "Kind", "Description"], rows, "No integrations recorded."
    )


def _render_requests(data: Mapping[str, Any]) -> list[str]:
    records = _records(data, "requests", ("title",))
    # Open requests first, then by title.
    records.sort(key=lambda r: (_text(r, "status").lower() != "open", _text(r, "title")))
    rows = [
        "<tr>"
        + _cell(_text(r, "title"))
        + _cell(_text(r, "status") or "open")
        + _cell(_text(r, "requested_by"))
        + _list_cell(r, "capabilities")
        + _cell(_text(r, "description"))
        + "</tr>"
        for r in records
    ]
    return _table(
        ["Request", "Status", "Requested by", "Capabilities", "Description"],
        rows,
        "No requests for capabilities.",
    )


def _render_evidence(data: Mapping[str, Any]) -> list[str]:
    records = _records(data, "evidence", ("date", "summary"))
    # Newest first; ISO-8601 dates sort lexically.
    records.sort(key=lambda r: (_text(r, "date"), _text(r, "subject"), _text(r, "summary")))
    records.reverse()
    rows = [
        "<tr>"
        + _cell(_text(r, "date"))
        + _cell(_text(r, "subject"))
        + _cell(_text(r, "kind"))
        + _cell(_text(r, "summary"))
        + _link_cell(_text(r, "source_url"))
        + "</tr>"
        for r in records
    ]
    return _table(
        ["Date", "Subject", "Kind", "Summary", "Source"], rows, "No evidence or changes recorded."
    )


# (path, heading, data key, renderer) for every view, in navigation order.
VIEWS: tuple[tuple[str, str, str, Callable[[Mapping[str, Any]], list[str]]], ...] = (
    ("capability-stack.html", "Capability Stack", "capabilities", _render_capability_stack),
    ("interface-directory.html", "Interface Directory", "interfaces", _render_interface_directory),
    ("integration-map.html", "Integration Map", "integrations", _render_integration_map),
    ("requests-for-capabilities.html", "Requests for Capabilities", "requests", _render_requests),
    ("evidence-and-changes.html", "Evidence & Changes", "evidence", _render_evidence),
)


def _nav() -> str:
    links = ['<a href="index.html">Overview</a>']
    links += [f'<a href="{path}">{escape(heading)}</a>' for path, heading, _, _ in VIEWS]
    return f"<nav>{''.join(links)}</nav>"


def _page(title: str, heading: str, body: list[str]) -> str:
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        _nav(),
        f"<h1>{escape(heading)}</h1>",
        *body,
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def build_capability_site(
    data: Mapping[str, Any], *, title: str = DEFAULT_TITLE, generated_at: str | None = None
) -> dict[str, str]:
    """Render every Capability Map view; return ``{path: html}`` sorted by path.

    ``generated_at`` is an optional caller-supplied timestamp shown on the index.
    Raises ``ValueError`` for malformed input.
    """
    if not isinstance(data, Mapping):
        raise ValueError("capability map data must be a mapping")
    title = title.strip() or DEFAULT_TITLE
    files: dict[str, str] = {}
    index_rows = []
    for path, heading, key, render in VIEWS:
        files[path] = _page(f"{heading} - {title}", heading, render(data))
        count = len(data.get(key) or [])
        index_rows.append(
            f'<tr><td><a href="{path}">{escape(heading)}</a></td><td>{count}</td></tr>'
        )
    index_body = []
    if generated_at:
        index_body.append(f"<p>Updated: {escape(generated_at)}</p>")
    index_body += _table(["View", "Records"], index_rows, "")
    files["index.html"] = _page(title, title, index_body)
    return dict(sorted(files.items()))


def write_capability_site(
    data: Mapping[str, Any],
    out_dir: str | Path,
    *,
    title: str = DEFAULT_TITLE,
    generated_at: str | None = None,
) -> list[Path]:
    """Build the site and write it into ``out_dir``; return the written paths."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in build_capability_site(data, title=title, generated_at=generated_at).items():
        target = root / name
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written
