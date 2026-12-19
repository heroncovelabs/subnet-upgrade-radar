"""Static multi-subnet Finney compatibility matrix page (stdlib only).

:func:`render_subnet_matrix_html` renders one row per subnet ``SN1``..``SN128``
from a list of scan results. Each result is a mapping with:

* ``netuid`` (required): integer in ``1..MAX_NETUID``.
* ``status`` (required): one of ``STATUSES`` (case-insensitive).
* ``name`` (optional): subnet display name.
* ``last_scanned`` (optional): timezone-aware ``datetime`` or ISO-8601 string with
  an explicit offset (``Z`` or ``+HH:MM``); rendered in UTC.
* ``note`` (optional): free-text remark.

Subnets without a result are listed as ``unscanned``. Rows can be filtered by
status with pure-CSS radio toggles, so the page needs no scripts, external
stylesheets or CDN references; every value is HTML-escaped. The generator never
reads the clock: ``generated_at`` is supplied by the caller.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from typing import Any, Iterable, Mapping

MAX_NETUID = 128
STATUSES = ("compatible", "warning", "breaking")
UNSCANNED = "unscanned"
FILTERS = ("all", *STATUSES, UNSCANNED)

_LABELS = {
    "all": "All",
    "compatible": "Compatible",
    "warning": "Warning",
    "breaking": "Breaking",
    UNSCANNED: "Unscanned",
}
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

_FILTER_RULES = "\n".join(
    f"#filter-{status}:checked~table tbody tr:not(.row-{status}){{display:none}}"
    for status in FILTERS[1:]
)
_STYLE = f"""\
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:1100px;\
padding:1.5rem;color:#1f2328;background:#fff}}
h1{{font-size:1.6rem}}
.filters{{position:absolute;opacity:0;pointer-events:none}}
label{{display:inline-block;margin:0 .4rem .6rem 0;padding:.25rem .7rem;border:1px solid #d0d7de;\
border-radius:1rem;cursor:pointer}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #d0d7de;padding:.3rem .5rem;text-align:left}}
th{{background:#f6f8fa}}
.badge{{display:inline-block;padding:.15rem .55rem;border-radius:1rem;color:#fff;font-weight:600}}
.badge-compatible{{background:#1a7f37}}.badge-warning{{background:#9a6700}}
.badge-breaking{{background:#cf222e}}.badge-unscanned{{background:#6e7781}}
{_FILTER_RULES}"""


def _netuid(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_NETUID:
        raise ValueError(f"netuid must be an integer in 1..{MAX_NETUID}")
    return value


def _status(value: Any, netuid: int) -> str:
    status = value.strip().lower() if isinstance(value, str) else ""
    if status not in STATUSES:
        raise ValueError(f"SN{netuid}: status must be one of {', '.join(STATUSES)}")
    return status


def format_utc(value: datetime | str) -> str:
    """Return ``value`` as a ``YYYY-MM-DDTHH:MM:SSZ`` UTC timestamp.

    Raises ``ValueError`` for naive datetimes or strings without a UTC offset.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError("timestamp must be ISO-8601") from None
    if not isinstance(value, datetime):
        raise ValueError("timestamp must be a datetime or ISO-8601 string")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def _index_results(results: Iterable[Mapping[str, Any]]) -> dict[int, dict[str, str]]:
    rows: dict[int, dict[str, str]] = {}
    for result in results:
        if not isinstance(result, Mapping):
            raise ValueError("each scan result must be a mapping")
        netuid = _netuid(result.get("netuid"))
        if netuid in rows:
            raise ValueError(f"duplicate scan result for SN{netuid}")
        scanned = result.get("last_scanned")
        rows[netuid] = {
            "status": _status(result.get("status"), netuid),
            "name": str(result.get("name") or ""),
            "last_scanned": "" if scanned is None else format_utc(scanned),
            "note": str(result.get("note") or ""),
        }
    return rows


def _cell(value: str) -> str:
    return f"<td>{escape(value) if value else '-'}</td>"


def _render_row(netuid: int, row: Mapping[str, str]) -> str:
    status = row.get("status", UNSCANNED)
    scanned = row.get("last_scanned", "")
    time_cell = f'<td><time datetime="{scanned}">{scanned}</time></td>' if scanned else "<td>-</td>"
    return (
        f'<tr class="row-{status}" data-netuid="{netuid}"><td>SN{netuid}</td>'
        f"{_cell(row.get('name', ''))}"
        f'<td><span class="badge badge-{status}">{_LABELS[status]}</span></td>'
        f"{time_cell}{_cell(row.get('note', ''))}</tr>"
    )


def render_subnet_matrix_html(
    results: Iterable[Mapping[str, Any]],
    *,
    network: str = "finney",
    generated_at: datetime | str | None = None,
) -> str:
    """Render the SN1..SN128 compatibility matrix as a self-contained HTML page."""
    rows = _index_results(results)
    counts = {status: 0 for status in FILTERS}
    counts["all"] = MAX_NETUID
    for netuid in range(1, MAX_NETUID + 1):
        counts[rows[netuid]["status"] if netuid in rows else UNSCANNED] += 1

    title = f"{escape(network)} subnet compatibility matrix"
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{title}</h1>",
    ]
    if generated_at is not None:
        stamp = format_utc(generated_at)
        lines.append(f'<p>Generated <time datetime="{stamp}">{stamp}</time> (UTC).</p>')
    lines.append("<main>")
    for status in FILTERS:
        checked = " checked" if status == "all" else ""
        lines.append(
            f'<input class="filters" type="radio" name="status-filter" '
            f'id="filter-{status}" value="{status}"{checked}>'
        )
    for status in FILTERS:
        lines.append(f'<label for="filter-{status}">{_LABELS[status]} ({counts[status]})</label>')
    lines += [
        "<table>",
        "<thead><tr><th>Subnet</th><th>Name</th><th>Status</th>"
        "<th>Last scanned (UTC)</th><th>Note</th></tr></thead>",
        "<tbody>",
    ]
    lines += [_render_row(netuid, rows.get(netuid, {})) for netuid in range(1, MAX_NETUID + 1)]
    lines += ["</tbody>", "</table>", "</main>", "</body>", "</html>"]
    return "\n".join(lines) + "\n"
