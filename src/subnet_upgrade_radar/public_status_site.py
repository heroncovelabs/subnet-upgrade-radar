"""Static, zero-dependency public status site for Finney runtime upgrades (stdlib only).

The ``status`` input is a mapping with these optional sections:

* ``network``: network name shown in the header (default ``"finney"``).
* ``generated_at``: caller-supplied timestamp string; the generator never reads the clock.
* ``runtimes``: list of ``{"label", "spec_version", "transaction_version", "enacted_at"}``
  entries, e.g. the current and the scheduled Finney runtime.
* ``advisories``: list of ``MetadataChange`` objects or mappings with ``severity``,
  ``kind``, ``pallet``, ``item`` and ``detail``. Only ``severity == "breaking"`` entries
  are listed; the remaining ones are summarised as an informational count.
* ``subnets``: list of ``{"netuid", "name", "status", "note"}`` entries rendered as
  compatibility badges, ordered by ``netuid``. ``status`` is one of ``BADGE_STATUSES``;
  anything else renders as ``unknown``.

The page has no scripts, external stylesheets or CDN references, and every value is
HTML-escaped, so it can be served from any static host.
"""
from __future__ import annotations

import dataclasses
from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

BADGE_STATUSES = ("compatible", "degraded", "incompatible", "unknown")

_BADGE_LABELS = {
    "compatible": "Compatible",
    "degraded": "Degraded",
    "incompatible": "Incompatible",
    "unknown": "Unknown",
}

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:960px;\
padding:1.5rem;color:#1f2328;background:#fff}
h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}
.banner{padding:.75rem 1rem;border-radius:.5rem;color:#fff;font-weight:600}
.badge{display:inline-block;padding:.2rem .6rem;border-radius:1rem;color:#fff;font-weight:600}
.status-ok,.badge-compatible{background:#1a7f37}.status-degraded,.badge-degraded{background:#9a6700}
.status-action,.badge-incompatible{background:#cf222e}.badge-unknown{background:#6e7781}"""


def _text(value: Any) -> str:
    return "-" if value in (None, "", []) else escape(str(value))


def _section(status: Mapping[str, Any], key: str) -> Sequence[Any]:
    value = status.get(key)
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"status[{key!r}] must be a list")
    return value


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _entry(value: Any, field: str) -> Mapping[str, Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _badge_status(value: Any) -> str:
    status = str(value or "").lower()
    return status if status in BADGE_STATUSES else "unknown"


def _breaking(advisories: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [a for a in advisories if str(a.get("severity", "")).lower() == "breaking"]


def _overall(breaking_count: int, badges: Sequence[str]) -> tuple[str, str]:
    if breaking_count or "incompatible" in badges:
        return "status-action", "Action required"
    if "degraded" in badges or "unknown" in badges:
        return "status-degraded", "Partially degraded"
    return "status-ok", "All monitored subnets compatible"


def _render_runtimes(runtimes: Sequence[Mapping[str, Any]]) -> list[str]:
    if not runtimes:
        return ["<p>No runtime versions published.</p>"]
    lines = [
        "<table>",
        "<thead><tr><th>Runtime</th><th>Spec version</th><th>Transaction version</th>"
        "<th>Enacted</th></tr></thead>",
        "<tbody>",
    ]
    for runtime in runtimes:
        cells = [
            runtime.get("label"),
            runtime["spec_version"],
            runtime.get("transaction_version"),
            runtime.get("enacted_at"),
        ]
        lines.append("<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return lines


def _render_advisories(
    breaking: Sequence[Mapping[str, Any]], informational_count: int
) -> list[str]:
    lines: list[str] = []
    if not breaking:
        lines.append("<p>No breaking advisories.</p>")
    else:
        lines += [
            "<table>",
            "<thead><tr><th>Pallet</th><th>Item</th><th>Kind</th><th>Detail</th></tr></thead>",
            "<tbody>",
        ]
        for advisory in breaking:
            cells = [
                advisory.get("pallet"),
                advisory.get("item", advisory.get("call")),
                advisory.get("kind"),
                advisory.get("detail"),
            ]
            lines.append("<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in cells) + "</tr>")
        lines += ["</tbody>", "</table>"]
    if informational_count:
        noun = "change" if informational_count == 1 else "changes"
        lines.append(f"<p>{informational_count} informational {noun} not listed.</p>")
    return lines


def _render_subnets(subnets: Sequence[tuple[Mapping[str, Any], str]]) -> list[str]:
    if not subnets:
        return ["<p>No subnets monitored.</p>"]
    lines = [
        "<table>",
        "<thead><tr><th>Netuid</th><th>Subnet</th><th>Compatibility</th><th>Note</th></tr></thead>",
        "<tbody>",
    ]
    for subnet, badge in subnets:
        lines.append(
            f"<tr><td>{subnet['netuid']}</td><td>{_text(subnet.get('name'))}</td>"
            f'<td><span class="badge badge-{badge}">{_BADGE_LABELS[badge]}</span></td>'
            f"<td>{_text(subnet.get('note'))}</td></tr>"
        )
    lines += ["</tbody>", "</table>"]
    return lines


def render_public_status_html(
    status: Mapping[str, Any],
    *,
    title: str = "Bittensor Finney Upgrade Status",
) -> str:
    """Render a public status snapshot as a self-contained, deterministic HTML5 page.

    Raises ValueError when ``status`` or one of its sections has the wrong shape, when a
    runtime ``spec_version`` or subnet ``netuid`` is not a non-negative integer, or when
    two subnets share a ``netuid``.
    """
    if not isinstance(status, Mapping):
        raise ValueError("status must be a mapping")

    runtimes = [_entry(r, f"runtimes[{i}]") for i, r in enumerate(_section(status, "runtimes"))]
    for index, runtime in enumerate(runtimes):
        _non_negative_int(runtime.get("spec_version"), f"runtimes[{index}].spec_version")

    advisories = [
        _entry(a, f"advisories[{i}]") for i, a in enumerate(_section(status, "advisories"))
    ]
    breaking = _breaking(advisories)

    subnets = [_entry(s, f"subnets[{i}]") for i, s in enumerate(_section(status, "subnets"))]
    seen: set[int] = set()
    for index, subnet in enumerate(subnets):
        netuid = _non_negative_int(subnet.get("netuid"), f"subnets[{index}].netuid")
        if netuid in seen:
            raise ValueError(f"duplicate subnet netuid {netuid}")
        seen.add(netuid)
    badged = [
        (subnet, _badge_status(subnet.get("status")))
        for subnet in sorted(subnets, key=lambda s: s["netuid"])
    ]

    banner_css, banner_text = _overall(len(breaking), [badge for _, badge in badged])
    safe_title = escape(title)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{safe_title}</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        "<header>",
        f"<h1>{safe_title}</h1>",
        f"<p>Network: {_text(status.get('network') or 'finney')} &middot; "
        f"Updated: {_text(status.get('generated_at'))}</p>",
        f'<p class="banner {banner_css}">{banner_text}</p>',
        "</header>",
        "<main>",
        "<h2>Runtime versions</h2>",
        *_render_runtimes(runtimes),
        "<h2>Breaking advisories</h2>",
        *_render_advisories(breaking, len(advisories) - len(breaking)),
        "<h2>Subnet compatibility</h2>",
        *_render_subnets(badged),
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def write_public_status_site(
    status: Mapping[str, Any],
    output_dir: str | Path,
    *,
    title: str = "Bittensor Finney Upgrade Status",
) -> Path:
    """Render the status page into ``output_dir/index.html`` and return that path."""
    html = render_public_status_html(status, title=title)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index.html"
    index.write_text(html, encoding="utf-8")
    return index
