"""Static, zero-dependency HTML operator dashboard for an upgrade impact report (stdlib only).

The ``impact_report`` is a mapping with these optional sections:

* ``from_spec`` / ``to_spec``: runtime spec versions shown in the header.
* ``risk``: output of ``score_upgrade_risk`` (``score``, ``severity``, ``factors``).
* ``fleet``: list of ``{"name", "ready", "total"}`` node groups rendered as readiness bars.
* ``breaking_calls``: list of breaking call findings, either ``MetadataChange``-style
  dicts (``pallet``/``item``) or ``find_call_index_shifts`` dicts (``pallet``/``call``),
  each with optional ``kind`` and ``detail``.
* ``rollback``: output of ``generate_rollback_checklist`` (``verdict``,
  ``irreversible_reasons``, ``warnings``, ``rollback_commands``, ``verification_gates``).

Missing sections render a placeholder. The page has no scripts, external stylesheets or
CDN references, and every report value is HTML-escaped.
"""
from __future__ import annotations

from decimal import Decimal
from html import escape
from typing import Any, Mapping, Sequence

SEVERITIES = ("low", "medium", "high", "critical")

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:960px;\
padding:1.5rem;color:#1f2328;background:#fff}
h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}code{font-family:ui-monospace,monospace;font-size:.85em;word-break:break-all}
.badge{display:inline-block;padding:.2rem .6rem;border-radius:1rem;color:#fff;font-weight:600}
.risk-low{background:#1a7f37}.risk-medium{background:#9a6700}.risk-high{background:#bc4c00}
.risk-critical{background:#cf222e}.risk-unknown{background:#6e7781}
.bar{background:#eaeef2;border-radius:.25rem;height:1rem;overflow:hidden}
.bar-fill{background:#1a7f37;height:100%}
.irreversible{color:#cf222e;font-weight:600}.reversible{color:#1a7f37;font-weight:600}"""


def _text(value: Any) -> str:
    return "-" if value in (None, "", []) else escape(str(value))


def _section(report: Mapping[str, Any], key: str, kind: type) -> Any:
    value = report.get(key)
    if value is None:
        return None
    if not isinstance(value, kind) or isinstance(value, (str, bytes)):
        raise ValueError(f"impact_report[{key!r}] must be a {kind.__name__}")
    return value


def _count(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{field} must be a number")
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def _readiness_pct(group: Any, index: int) -> int:
    if not isinstance(group, Mapping):
        raise ValueError(f"fleet[{index}] must be a mapping")
    ready = _count(group.get("ready"), f"fleet[{index}].ready")
    total = _count(group.get("total"), f"fleet[{index}].total")
    if ready > total:
        raise ValueError(f"fleet[{index}].ready must not exceed total")
    return int(ready * 100 / total) if total else 0


def _render_risk(risk: Mapping[str, Any] | None) -> list[str]:
    if not risk:
        return ['<p><span class="badge risk-unknown">Risk: unknown</span></p>']
    severity = str(risk.get("severity", "")).lower()
    css = severity if severity in SEVERITIES else "unknown"
    lines = [
        f'<p><span class="badge risk-{css}">Risk: {_text(severity or "unknown")}</span> '
        f"Score {_text(risk.get('score'))}/100</p>"
    ]
    factors = risk.get("factors") or []
    if factors:
        lines += [
            "<table>",
            "<thead><tr><th>Factor</th><th>Value</th><th>Points</th></tr></thead>",
            "<tbody>",
        ]
        for factor in factors:
            lines.append(
                f"<tr><td>{_text(factor.get('name'))}</td><td>{_text(factor.get('value'))}</td>"
                f"<td>{_text(factor.get('points'))}/{_text(factor.get('max_points'))}</td></tr>"
            )
        lines += ["</tbody>", "</table>"]
    return lines


def _render_fleet(fleet: Sequence[Any] | None) -> list[str]:
    if not fleet:
        return ["<p>No fleet readiness data provided.</p>"]
    lines = [
        "<table>",
        "<thead><tr><th>Group</th><th>Ready</th><th>Readiness</th></tr></thead>",
        "<tbody>",
    ]
    for index, group in enumerate(fleet):
        pct = _readiness_pct(group, index)
        lines.append(
            f"<tr><td>{_text(group.get('name'))}</td>"
            f"<td>{_text(group.get('ready'))}/{_text(group.get('total'))} ({pct}%)</td>"
            f'<td><div class="bar" role="img" aria-label="{pct}% ready">'
            f'<div class="bar-fill" style="width:{pct}%"></div></div></td></tr>'
        )
    lines += ["</tbody>", "</table>"]
    return lines


def _render_breaking_calls(calls: Sequence[Any] | None) -> list[str]:
    if not calls:
        return ["<p>No breaking calls detected.</p>"]
    lines = [
        "<table>",
        "<thead><tr><th>Pallet</th><th>Call</th><th>Kind</th><th>Detail</th></tr></thead>",
        "<tbody>",
    ]
    for index, call in enumerate(calls):
        if not isinstance(call, Mapping):
            raise ValueError(f"breaking_calls[{index}] must be a mapping")
        name = call.get("call", call.get("item"))
        cells = [call.get("pallet"), name, call.get("kind"), call.get("detail")]
        lines.append("<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return lines


def _render_list(heading: str, items: Sequence[Any], *, checkbox: bool = False) -> list[str]:
    if not items:
        return []
    marker = "&#9744; " if checkbox else ""
    return [f"<h3>{heading}</h3>", "<ul>"] + [
        f"<li>{marker}{_text(item)}</li>" for item in items
    ] + ["</ul>"]


def _render_rollback(rollback: Mapping[str, Any] | None) -> list[str]:
    if not rollback:
        return ["<p>No rollback plan provided.</p>"]
    verdict = str(rollback.get("verdict", ""))
    css = verdict if verdict in ("reversible", "irreversible") else ""
    status = f'<span class="{css}">{_text(verdict)}</span>' if css else _text(verdict)
    lines = [
        f"<p>Rollback {_text(rollback.get('target_release'))} &rarr; "
        f"{_text(rollback.get('current_release'))}: {status}</p>"
    ]
    lines += _render_list("Irreversibility reasons", rollback.get("irreversible_reasons") or [])
    lines += _render_list("Warnings", rollback.get("warnings") or [])
    commands = rollback.get("rollback_commands") or []
    if commands:
        lines += ["<h3>Rollback commands</h3>", "<ol>"]
        lines += [f"<li><code>{_text(command)}</code></li>" for command in commands]
        lines.append("</ol>")
    lines += _render_list(
        "Verification gates", rollback.get("verification_gates") or [], checkbox=True
    )
    return lines


def render_upgrade_dashboard_html(
    impact_report: Mapping[str, Any],
    *,
    title: str = "Bittensor Subnet Upgrade Radar",
) -> str:
    """Render an upgrade impact report as a self-contained, deterministic HTML5 page.

    Raises ValueError when ``impact_report`` or one of its sections has the wrong shape.
    """
    if not isinstance(impact_report, Mapping):
        raise ValueError("impact_report must be a mapping")
    risk = _section(impact_report, "risk", Mapping)
    fleet = _section(impact_report, "fleet", Sequence)
    breaking_calls = _section(impact_report, "breaking_calls", Sequence)
    rollback = _section(impact_report, "rollback", Mapping)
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
        f"<p>Runtime spec {_text(impact_report.get('from_spec'))} &rarr; "
        f"{_text(impact_report.get('to_spec'))}</p>",
        "</header>",
        "<main>",
        "<h2>Risk</h2>",
        *_render_risk(risk),
        "<h2>Fleet readiness</h2>",
        *_render_fleet(fleet),
        "<h2>Breaking calls</h2>",
        *_render_breaking_calls(breaking_calls),
        "<h2>Rollback checklist</h2>",
        *_render_rollback(rollback),
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"
