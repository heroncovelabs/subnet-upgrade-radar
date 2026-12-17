"""Static, zero-backend Finney compatibility timeline dashboard (stdlib only)."""
from __future__ import annotations

from html import escape
from typing import Any, Mapping, Sequence

from .diff import diff_runtime_metadata
from .normalize import snapshot_sha256
from .report import applicable_rules

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:960px;\
padding:1.5rem;color:#1f2328;background:#fff}
h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:2rem}h3{font-size:1.05rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}code{font-family:ui-monospace,monospace;font-size:.85em;word-break:break-all}
.breaking{color:#cf222e;font-weight:600}.ok{color:#1a7f37;font-weight:600}
section.transition{border-top:1px solid #d0d7de;margin-top:1.5rem}"""


def _spec_version(snapshot: Mapping[str, Any]) -> int:
    spec = snapshot.get("spec_version") if isinstance(snapshot, Mapping) else None
    if isinstance(spec, bool) or not isinstance(spec, int):
        raise ValueError("every snapshot must be a mapping with an integer spec_version")
    return spec


def _transition(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    before_spec, after_spec = before["spec_version"], after["spec_version"]
    changes = diff_runtime_metadata(before, after)
    rules = applicable_rules(before_spec, after_spec)
    breaking = sum(1 for change in changes if change.severity == "breaking")
    return {
        "before_spec": before_spec,
        "after_spec": after_spec,
        "breaking": breaking > 0,
        "summary": {"breaking": breaking, "info": len(changes) - breaking},
        "changes": [
            {
                "kind": change.kind,
                "pallet": change.pallet,
                "item": change.item,
                "severity": change.severity,
                "detail": change.detail,
                "guidance": [rule.rule_id for rule in rules if rule.matches(change)],
            }
            for change in changes
        ],
        "migration_guidance": [
            {
                "rule_id": rule.rule_id,
                "from_spec": rule.from_spec,
                "to_spec": rule.to_spec,
                "guidance": rule.guidance,
            }
            for rule in rules
        ],
    }


def build_timeline(snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a spec_version-ordered timeline of snapshot digests and adjacent transitions.

    Snapshots are normalized runtime metadata (see ``normalize_substrate_metadata``); they are
    sorted ascending by ``spec_version`` and each adjacent pair is diffed with Finney guidance.
    """
    ordered = sorted(snapshots, key=_spec_version)
    specs = [snapshot["spec_version"] for snapshot in ordered]
    if len(set(specs)) != len(specs):
        raise ValueError("snapshots must have unique spec_version values")
    return {
        "spec_versions": specs,
        "snapshots": [
            {
                "spec_version": snapshot["spec_version"],
                "snapshot_sha256": snapshot_sha256(snapshot),
                "pallet_count": len(snapshot.get("pallets") or {}),
            }
            for snapshot in ordered
        ],
        "transitions": [_transition(before, after) for before, after in zip(ordered, ordered[1:])],
    }


def _text(value: Any) -> str:
    return "-" if value in (None, "", []) else escape(str(value))


def _render_snapshots(snapshots: Sequence[Mapping[str, Any]]) -> list[str]:
    if not snapshots:
        return ["<p>No runtime snapshots provided.</p>"]
    lines = [
        "<table>",
        "<thead><tr><th>Spec version</th><th>Pallets</th><th>snapshot_sha256</th></tr></thead>",
        "<tbody>",
    ]
    for snapshot in snapshots:
        lines.append(
            f"<tr><td>{_text(snapshot.get('spec_version'))}</td>"
            f"<td>{_text(snapshot.get('pallet_count'))}</td>"
            f"<td><code>{_text(snapshot.get('snapshot_sha256'))}</code></td></tr>"
        )
    lines += ["</tbody>", "</table>"]
    return lines


def _render_transition(transition: Mapping[str, Any]) -> list[str]:
    before, after = _text(transition.get("before_spec")), _text(transition.get("after_spec"))
    summary = transition.get("summary") or {}
    status = (
        '<span class="breaking">Breaking</span>'
        if transition.get("breaking")
        else '<span class="ok">Compatible</span>'
    )
    lines = [
        f'<section class="transition" id="spec-{before}-{after}">',
        f"<h3>Spec {before} &rarr; {after}: {status}</h3>",
        f"<p>Breaking changes: {_text(summary.get('breaking', 0))}; "
        f"info changes: {_text(summary.get('info', 0))}.</p>",
    ]
    changes = transition.get("changes") or []
    if changes:
        lines += [
            "<table>",
            "<thead><tr><th>Severity</th><th>Kind</th><th>Pallet</th><th>Item</th>"
            "<th>Detail</th><th>Guidance</th></tr></thead>",
            "<tbody>",
        ]
        for change in changes:
            cells = [
                change.get("severity"),
                change.get("kind"),
                change.get("pallet"),
                change.get("item"),
                change.get("detail"),
                ", ".join(str(rule_id) for rule_id in change.get("guidance") or []),
            ]
            lines.append("<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in cells) + "</tr>")
        lines += ["</tbody>", "</table>"]
    else:
        lines.append("<p>No compatibility changes detected.</p>")
    guidance = transition.get("migration_guidance") or []
    if guidance:
        lines.append("<ul>")
        for rule in guidance:
            lines.append(
                f"<li><strong>{_text(rule.get('rule_id'))}</strong> "
                f"({_text(rule.get('from_spec'))} &rarr; {_text(rule.get('to_spec'))}): "
                f"{_text(rule.get('guidance'))}</li>"
            )
        lines.append("</ul>")
    else:
        lines.append("<p>No built-in Finney migration guidance for this spec range.</p>")
    lines.append("</section>")
    return lines


def render_dashboard_html(
    timeline: Mapping[str, Any],
    *,
    title: str = "Bittensor Finney Upgrade Radar",
) -> str:
    """Render a timeline as a self-contained, deterministic HTML5 page with no scripts or CDNs."""
    snapshots = timeline.get("snapshots") or []
    transitions = timeline.get("transitions") or []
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
        f"<p>Finney compatibility timeline: {len(snapshots)} snapshot(s), "
        f"{len(transitions)} transition(s).</p>",
        "</header>",
        "<main>",
        "<h2>Runtime snapshots</h2>",
        *_render_snapshots(snapshots),
        "<h2>Transitions</h2>",
    ]
    if transitions:
        for transition in transitions:
            lines += _render_transition(transition)
    else:
        lines.append("<p>At least two snapshots are needed to compute transitions.</p>")
    lines += ["</main>", "</body>", "</html>"]
    return "\n".join(lines) + "\n"
