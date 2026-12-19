"""Single-screen CI exit summaries for upgrade radar findings (stdlib only).

Maps SDK scan findings and runtime metadata changes to a CI exit code and
renders the result two ways:

* a concise terminal table that fits on one screen (``render_terminal``),
* a machine-readable JSON document (``render_json``).

``EXIT_OK`` (0) and ``EXIT_BREAKING`` (2) match ``cli``: 0 when nothing
actionable was found, 2 when any breaking finding exists. ``EXIT_WARNING`` (3)
is added here for when only warnings exist and ``fail_on_warning`` is enabled. Identical findings
are reported once and every output is sorted, so repeated runs over the same
findings produce byte-identical text.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from .diff import MetadataChange
from .sdk_scan import SdkFinding

__all__ = [
    "EXIT_BREAKING",
    "EXIT_OK",
    "EXIT_WARNING",
    "CiSummary",
    "SummaryRow",
    "build_summary",
    "render_json",
    "render_terminal",
]

Finding = SdkFinding | MetadataChange

EXIT_OK = 0
EXIT_BREAKING = 2
EXIT_WARNING = 3

LEVELS = ("breaking", "warning", "info")
# Unknown severities are treated as warnings so they are never silently ignored.
DEFAULT_LEVEL = "warning"
DEFAULT_MAX_ROWS = 15
DEFAULT_WIDTH = 80
MIN_WIDTH = 40
_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_ELLIPSIS = "..."
_GAP = "  "


@dataclass(frozen=True, order=True)
class SummaryRow:
    """A finding normalized for the summary; field order defines the sort order."""

    rank: int
    level: str
    rule_id: str
    location: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "rule_id": self.rule_id,
            "location": self.location,
            "message": self.message,
        }


@dataclass(frozen=True)
class CiSummary:
    """Deduplicated, sorted findings plus the CI verdict they imply."""

    rows: tuple[SummaryRow, ...]
    counts: dict[str, int]
    exit_code: int
    status: str
    fail_on_warning: bool


def _text(value: object, default: str) -> str:
    """Return value stripped and flattened to one line if non-blank, else default."""
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())
    return default


def _level(severity: object) -> str:
    if isinstance(severity, str) and severity.strip().lower() in _RANK:
        return severity.strip().lower()
    return DEFAULT_LEVEL


def _row(finding: Finding) -> SummaryRow:
    if not isinstance(finding, (SdkFinding, MetadataChange)):
        raise TypeError(f"expected SdkFinding or MetadataChange, got {type(finding).__name__}")
    level = _level(finding.severity)
    if isinstance(finding, SdkFinding):
        rule_id = _text(finding.rule_id, "SDK-UNKNOWN")
        location = _text(finding.relpath, "?")
        if type(finding.line) is int and finding.line >= 1:
            location = f"{location}:{finding.line}"
        message = _text(finding.message, f"Legacy SDK usage matched rule {rule_id}.")
    else:
        kind = _text(finding.kind, "unknown")
        rule_id = f"META:{kind}"
        pallet = _text(finding.pallet, "unknown")
        item = _text(finding.item, "")
        location = f"{pallet}.{item}" if item else pallet
        message = _text(finding.detail, f"Runtime metadata change {kind} on {location}.")
    return SummaryRow(_RANK[level], level, rule_id, location, message)


def build_summary(findings: Iterable[Finding] | None, *, fail_on_warning: bool = True) -> CiSummary:
    """Normalize findings and decide the CI exit code.

    Breaking findings always yield ``EXIT_BREAKING``. Warnings yield
    ``EXIT_WARNING`` unless ``fail_on_warning`` is false. Info findings are
    listed but never fail the build.
    """
    rows = tuple(sorted({_row(finding) for finding in findings or ()}))
    counts = {level: 0 for level in LEVELS}
    for row in rows:
        counts[row.level] += 1
    if counts["breaking"]:
        exit_code, status = EXIT_BREAKING, "breaking"
    elif counts["warning"] and fail_on_warning:
        exit_code, status = EXIT_WARNING, "warning"
    else:
        exit_code, status = EXIT_OK, "ok"
    return CiSummary(rows, counts, exit_code, status, fail_on_warning)


def _clip(value: str, width: int) -> str:
    """Truncate value to at most ``width`` characters, marking the cut with an ellipsis."""
    if len(value) <= width:
        return value
    return value[: width - len(_ELLIPSIS)] + _ELLIPSIS


def render_terminal(
    summary: CiSummary,
    *,
    width: int = DEFAULT_WIDTH,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> str:
    """Render a plain-text table no wider than ``width`` and at most ``max_rows`` rows long."""
    if width < MIN_WIDTH:
        raise ValueError(f"width must be at least {MIN_WIDTH}, got {width}")
    if max_rows < 0:
        raise ValueError(f"max_rows must be non-negative, got {max_rows}")
    counts = summary.counts
    lines = [
        _clip(
            f"subnet-upgrade-radar CI: {summary.status.upper()} (exit {summary.exit_code}) - "
            f"{counts['breaking']} breaking, {counts['warning']} warning, {counts['info']} info",
            width,
        )
    ]
    if not summary.rows:
        lines.append("No findings.")
        return "\n".join(lines) + "\n"

    shown = summary.rows[:max_rows]
    if shown:
        level_w = max(len("LEVEL"), *(len(row.level) for row in shown))
        # Rule and location columns each take at most a quarter of the screen.
        rule_w = min(max(len("RULE"), *(len(row.rule_id) for row in shown)), width // 4)
        loc_w = min(max(len("LOCATION"), *(len(row.location) for row in shown)), width // 4)
        msg_w = width - level_w - rule_w - loc_w - 3 * len(_GAP)

        def table_line(level: str, rule: str, loc: str, msg: str) -> str:
            cells = (level.ljust(level_w), _clip(rule, rule_w).ljust(rule_w), _clip(loc, loc_w).ljust(loc_w))
            return _GAP.join((*cells, _clip(msg, msg_w))).rstrip()

        lines.append(table_line("LEVEL", "RULE", "LOCATION", "MESSAGE"))
        lines.append("-" * width)
        lines.extend(table_line(r.level, r.rule_id, r.location, r.message) for r in shown)
    hidden = len(summary.rows) - len(shown)
    if hidden:
        lines.append(_clip(f"... and {hidden} more finding(s); see the JSON summary for the full list.", width))
    return "\n".join(lines) + "\n"


def render_json(summary: CiSummary) -> str:
    """Render the full summary as stable, sorted-key JSON."""
    document = {
        "status": summary.status,
        "exit_code": summary.exit_code,
        "fail_on_warning": summary.fail_on_warning,
        "counts": dict(summary.counts),
        "findings": [row.as_dict() for row in summary.rows],
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
