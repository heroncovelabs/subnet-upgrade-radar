"""GitHub Actions reporting for upgrade radar findings (stdlib only).

Turns SDK scan findings and runtime metadata changes into three deterministic
outputs for a GitHub Actions job:

* ``GITHUB_STEP_SUMMARY`` markdown (``render_step_summary`` / ``write_step_summary``),
* line-level workflow-command annotations (``render_annotations``),
* a deduplicated GitHub Issue body carrying a stable fingerprint marker
  (``render_issue_body`` / ``issue_fingerprint`` / ``find_existing_issue``).

Identical findings are reported once, and every output is sorted so repeated
runs over the same findings produce byte-identical text.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .diff import MetadataChange
from .sdk_scan import SdkFinding

__all__ = [
    "ANNOTATION_LEVELS",
    "ISSUE_MARKER_PREFIX",
    "find_existing_issue",
    "issue_fingerprint",
    "render_annotations",
    "render_issue_body",
    "render_step_summary",
    "write_step_summary",
]

Finding = SdkFinding | MetadataChange

# Radar severity -> GitHub workflow command; unknown severities become warnings.
ANNOTATION_LEVELS: dict[str, str] = {
    "breaking": "error",
    "warning": "warning",
    "info": "notice",
}
DEFAULT_ANNOTATION_LEVEL = "warning"
_SEVERITY_ORDER = {"error": 0, "warning": 1, "notice": 2}

ISSUE_MARKER_PREFIX = "<!-- subnet-upgrade-radar:fingerprint="
ISSUE_MARKER_SUFFIX = " -->"
_ISSUE_MARKER_RE = re.compile(re.escape(ISSUE_MARKER_PREFIX) + r"([0-9a-f]{64})" + re.escape(ISSUE_MARKER_SUFFIX))
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, order=True)
class _Row:
    """A finding normalized for reporting; field order defines the sort order."""

    rank: int
    file: str
    line: int
    rule_id: str
    message: str
    hint: str
    level: str


def _text(value: object, default: str) -> str:
    """Return value stripped if it is a non-blank string, else default."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _relpath(value: object) -> str:
    """Normalize a path to repo-relative POSIX form without root or parent segments."""
    raw = _DRIVE_PREFIX.sub("", _text(value, "").replace("\\", "/"))
    return "/".join(part for part in raw.split("/") if part not in ("", ".", ".."))


def _level(severity: object) -> str:
    if isinstance(severity, str):
        return ANNOTATION_LEVELS.get(severity, DEFAULT_ANNOTATION_LEVEL)
    return DEFAULT_ANNOTATION_LEVEL


def _row(finding: Finding) -> _Row:
    if not isinstance(finding, (SdkFinding, MetadataChange)):
        raise TypeError(f"expected SdkFinding or MetadataChange, got {type(finding).__name__}")
    level = _level(finding.severity)
    if isinstance(finding, SdkFinding):
        rule_id = _text(finding.rule_id, "SDK-UNKNOWN")
        line = finding.line if type(finding.line) is int and finding.line >= 1 else 1
        return _Row(
            rank=_SEVERITY_ORDER[level],
            file=_relpath(finding.relpath),
            line=line,
            rule_id=rule_id,
            message=_text(finding.message, f"Legacy SDK usage matched rule {rule_id}."),
            hint=_text(finding.migration_hint, ""),
            level=level,
        )
    pallet = _text(finding.pallet, "unknown")
    item = _text(finding.item, "")
    qualified = f"{pallet}.{item}" if item else pallet
    kind = _text(finding.kind, "unknown")
    return _Row(
        rank=_SEVERITY_ORDER[level],
        file="",
        line=0,
        rule_id=f"META:{kind}",
        message=_text(finding.detail, f"Runtime metadata change {kind} on {qualified}."),
        hint="",
        level=level,
    )


def _rows(findings: Iterable[Finding] | None) -> list[_Row]:
    """Normalize, deduplicate and sort findings (most severe first)."""
    return sorted({_row(finding) for finding in findings or ()})


def _escape_data(value: str) -> str:
    """Escape a workflow-command message as GitHub's toolkit does."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(value: str) -> str:
    """Escape a workflow-command property value (also ``:`` and ``,``)."""
    return _escape_data(value).replace(":", "%3A").replace(",", "%2C")


def _escape_cell(value: str) -> str:
    """Make text safe inside a single markdown table cell."""
    return " ".join(value.replace("\\", "\\\\").replace("|", "\\|").split())


def _location(row: _Row) -> str:
    return f"`{row.file}:{row.line}`" if row.file else "runtime metadata"


def render_annotations(findings: Iterable[Finding] | None) -> list[str]:
    """Return one ``::error``/``::warning``/``::notice`` command per unique finding.

    SDK findings carry ``file`` and ``line`` so GitHub attaches them to the
    source line; metadata changes have no location and annotate the run.
    """
    commands = []
    for row in _rows(findings):
        properties = []
        if row.file:
            properties += [f"file={_escape_property(row.file)}", f"line={row.line}"]
        properties.append(f"title={_escape_property(row.rule_id)}")
        message = f"{row.message}\n{row.hint}" if row.hint else row.message
        commands.append(f"::{row.level} {','.join(properties)}::{_escape_data(message)}")
    return commands


def _findings_table(rows: list[_Row]) -> list[str]:
    lines = ["| Severity | Rule | Location | Message |", "| --- | --- | --- | --- |"]
    for row in rows:
        message = f"{row.message} {row.hint}" if row.hint else row.message
        lines.append(
            f"| {row.level} | {_escape_cell(row.rule_id)} | {_escape_cell(_location(row))} "
            f"| {_escape_cell(message)} |"
        )
    return lines


def _counts_line(rows: list[_Row]) -> str:
    counts = {level: 0 for level in _SEVERITY_ORDER}
    for row in rows:
        counts[row.level] += 1
    return ", ".join(f"{count} {level}" for level, count in counts.items())


def render_step_summary(findings: Iterable[Finding] | None, *, title: str = "Subnet upgrade radar") -> str:
    """Render deduplicated findings as GitHub-flavored markdown for ``GITHUB_STEP_SUMMARY``."""
    rows = _rows(findings)
    lines = [f"## {_text(title, 'Subnet upgrade radar')}", ""]
    if not rows:
        lines.append("No upgrade compatibility findings.")
    else:
        lines += [f"**{len(rows)} finding(s):** {_counts_line(rows)}", "", *_findings_table(rows)]
    return "\n".join(lines) + "\n"


def write_step_summary(markdown: str, *, environ: Mapping[str, str] | None = None) -> bool:
    """Append markdown to the file named by ``GITHUB_STEP_SUMMARY``.

    Returns False without writing when the variable is unset or blank (for
    example when running outside GitHub Actions).
    """
    path = (os.environ if environ is None else environ).get("GITHUB_STEP_SUMMARY", "").strip()
    if not path:
        return False
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(markdown)
    return True


def _fingerprint(rows: list[_Row]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        fields = (row.level, row.rule_id, row.file, str(row.line), row.message, row.hint)
        digest.update("\0".join(fields).encode("utf-8") + b"\n")
    return digest.hexdigest()


def issue_fingerprint(findings: Iterable[Finding] | None) -> str:
    """Return a SHA-256 over the unique findings, independent of input order and duplicates."""
    return _fingerprint(_rows(findings))


def render_issue_body(findings: Iterable[Finding] | None, *, run_url: str | None = None) -> str:
    """Render a GitHub Issue body for the deduplicated findings.

    The body starts with a hidden fingerprint marker so ``find_existing_issue``
    can recognise an already-filed issue for the same set of findings. A
    non-blank ``run_url`` is linked as the workflow run that produced it.
    """
    rows = _rows(findings)
    lines = [f"{ISSUE_MARKER_PREFIX}{_fingerprint(rows)}{ISSUE_MARKER_SUFFIX}", "## Subnet upgrade radar findings", ""]
    if not rows:
        lines.append("No upgrade compatibility findings.")
    else:
        lines += [
            f"The upgrade radar reported **{len(rows)} unique finding(s)** ({_counts_line(rows)}).",
            "",
            *_findings_table(rows),
        ]
    if _text(run_url, ""):
        lines += ["", f"Workflow run: {_text(run_url, '')}"]
    return "\n".join(lines) + "\n"


def find_existing_issue(body: str, existing_bodies: Iterable[str | None]) -> int | None:
    """Return the index of an existing issue body with the same fingerprint as body, if any.

    Lets a workflow update or skip an open issue instead of filing a duplicate.
    Bodies without a fingerprint marker (or ``None``) never match.
    """
    match = _ISSUE_MARKER_RE.search(body)
    if match is None:
        return None
    for index, existing in enumerate(existing_bodies):
        found = _ISSUE_MARKER_RE.search(existing or "")
        if found is not None and found.group(1) == match.group(1):
            return index
    return None
