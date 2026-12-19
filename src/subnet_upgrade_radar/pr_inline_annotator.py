"""Map AST breaking-change findings onto PR diff lines as GitHub review comments (stdlib only).

Findings from :mod:`subnet_upgrade_radar.sdk_scan` carry a file path and a 1-based line
number. A pull request's unified diff tells us which lines of the new file are visible
in the review: GitHub only accepts inline comments on lines inside a hunk, addressed as
``line`` on the ``RIGHT`` side. This module parses the diff, keeps findings that land on
those lines (added lines only, unless ``include_context`` is set) and renders one review
comment per line. Where the rewrite is unambiguous the comment carries a GitHub
``suggestion`` block with the replacement line:

- SDK001: ``sudo_set_subnet_emission_weights`` becomes ``sudo_set_subnet_emission_weights_v2``.
- SDK003: ``65535`` next to an emission expression becomes the u64 maximum (the bare
  ``65535 * 2`` scaling form is left to a human).

Findings outside the diff are reported as ``unmapped`` and listed in the review body.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable

from .sdk_scan import LEGACY_EMISSION_CALL, U16_MAX, SdkFinding

V2_SUFFIX = "_v2"
U64_MAX = 2**64 - 1
REVIEW_EVENTS = frozenset({"COMMENT", "REQUEST_CHANGES", "APPROVE"})

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_LEGACY_CALL_RE = re.compile(rf"\b{LEGACY_EMISSION_CALL}\b")
_U16_MAX_RE = re.compile(rf"(?<![\w.]){U16_MAX}(?![\w.])")
_U16_DOUBLED_RE = re.compile(rf"(?<![\w.]){U16_MAX}\s*\*\s*2(?![\w.])|(?<![\w.])2\s*\*\s*{U16_MAX}(?![\w.])")
_BACKTICK_RUN_RE = re.compile(r"`+")


@dataclass(frozen=True)
class DiffLine:
    line: int  # 1-based line number in the new file
    text: str
    added: bool


@dataclass(frozen=True)
class ReviewComment:
    path: str
    line: int
    rule_ids: tuple[str, ...]
    body: str

    def to_payload(self) -> dict[str, object]:
        return {"path": self.path, "line": self.line, "side": "RIGHT", "body": self.body}


@dataclass(frozen=True)
class AnnotationResult:
    comments: tuple[ReviewComment, ...]
    unmapped: tuple[SdkFinding, ...]


def _target_path(header: str) -> str | None:
    """Path from a ``+++`` header; ``None`` for deleted files."""
    path = header.split("\t", 1)[0].strip()
    if path == "/dev/null":
        return None
    if path.startswith("b/"):
        path = path[2:]
    return path


def parse_unified_diff(diff_text: str) -> dict[str, dict[int, DiffLine]]:
    """Map each new-side path to its reviewable lines, keyed by new-file line number."""
    files: dict[str, dict[int, DiffLine]] = {}
    path: str | None = None
    seen_header = False
    new_line = old_left = new_left = 0
    for raw in diff_text.splitlines():
        if old_left > 0 or new_left > 0:
            tag, text = raw[:1], raw[1:]
            if tag == "\\":
                continue
            if tag == "-":
                old_left -= 1
                continue
            if tag not in ("+", " ", ""):
                raise ValueError(f"malformed hunk line: {raw!r}")
            if new_left <= 0:
                raise ValueError(f"hunk has more new lines than its header declares: {raw!r}")
            if path is not None:
                files[path][new_line] = DiffLine(new_line, text, added=tag == "+")
            if tag != "+":
                old_left -= 1
            new_line += 1
            new_left -= 1
            continue
        if raw.startswith("diff --git "):
            path, seen_header = None, False
        elif raw.startswith("+++ "):
            path, seen_header = _target_path(raw[4:]), True
            if path is not None:
                files.setdefault(path, {})
        elif raw.startswith("@@"):
            match = _HUNK_RE.match(raw)
            if match is None:
                raise ValueError(f"malformed hunk header: {raw!r}")
            if not seen_header:
                raise ValueError("hunk header appears before a '+++' file header")
            old_count, new_start, new_count = match.groups()
            old_left = 1 if old_count is None else int(old_count)
            new_left = 1 if new_count is None else int(new_count)
            new_line = int(new_start)
    return files


def suggest_replacement(rule_ids: Iterable[str], text: str) -> str | None:
    """Rewrite one source line for the given rules; ``None`` when nothing is unambiguous."""
    rules = set(rule_ids)
    rewritten = text
    if "SDK001" in rules:
        rewritten = _LEGACY_CALL_RE.sub(LEGACY_EMISSION_CALL + V2_SUFFIX, rewritten)
    if (
        "SDK003" in rules
        and "emission" in rewritten.lower()
        and not _U16_DOUBLED_RE.search(rewritten)
    ):
        rewritten = _U16_MAX_RE.sub(str(U64_MAX), rewritten)
    return rewritten if rewritten != text else None


def _suggestion_block(replacement: str) -> str:
    longest = max((len(run) for run in _BACKTICK_RUN_RE.findall(replacement)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}suggestion\n{replacement}\n{fence}"


def _comment_body(findings: list[SdkFinding], replacement: str | None) -> str:
    parts = [
        f"**{f.rule_id}** ({f.severity}): {f.message}\n{f.migration_hint}" for f in findings
    ]
    if replacement is not None:
        parts.append(_suggestion_block(replacement))
    return "\n\n".join(parts)


def _normalize_path(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


def annotate_findings(
    findings: Iterable[SdkFinding],
    diff_text: str,
    *,
    path_prefix: str = "",
    include_context: bool = False,
) -> AnnotationResult:
    """Place findings on PR diff lines; ``path_prefix`` maps scan-root paths to repo paths."""
    diff_lines = parse_unified_diff(diff_text)
    prefix = _normalize_path(path_prefix.strip("/"))
    grouped: dict[tuple[str, int], dict[str, SdkFinding]] = {}
    unmapped: set[SdkFinding] = set()
    for finding in findings:
        relpath = _normalize_path(finding.relpath)
        path = f"{prefix}/{relpath}" if prefix else relpath
        diff_line = diff_lines.get(path, {}).get(finding.line)
        if diff_line is None or not (diff_line.added or include_context):
            unmapped.add(finding)
            continue
        grouped.setdefault((path, finding.line), {}).setdefault(finding.rule_id, finding)

    comments = []
    for (path, line), by_rule in sorted(grouped.items()):
        ordered = [by_rule[rule_id] for rule_id in sorted(by_rule)]
        replacement = suggest_replacement(by_rule, diff_lines[path][line].text)
        comments.append(ReviewComment(
            path=path, line=line, rule_ids=tuple(sorted(by_rule)),
            body=_comment_body(ordered, replacement),
        ))
    return AnnotationResult(
        comments=tuple(comments),
        unmapped=tuple(sorted(unmapped, key=lambda f: (f.relpath, f.line, f.rule_id))),
    )


def _review_body(result: AnnotationResult) -> str:
    lines = [
        f"subnet-upgrade-radar: {len(result.comments)} inline annotation(s), "
        f"{len(result.unmapped)} finding(s) outside the diff."
    ]
    lines.extend(
        f"- `{f.relpath}:{f.line}` **{f.rule_id}** ({f.severity}): {f.message}"
        for f in result.unmapped
    )
    return "\n".join(lines)


def build_review_payload(
    result: AnnotationResult,
    *,
    commit_id: str | None = None,
    event: str = "COMMENT",
) -> dict[str, object]:
    """Request body for ``POST /repos/{owner}/{repo}/pulls/{number}/reviews``."""
    if event not in REVIEW_EVENTS:
        raise ValueError(f"event must be one of {sorted(REVIEW_EVENTS)}")
    payload: dict[str, object] = {
        "event": event,
        "body": _review_body(result),
        "comments": [comment.to_payload() for comment in result.comments],
    }
    if commit_id is not None:
        payload["commit_id"] = commit_id
    return payload


def render_review_json(
    result: AnnotationResult,
    *,
    commit_id: str | None = None,
    event: str = "COMMENT",
) -> str:
    payload = build_review_payload(result, commit_id=commit_id, event=event)
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
