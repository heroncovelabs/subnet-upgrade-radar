"""Neutral GitHub Action PR review comments for capability map entries (stdlib only).

A capability map entry describes one subnet capability together with the evidence
backing it::

    {
        "netuid": 18,
        "capability": "text-generation",
        "summary": "Serves completions through the standard synapse.",
        "evidence": {"tier": "documented", "sources": ["https://example.org/docs"]},
        "notes": "optional free text",
    }

A pull request touching capability map files is reviewed with three checks:

- ``schema``: required keys, value types and no unknown keys.
- ``evidence_tier``: the declared tier is known and at least ``min_tier``.
- ``promotional_language``: free-text fields carry no marketing or financial claims.

The rendered comment is plain and factual: a hidden marker so the action can update
its previous comment, a summary table and a sorted finding list. The review event is
always ``COMMENT``; the bot reports, it never approves or blocks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

COMMENT_MARKER = "<!-- subnet-upgrade-radar:capability-map-review -->"
REVIEW_EVENT = "COMMENT"

# Strongest first: observed on chain / in runtime metadata, then official docs,
# then third-party reports, then nothing verifiable.
EVIDENCE_TIERS = ("observed", "documented", "reported", "unverified")
DEFAULT_MIN_TIER = "documented"

CHECKS = ("schema", "evidence_tier", "promotional_language")
CHECK_TITLES = {
    "schema": "Schema validity",
    "evidence_tier": "Evidence tier",
    "promotional_language": "Promotional claims",
}

REQUIRED_KEYS = ("netuid", "capability", "summary", "evidence")
OPTIONAL_KEYS = ("notes",)
TEXT_FIELDS = ("capability", "summary", "notes")

PROMOTIONAL_PATTERNS = (
    r"best[- ]in[- ]class",
    r"the best",
    r"#\s?1",
    r"number one",
    r"guaranteed?",
    r"risk[- ]free",
    r"revolutionary",
    r"game[- ]chang(?:er|ing)",
    r"industry[- ]leading",
    r"world[- ]class",
    r"unmatched",
    r"unbeatable",
    r"cutting[- ]edge",
    r"to the moon",
    r"moon(?:ing|shot)?",
    r"\d+x (?:returns?|gains?)",
    r"\d+x",
    r"huge (?:returns?|gains?|profits?)",
    r"passive income",
    r"buy now",
    r"don'?t miss",
    r"act now",
)
_PROMOTIONAL_RE = re.compile(
    r"(?<![\w#])(?:" + "|".join(PROMOTIONAL_PATTERNS) + r")(?!\w)", re.IGNORECASE
)


@dataclass(frozen=True)
class Finding:
    check: str
    location: str
    field: str
    message: str


@dataclass(frozen=True)
class Review:
    entry_count: int
    file_count: int
    min_tier: str
    findings: tuple[Finding, ...]

    def findings_for(self, check: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.check == check)

    @property
    def passed(self) -> bool:
        return not self.findings


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _schema_errors(entry: object) -> list[tuple[str, str]]:
    """Return ``(field, message)`` pairs for every schema violation in ``entry``."""
    if not isinstance(entry, Mapping):
        return [("", f"entry must be an object, got {type(entry).__name__}")]
    errors: list[tuple[str, str]] = []
    for key in REQUIRED_KEYS:
        if key not in entry:
            errors.append((key, "required key is missing"))
    for key in sorted(str(k) for k in entry if k not in REQUIRED_KEYS + OPTIONAL_KEYS):
        errors.append((key, "unknown key"))
    if "netuid" in entry and not (_is_int(entry["netuid"]) and entry["netuid"] >= 0):
        errors.append(("netuid", "must be a non-negative integer"))
    for key in ("capability", "summary"):
        if key in entry and not _is_text(entry[key]):
            errors.append((key, "must be a non-empty string"))
    if "notes" in entry and not isinstance(entry["notes"], str):
        errors.append(("notes", "must be a string"))
    if "evidence" in entry:
        evidence = entry["evidence"]
        if not isinstance(evidence, Mapping):
            errors.append(("evidence", "must be an object"))
        else:
            if not isinstance(evidence.get("tier"), str):
                errors.append(("evidence.tier", "must be a string"))
            sources = evidence.get("sources")
            if not isinstance(sources, list) or not sources:
                errors.append(("evidence.sources", "must be a non-empty list"))
            elif not all(_is_text(source) for source in sources):
                errors.append(("evidence.sources", "every source must be a non-empty string"))
            for key in sorted(str(k) for k in evidence if k not in ("tier", "sources")):
                errors.append((f"evidence.{key}", "unknown key"))
    return errors


def _tier_errors(entry: object, min_tier: str) -> list[tuple[str, str]]:
    evidence = entry.get("evidence") if isinstance(entry, Mapping) else None
    tier = evidence.get("tier") if isinstance(evidence, Mapping) else None
    if tier not in EVIDENCE_TIERS:
        allowed = ", ".join(EVIDENCE_TIERS)
        shown = "missing" if tier is None else f"'{_clean(str(tier))}'"
        return [("evidence.tier", f"tier is {shown}; expected one of: {allowed}")]
    if EVIDENCE_TIERS.index(tier) > EVIDENCE_TIERS.index(min_tier):
        return [("evidence.tier", f"tier '{tier}' is below the required minimum '{min_tier}'")]
    return []


def find_promotional_phrases(text: str) -> list[str]:
    """Return promotional phrases in ``text`` in order of appearance, lower-cased."""
    return [match.group(0).lower() for match in _PROMOTIONAL_RE.finditer(text)]


def _promotional_errors(entry: object) -> list[tuple[str, str]]:
    if not isinstance(entry, Mapping):
        return []
    errors: list[tuple[str, str]] = []
    for key in TEXT_FIELDS:
        value = entry.get(key)
        if not isinstance(value, str):
            continue
        phrases = list(dict.fromkeys(find_promotional_phrases(value)))
        if phrases:
            quoted = ", ".join(f"'{_clean(p)}'" for p in phrases)
            errors.append((key, f"promotional wording: {quoted}"))
    return errors


def review_entries(
    documents: Mapping[str, object], *, min_tier: str = DEFAULT_MIN_TIER
) -> Review:
    """Review parsed capability map files keyed by repository path.

    Each document is either a single entry or a list of entries; list entries are
    located as ``path[index]``.
    """
    if min_tier not in EVIDENCE_TIERS:
        raise ValueError(f"unknown min_tier {min_tier!r}; expected one of {EVIDENCE_TIERS}")
    findings: list[Finding] = []
    entry_count = 0
    for path in sorted(documents):
        document = documents[path]
        if isinstance(document, list):
            located = [(f"{path}[{i}]", entry) for i, entry in enumerate(document)]
        else:
            located = [(path, document)]
        entry_count += len(located)
        for location, entry in located:
            for check, errors in (
                ("schema", _schema_errors(entry)),
                ("evidence_tier", _tier_errors(entry, min_tier)),
                ("promotional_language", _promotional_errors(entry)),
            ):
                findings.extend(Finding(check, location, f, m) for f, m in errors)
    return Review(entry_count, len(documents), min_tier, tuple(findings))


def _clean(text: str) -> str:
    """Flatten user text so it cannot break the surrounding Markdown."""
    return " ".join(text.replace("`", "'").split())


def format_comment(review: Review) -> str:
    """Render the review as a neutral Markdown PR comment."""
    entries = "entry" if review.entry_count == 1 else "entries"
    files = "file" if review.file_count == 1 else "files"
    lines = [
        COMMENT_MARKER,
        "### Capability map review",
        "",
        f"Automated check of {review.entry_count} capability map {entries} "
        f"in {review.file_count} {files}.",
        "",
        "| Check | Result | Findings |",
        "| --- | --- | --- |",
    ]
    for check in CHECKS:
        count = len(review.findings_for(check))
        title = CHECK_TITLES[check]
        if check == "evidence_tier":
            title += f" (minimum: {review.min_tier})"
        lines.append(f"| {title} | {'fail' if count else 'pass'} | {count} |")
    lines.append("")
    if review.passed:
        lines.append("No findings.")
    else:
        lines.append("#### Findings")
        lines.append("")
        for check in CHECKS:
            for finding in review.findings_for(check):
                target = f"`{_clean(finding.location)}`"
                if finding.field:
                    target += f" `{_clean(finding.field)}`"
                lines.append(f"- {CHECK_TITLES[check]}: {target}: {finding.message}")
    lines.append("")
    lines.append("_Generated by the subnet-upgrade-radar capability map check._")
    return "\n".join(lines) + "\n"


def build_review_payload(review: Review) -> dict[str, str]:
    """Body for ``POST /repos/{owner}/{repo}/pulls/{number}/reviews``."""
    return {"body": format_comment(review), "event": REVIEW_EVENT}
