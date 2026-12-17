"""Extract breaking-change signals from Markdown release notes.

The parser is purely line-based and deterministic: it recognises

* ``BREAKING CHANGE`` sections (headings) and inline ``BREAKING CHANGE:`` lines,
* deprecated symbols (backticked identifiers on lines mentioning deprecation,
  or bullets under a ``Deprecated``/``Deprecations`` heading),
* minimum runtime version bumps (e.g. "Minimum Python version is now 3.11",
  "Requires Node.js >= 20", "minimum runtime spec_version 506").

Fenced code blocks are ignored, and obvious credentials (``token=...``,
``password: ...``) are redacted from summaries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

KIND_BREAKING = "breaking_change"
KIND_DEPRECATION = "deprecation"
KIND_MIN_RUNTIME = "min_runtime"

_KIND_ORDER = {KIND_BREAKING: 0, KIND_DEPRECATION: 1, KIND_MIN_RUNTIME: 2}
_MAX_SUMMARY_LEN = 200

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_BREAKING_RE = re.compile(r"\bBREAKING[ _-]CHANGES?\b", re.IGNORECASE)
_INLINE_BREAKING_RE = re.compile(r"\bBREAKING[ _-]CHANGES?\b\s*[:!-]\s*(.+)", re.IGNORECASE)
_DEPRECATED_HEADING_RE = re.compile(r"^deprecat(?:ed|ions?)\b", re.IGNORECASE)
_DEPRECATED_WORD_RE = re.compile(r"\bdeprecat(?:ed|es|ing|ion|ions)?\b", re.IGNORECASE)
_SYMBOL_RE = re.compile(r"`([A-Za-z_][\w.:]*(?:\(\))?)`")
_MIN_KEYWORD_RE = re.compile(
    r"\b(?:minimum|min\.?|at least|requires?|required|now requires?)\b|>=",
    re.IGNORECASE,
)
_RUNTIME_VERSION_RE = re.compile(
    r"\b(?:runtime\s+)?(?P<runtime>python|node(?:\.js)?|rust|spec[_ ]version|runtime)\b"
    r"[^\d\n]{0,40}?(?:>=\s*|v)?(?P<version>\d+(?:\.\d+){0,2})\b",
    re.IGNORECASE,
)
_SECRET_RE = re.compile(
    r"(?P<key>\b(?:api[_-]?key|token|secret|password|passwd|private[_-]?key)\b\s*[:=]\s*)\S+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BreakingNotice:
    """A single breaking-change signal found in release notes.

    Attributes:
        kind: ``"breaking_change"``, ``"deprecation"`` or ``"min_runtime"``.
        version: The release version the notes belong to.
        line: 1-based line number in the source Markdown.
        summary: Cleaned, secret-redacted text of the source line.
        symbol: Deprecated symbol or normalised runtime name, if any.
        min_version: Required minimum runtime version for ``min_runtime``.
    """

    kind: str
    version: str
    line: int
    summary: str
    symbol: str | None = None
    min_version: str | None = None


def _clean(text: str) -> str:
    """Collapse whitespace, redact credentials and bound the length."""
    text = _SECRET_RE.sub(lambda m: m.group("key") + "[REDACTED]", text)
    text = " ".join(text.split())
    if len(text) > _MAX_SUMMARY_LEN:
        text = text[: _MAX_SUMMARY_LEN - 3].rstrip() + "..."
    return text


def _normalise_runtime(name: str) -> str:
    name = name.lower().replace(" ", "_")
    return "node" if name.startswith("node") else name


def _sort_key(notice: BreakingNotice) -> tuple[int, int, str, str]:
    return (notice.line, _KIND_ORDER[notice.kind], notice.symbol or "", notice.summary)


def extract_breaking_notices(release_markdown: str, *, version: str) -> list[BreakingNotice]:
    """Parse Markdown release notes into a sorted, de-duplicated notice list.

    Args:
        release_markdown: Raw Markdown text of the release notes.
        version: Release version label attached to every notice.

    Returns:
        Notices ordered by line, then kind, symbol and summary. Empty or
        irrelevant input yields an empty list.

    Raises:
        TypeError: If ``release_markdown`` or ``version`` is not a ``str``.
        ValueError: If ``version`` is blank.
    """
    if not isinstance(release_markdown, str):
        raise TypeError("release_markdown must be a str")
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    version = version.strip()
    if not version:
        raise ValueError("version must be a non-empty string")

    notices: set[BreakingNotice] = set()
    in_fence = False
    # (heading level, section kind) of the innermost relevant section, if any.
    section: tuple[int, str] | None = None

    for lineno, raw in enumerate(release_markdown.splitlines(), start=1):
        if _FENCE_RE.match(raw):
            in_fence = not in_fence
            continue
        if in_fence or not raw.strip():
            continue

        heading = _HEADING_RE.match(raw)
        if heading:
            level, title = len(heading.group(1)), heading.group(2)
            if section is not None and level <= section[0]:
                section = None
            if _BREAKING_RE.search(title):
                section = (level, KIND_BREAKING)
            elif _DEPRECATED_HEADING_RE.match(title):
                section = (level, KIND_DEPRECATION)
            continue

        bullet = _BULLET_RE.match(raw)
        text = bullet.group(1) if bullet else raw
        summary = _clean(text)
        if not summary:
            continue

        inline = _INLINE_BREAKING_RE.search(text)
        if inline:
            notices.add(BreakingNotice(KIND_BREAKING, version, lineno, _clean(inline.group(1))))
        elif section is not None and section[1] == KIND_BREAKING and bullet:
            notices.add(BreakingNotice(KIND_BREAKING, version, lineno, summary))

        in_deprecated_section = section is not None and section[1] == KIND_DEPRECATION
        if _DEPRECATED_WORD_RE.search(text) or (in_deprecated_section and bullet):
            for symbol in _SYMBOL_RE.findall(text):
                notices.add(BreakingNotice(KIND_DEPRECATION, version, lineno, summary, symbol))

        if _MIN_KEYWORD_RE.search(text):
            for match in _RUNTIME_VERSION_RE.finditer(text):
                notices.add(
                    BreakingNotice(
                        KIND_MIN_RUNTIME,
                        version,
                        lineno,
                        summary,
                        _normalise_runtime(match.group("runtime")),
                        match.group("version"),
                    )
                )

    return sorted(notices, key=_sort_key)
