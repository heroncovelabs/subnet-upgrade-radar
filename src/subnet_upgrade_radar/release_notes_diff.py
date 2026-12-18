"""Deterministic extraction of categorized highlights from Markdown release notes.

The parser scans ATX headings (``#`` through ``######``), unordered bullets
(``-``, ``*`` and ``+``), fenced code blocks and HTML comments.  A bullet is
assigned to the category of the most recent recognized heading; when no
recognized heading is active, whole-word keyword matching chooses a category.
Bullets in generic sections without any keyword are ignored.

Only the standard library is used.  Results are deterministic: category keys
have a fixed order, bullets keep first-occurrence source order, and exact
duplicate cleaned text is collapsed within each category.
"""
from __future__ import annotations

import re

__all__ = ["extract_release_highlights"]

_CATEGORY_KEYS = (
    "breaking_changes",
    "security_fixes",
    "deprecations",
    "action_required",
)

_HEADING_ALIAS_GROUPS = {
    "breaking_changes": (
        "breaking",
        "breaking change",
        "breaking changes",
        "incompatible",
        "backward incompatible",
        "removed",
        "removals",
    ),
    "security_fixes": (
        "security",
        "security fix",
        "security fixes",
        "security update",
        "security updates",
        "vulnerability",
        "vulnerabilities",
    ),
    "deprecations": (
        "deprecation",
        "deprecations",
        "deprecated",
    ),
    "action_required": (
        "action required",
        "action needed",
        "required action",
        "required actions",
        "manual steps",
        "manual intervention",
        "migration required",
        "before upgrading",
    ),
}
_HEADING_ALIASES = {
    alias: category
    for category, aliases in _HEADING_ALIAS_GROUPS.items()
    for alias in aliases
}

# Leading indentation is tolerated so an indented heading is never mistaken for
# a bullet continuation; the optional closing hash run is removed separately.
_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES_RE = re.compile(r"[ \t]+#+[ \t]*$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_BULLET_RE = re.compile(r"^[ \t]*([-+*])(?:[ \t]+(.*))?$")
_HORIZONTAL_RULE_RE = re.compile(
    r"^[ \t]*(?:\*[ \t]*){3,}$"
    r"|^[ \t]*(?:-[ \t]*){3,}$"
    r"|^[ \t]*(?:_[ \t]*){3,}$"
)
_EMOJI_SHORTCODE_RE = re.compile(
    r"(?<![A-Za-z0-9_]):[A-Za-z0-9_+-]+:(?![A-Za-z0-9_])"
)

_BREAKING_RE = re.compile(
    r"\b(?:breaking(?:[ \t]+changes?)?|removed?|removals?|incompatible)\b",
    re.IGNORECASE,
)
_SECURITY_RE = re.compile(
    r"\b(?:security|vulnerability|vulnerabilities"
    r"|cve-\d{4}-\d{4,}|ghsa(?:-[0-9a-z]{4}){3})\b",
    re.IGNORECASE,
)
_DEPRECATION_RE = re.compile(r"\bdeprecat[a-z]*\b", re.IGNORECASE)
_NO_ACTION_RE = re.compile(
    r"\bno[ \t]+action[ \t]+(?:required|needed)\b", re.IGNORECASE
)
_ACTION_RES = (
    re.compile(r"\baction[ \t]+(?:required|needed)\b", re.IGNORECASE),
    re.compile(r"\brequired[ \t]+actions?\b", re.IGNORECASE),
    re.compile(r"\bmigration[ \t]+required\b", re.IGNORECASE),
    re.compile(r"\bmanual[ \t]+(?:action|steps|intervention)\b", re.IGNORECASE),
    re.compile(r"\bmust\b", re.IGNORECASE),
    re.compile(r"\brequired\b", re.IGNORECASE),
)


def _heading_key(text: str) -> str:
    """Reduce heading text to comparable lowercase words.

    Emoji (including ``:shortcode:`` forms), symbols, emphasis and punctuation
    are dropped, so a heading such as ``## **Breaking Changes** :warning:``
    compares equal to ``breaking changes``.
    """
    text = _EMOJI_SHORTCODE_RE.sub(" ", text)
    chars = [
        char if "a" <= char <= "z" else " "
        for char in text.casefold()
    ]
    return " ".join("".join(chars).split())


def _heading_category(line: str) -> tuple[bool, str | None]:
    """Return ``(is_heading, category)`` for an ATX heading line."""
    match = _HEADING_RE.match(line)
    if match is None:
        return False, None
    content = _CLOSING_HASHES_RE.sub("", match.group(2) or "")
    return True, _HEADING_ALIASES.get(_heading_key(content))


def _is_fence_close(line: str, char: str, length: int) -> bool:
    stripped = line.strip(" \t")
    return len(stripped) >= length and set(stripped) == {char}


def _strip_html_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """Remove HTML comment spans from ``line``, tracking multiline state."""
    parts: list[str] = []
    position = 0
    while position < len(line):
        if in_comment:
            end = line.find("-->", position)
            if end < 0:
                return "".join(parts), True
            position = end + 3
            in_comment = False
            continue
        start = line.find("<!--", position)
        if start < 0:
            parts.append(line[position:])
            break
        parts.append(line[position:start])
        position = start + 4
        in_comment = True
    return "".join(parts), in_comment


def _classify_fallback(text: str) -> str | None:
    """Classify bullet text by keyword, using category precedence order."""
    if _BREAKING_RE.search(text):
        return "breaking_changes"
    if _SECURITY_RE.search(text):
        return "security_fixes"
    if _DEPRECATION_RE.search(text):
        return "deprecations"
    action_text = _NO_ACTION_RE.sub(" ", text)
    if any(pattern.search(action_text) for pattern in _ACTION_RES):
        return "action_required"
    return None


def extract_release_highlights(markdown_notes: str) -> dict[str, list[str]]:
    """Extract categorized bullet highlights from Markdown release notes.

    ``markdown_notes`` must be a string; any other type raises ``TypeError``.
    The returned dict always has exactly these keys, in order:
    ``breaking_changes``, ``security_fixes``, ``deprecations`` and
    ``action_required``.  Each value is a list of cleaned bullet strings.

    Recognized headings assign their bullets explicitly, overriding keyword
    fallback.  Unknown headings clear the explicit section.  Bullets inside
    fenced code blocks or HTML comments are ignored, empty bullets and
    horizontal rules are skipped, and indented continuation lines are joined
    to their parent bullet with one space.  Inline Markdown is preserved.
    """
    if not isinstance(markdown_notes, str):
        raise TypeError("markdown_notes must be a str")

    section: str | None = None
    bullets: list[tuple[str | None, str]] = []
    # (marker indentation, index into ``bullets``) for the current list block.
    bullet_marks: list[tuple[int, int]] = []
    in_fence = False
    fence_char = ""
    fence_length = 0
    in_comment = False

    lines = markdown_notes.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for line in lines:
        if in_fence:
            if _is_fence_close(line, fence_char, fence_length):
                in_fence = False
            continue

        visible, in_comment = _strip_html_comments(line, in_comment)

        fence_match = _FENCE_OPEN_RE.match(visible)
        if fence_match is not None:
            marker = fence_match.group(1)
            in_fence = True
            fence_char = marker[0]
            fence_length = len(marker)
            in_comment = False
            continue

        is_heading, heading_section = _heading_category(visible)
        if is_heading:
            section = heading_section
            bullet_marks.clear()
            continue

        if _HORIZONTAL_RULE_RE.match(visible):
            continue

        bullet_match = _BULLET_RE.match(visible)
        if bullet_match is not None:
            text = (bullet_match.group(2) or "").strip()
            if not text:
                bullet_marks.clear()
                continue
            bullets.append((section, text))
            indent = len(visible) - len(visible.lstrip(" \t"))
            # A newer, less-indented bullet supersedes deeper open items.
            while bullet_marks and bullet_marks[-1][0] >= indent:
                bullet_marks.pop()
            bullet_marks.append((indent, len(bullets) - 1))
            continue

        stripped = visible.strip()
        if not stripped:
            continue
        if visible[:1] in {" ", "\t"}:
            indent = len(visible) - len(visible.lstrip(" \t"))
            for mark_indent, index in reversed(bullet_marks):
                if mark_indent <= indent:
                    category, text = bullets[index]
                    bullets[index] = (category, f"{text} {stripped}")
                    break
            continue
        bullet_marks.clear()

    highlights = {key: [] for key in _CATEGORY_KEYS}
    seen = {key: set() for key in _CATEGORY_KEYS}
    for explicit_category, text in bullets:
        category = explicit_category or _classify_fallback(text)
        if category is None or text in seen[category]:
            continue
        seen[category].add(text)
        highlights[category].append(text)
    return highlights