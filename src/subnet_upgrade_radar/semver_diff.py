"""Semantic version parsing and release bump classification (stdlib only).

:func:`parse_semver` turns a SemVer 2.0.0 string (an optional leading ``v`` is
accepted, build metadata is discarded) into ``(major, minor, patch, prerelease)``.

:func:`classify_release_bump` compares two versions and scans release notes for
breaking-change keywords, returning a plain, deterministic dict suitable for
reports and JSON output.
"""
from __future__ import annotations

import re
from typing import Any

#: Bump kinds, from most to least significant version change.
BUMP_MAJOR = "major"
BUMP_MINOR = "minor"
BUMP_PATCH = "patch"
BUMP_PRERELEASE = "prerelease"
BUMP_NONE = "none"
BUMP_DOWNGRADE = "downgrade"

_SEMVER_RE = re.compile(
    r"[vV]?"
    r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*)?",
    re.ASCII,
)

#: Canonical keyword label -> case-insensitive pattern, in reporting order.
BREAKING_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BREAKING CHANGE", re.compile(r"\bbreaking[ _-]changes?\b", re.IGNORECASE)),
    ("removed", re.compile(r"\bremoved\b", re.IGNORECASE)),
    ("deprecated", re.compile(r"\bdeprecated\b", re.IGNORECASE)),
    ("migration required", re.compile(r"\bmigration\s+required\b", re.IGNORECASE)),
)


def parse_semver(version_str: str) -> tuple[int, int, int, str]:
    """Parse ``version_str`` into ``(major, minor, patch, prerelease)``.

    Surrounding whitespace and a leading ``v``/``V`` are ignored; build metadata
    (``+...``) is dropped. ``prerelease`` is ``""`` for final releases.

    Raises:
        TypeError: if ``version_str`` is not a string.
        ValueError: if it is not a valid semantic version.
    """
    if not isinstance(version_str, str):
        raise TypeError("version_str must be a string")
    match = _SEMVER_RE.fullmatch(version_str.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version_str!r}")
    return (
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        match["prerelease"] or "",
    )


def _prerelease_key(prerelease: str) -> tuple[Any, ...]:
    """Return a sort key implementing SemVer prerelease precedence."""
    if not prerelease:
        # A final release ranks above any prerelease of the same core version.
        return (1,)
    identifiers = tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in prerelease.split(".")
    )
    return (0, identifiers)


def _precedence_key(version: tuple[int, int, int, str]) -> tuple[Any, ...]:
    major, minor, patch, prerelease = version
    return (major, minor, patch, _prerelease_key(prerelease))


def find_breaking_keywords(notes: str) -> list[str]:
    """Return the canonical breaking-change keywords found in ``notes``, in fixed order."""
    if not isinstance(notes, str):
        raise TypeError("notes must be a string")
    return [label for label, pattern in BREAKING_KEYWORDS if pattern.search(notes)]


def classify_release_bump(old_ver: str, new_ver: str, notes: str = "") -> dict[str, Any]:
    """Classify the change from ``old_ver`` to ``new_ver``.

    ``bump`` is the most significant differing core component (``major``,
    ``minor`` or ``patch``); ``prerelease`` when only the prerelease tag differs
    (including promotion to a final release); ``none`` when both versions have
    equal precedence; ``downgrade`` when ``new_ver`` precedes ``old_ver``.

    ``breaking`` is true for a major bump or when ``notes`` mention any of
    :data:`BREAKING_KEYWORDS`.
    """
    old = parse_semver(old_ver)
    new = parse_semver(new_ver)
    keywords = find_breaking_keywords(notes)

    old_key, new_key = _precedence_key(old), _precedence_key(new)
    if new_key < old_key:
        bump = BUMP_DOWNGRADE
    elif new_key == old_key:
        bump = BUMP_NONE
    elif new[0] != old[0]:
        bump = BUMP_MAJOR
    elif new[1] != old[1]:
        bump = BUMP_MINOR
    elif new[2] != old[2]:
        bump = BUMP_PATCH
    else:
        bump = BUMP_PRERELEASE

    return {
        "old": old,
        "new": new,
        "bump": bump,
        "is_prerelease": bool(new[3]),
        "breaking_keywords": keywords,
        "breaking": bump == BUMP_MAJOR or bool(keywords),
    }
