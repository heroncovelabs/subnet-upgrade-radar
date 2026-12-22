"""Deterministic diff of two versioned release-note heading sets.

Each side is a mapping of the form::

    {"version": "1.2.0", "headings": {"Security Fixes": ["Patched auth"]}}

where every heading maps to its body, given either as one string or as a list or
tuple of lines.  Headings are matched by their text with surrounding whitespace
removed (matching is case-sensitive).  A heading is *added* when it exists only
in ``after``, *removed* when it exists only in ``before`` and *changed* when it
exists in both with a different body.  Line-ending style, trailing whitespace on
lines and leading or trailing blank lines do not count as changes; the order of
body lines does.

Every output tuple is sorted case-insensitively (ties broken by exact text), so
the input's insertion order never affects the result.  Only the standard library
is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["ReleaseNotesDiff", "summarizeReleaseNotesDiff"]


@dataclass(frozen=True)
class ReleaseNotesDiff:
    """Headings that differ between two release-note versions."""

    before_version: str
    after_version: str
    added: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    @property
    def counts(self) -> dict[str, int]:
        """Number of headings per section, plus their ``total``."""
        added, changed, removed = len(self.added), len(self.changed), len(self.removed)
        return {
            "added": added,
            "changed": changed,
            "removed": removed,
            "total": added + changed + removed,
        }


def _body(value: Any, label: str) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, (list, tuple)) and all(isinstance(line, str) for line in value):
        text = "\n".join(value)
    else:
        raise TypeError(f"{label} heading bodies must be a str or a list/tuple of str")
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip("\n")


def _release(notes: Any, label: str) -> tuple[str, dict[str, str]]:
    """Validate one side and return its version and normalized heading bodies."""
    if not isinstance(notes, Mapping):
        raise TypeError(f"{label} must be a mapping")
    version = notes.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"{label} version must be a non-empty string")
    headings = notes.get("headings")
    if not isinstance(headings, Mapping):
        raise TypeError(f"{label} headings must be a mapping")

    normalized: dict[str, str] = {}
    for heading, value in headings.items():
        if not isinstance(heading, str):
            raise TypeError(f"{label} headings must be strings")
        key = heading.strip()
        if not key:
            raise ValueError(f"{label} headings must not be blank")
        if key in normalized:
            raise ValueError(f"{label} has duplicate heading {key!r}")
        normalized[key] = _body(value, label)
    return version.strip(), normalized


def _ordered(headings: set[str]) -> tuple[str, ...]:
    return tuple(sorted(headings, key=lambda heading: (heading.casefold(), heading)))


def summarizeReleaseNotesDiff(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> ReleaseNotesDiff:
    """Summarize added, changed and removed headings from ``before`` to ``after``.

    Raises:
        TypeError: If a side, its headings or a heading body has the wrong type.
        ValueError: If a version or heading is blank, a version is missing, or
            two headings on one side are equal after trimming.
    """
    before_version, old = _release(before, "before")
    after_version, new = _release(after, "after")
    return ReleaseNotesDiff(
        before_version=before_version,
        after_version=after_version,
        added=_ordered(new.keys() - old.keys()),
        changed=_ordered({key for key in old.keys() & new.keys() if old[key] != new[key]}),
        removed=_ordered(old.keys() - new.keys()),
    )
