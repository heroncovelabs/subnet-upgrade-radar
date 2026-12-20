"""Detect breaking-change markers in injected changelog entries (stdlib only).

Each changelog entry is either a plain string or a mapping with a required
``text`` string and an optional ``version`` (string or non-negative integer).
The first non-blank line of ``text`` is the *header*; any further lines are
the body. A leading Markdown bullet (``-``, ``*``, ``+``) is ignored on every
line.

Recognised breaking markers, reported by their constant names:

* :data:`MARKER_BANG` -- a Conventional Commits header with ``!`` before the
  colon, e.g. ``feat(api)!: drop v1 endpoints``;
* :data:`MARKER_FOOTER` -- a ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` line
  (upper case, as required by Conventional Commits) anywhere in the entry;
* :data:`MARKER_TAG` -- an inline ``[breaking]`` or ``(breaking)`` tag on any
  line (case-insensitive);
* :data:`MARKER_PREFIX` -- a header starting with ``breaking:``
  (case-insensitive).

:func:`detectChangelogBreakingChanges` returns one :class:`BreakingChangeEntry`
per entry that carries at least one marker, in input order. Markers are
de-duplicated and sorted, so identical input always yields identical records.
Malformed input raises ``TypeError`` or ``ValueError``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BreakingChangeEntry",
    "MARKER_BANG",
    "MARKER_FOOTER",
    "MARKER_PREFIX",
    "MARKER_TAG",
    "detectChangelogBreakingChanges",
]

MARKER_BANG = "conventional_bang"
MARKER_FOOTER = "breaking_footer"
MARKER_PREFIX = "breaking_prefix"
MARKER_TAG = "breaking_tag"

_BULLET_RE = re.compile(r"^(?:[-*+]\s+)")
_CONVENTIONAL_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?:\s*(?P<subject>.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:\s*(?P<description>.*)$")
_PREFIX_RE = re.compile(r"^breaking\s*:\s*", re.IGNORECASE)
_TAG_RE = re.compile(r"\[breaking\]|\(breaking\)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BreakingChangeEntry:
    """One changelog entry flagged as a breaking change.

    Attributes:
        index: Zero-based position of the entry in the input.
        version: Release version the entry belongs to, or ``None``.
        scope: Conventional Commits scope of the header, or ``None``.
        markers: Sorted tuple of the marker names found in the entry.
        summary: Short description: the ``BREAKING CHANGE`` footer text when
            present, otherwise the header with markers stripped.
        text: The original entry text, stripped of surrounding whitespace.
    """

    index: int
    version: str | None
    scope: str | None
    markers: tuple[str, ...]
    summary: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping with a list instead of a tuple."""
        return {
            "index": self.index,
            "version": self.version,
            "scope": self.scope,
            "markers": list(self.markers),
            "summary": self.summary,
            "text": self.text,
        }


def _collapse(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_entry(entry: Any) -> tuple[str, str | None]:
    """Return ``(text, version)`` for one injected entry."""
    if isinstance(entry, str):
        return entry.strip(), None
    if not isinstance(entry, Mapping):
        raise TypeError("each entry must be a string or a mapping")
    text = entry.get("text")
    if not isinstance(text, str):
        raise TypeError("entry['text'] must be a string")
    version = entry.get("version")
    if version is None:
        return text.strip(), None
    if isinstance(version, bool) or not isinstance(version, (str, int)):
        raise TypeError("entry['version'] must be a string or an integer")
    if isinstance(version, int) and version < 0:
        raise ValueError("entry['version'] must not be negative")
    return text.strip(), str(version).strip() or None


def _detect(index: int, text: str, version: str | None) -> BreakingChangeEntry | None:
    lines = [_BULLET_RE.sub("", line.strip()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None

    markers: set[str] = set()
    scope: str | None = None
    header = lines[0]
    subject = header

    conventional = _CONVENTIONAL_RE.match(header)
    if _PREFIX_RE.match(header):
        markers.add(MARKER_PREFIX)
        subject = _PREFIX_RE.sub("", header)
    elif conventional:
        scope = conventional.group("scope")
        subject = conventional.group("subject")
        if conventional.group("bang"):
            markers.add(MARKER_BANG)

    footer_description = ""
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer:
            markers.add(MARKER_FOOTER)
            footer_description = footer_description or footer.group("description")
        if _TAG_RE.search(line):
            markers.add(MARKER_TAG)

    if not markers:
        return None
    summary = _collapse(_TAG_RE.sub(" ", footer_description or subject))
    return BreakingChangeEntry(
        index=index,
        version=version,
        scope=scope,
        markers=tuple(sorted(markers)),
        summary=summary,
        text=text,
    )


def detectChangelogBreakingChanges(entries: Iterable[Any]) -> list[BreakingChangeEntry]:
    """Return a :class:`BreakingChangeEntry` for every breaking changelog entry.

    ``entries`` is an iterable of strings or mappings (see the module
    docstring). Entries without a breaking marker are skipped; the result keeps
    input order and records each entry's input position in ``index``.
    """
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError("entries must be an iterable of changelog entries")
    records: list[BreakingChangeEntry] = []
    for index, entry in enumerate(entries):
        text, version = _normalize_entry(entry)
        record = _detect(index, text, version)
        if record is not None:
            records.append(record)
    return records
