"""Parse runtime upgrade changelogs into structured, deterministic entries.

A changelog is a plain-text (Markdown-flavoured) document describing one or
more runtime upgrades.  Each upgrade opens with a spec-version heading such as::

    ## Runtime upgrade 505 -> 506
    spec_version: 506

followed by bullet lines that mention pallets, call additions or removals and
optional breaking markers::

    - Pallet SubtensorModule
    - +call SubtensorModule.sudo_set_subnet_emission_weights_v2
    - -call SubtensorModule.sudo_set_subnet_emission_weights
    - Breaking: removed extrinsic SubtensorModule.sudo_set_subnet_emission_weights

Recognised call statements (case-insensitive keyword, names are preserved):

* ``+call Pallet.name`` / ``added call Pallet.name`` / ``add extrinsic Pallet.name``
* ``-call Pallet.name`` / ``removed call Pallet.name`` / ``remove extrinsic Pallet.name``

Breaking markers are ``[breaking]``, ``breaking:``, ``!breaking``, ``BREAKING``
(when followed by punctuation or end of line) and ``(breaking)``.  Lines may
also carry an inline breaking marker after the statement.

The module exposes :class:`ChangelogEntry` and
:func:`parse_protocol_upgrade_changelog`.  :func:`summarize_breaking_changes`
groups breaking statements per spec version in ascending spec order.  Only the
standard library is used and every output collection is sorted, so identical
input always produces identical results.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "ChangelogEntry",
    "parse_protocol_upgrade_changelog",
    "summarize_breaking_changes",
    "parse_spec_blocks",
    "summarize_breaking_changes",
    "BREAKING_MARKER_PATTERN",
]

#: Regular expression matching an inline breaking marker.
BREAKING_MARKER_PATTERN = re.compile(
    r"\[breaking\]|\(breaking\)|(?<!\w)breaking\s*:|!breaking\b|(?<!\w)breaking(?=\s*(?:$|[.,;!?)\]]))"
    r"|(?<!\w)(?<!-)breaking change\b",
    re.IGNORECASE,
)

_SPEC_HEADING_RE = re.compile(
    r"(?:^#{1,6}\s*(?:runtime\s+)?upgrade\s+(?:to\s+|@\s*)?|"
    r"^(?:\*\*)?(?:runtime\s+upgrade\s+|upgrade\s+(?:to|@)\s*|upgrade\s+))"
    r"(?:spec[\s_-]*version\s*)?v?(\d+)\b(?:\s*(?:->|→)\s*(?:spec[\s_-]*version\s*)?v?(\d+)\b)?",
    re.IGNORECASE,
)
_SPEC_LINE_RE = re.compile(
    r"^(?:[-*+]\s+)?(?:from\s+)?spec(?:[\s_-]*version)?\s*[:=]\s*v?(\d+)"
    r"(?:\s*(?:->|→|\bto\b)\s*(?:spec[\s_-]*version\s*)?v?(\d+))?\b",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_CALL_REF = r"([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)"
_ADD_CALL_RE = re.compile(
    r"(?<![\w+])\+\s*(?:call|extrinsic)s?\s+" + _CALL_REF + r"\b"
    r"|\badd(?:ed|s|ing)?\s+(?:call|extrinsic)s?\s+" + _CALL_REF + r"\b",
    re.IGNORECASE,
)
_REMOVE_CALL_RE = re.compile(
    r"(?<![\w-])-\s*(?:call|extrinsic)s?\s+" + _CALL_REF + r"\b"
    r"|\b(?:remove[ds]?|removing|delet(?:ed|es)?|drop(?:ped)?)\s+"
    r"(?:call|extrinsic)s?\s+" + _CALL_REF + r"\b",
    re.IGNORECASE,
)
_PALLET_KEYWORD_RE = re.compile(
    r"(?<![\w.])(?:add(?:ed|s)?|new|remove[ds]?|deprecat(?:ed|es)?)\s+pallet\s+" + _CALL_REF + r"\b",
    re.IGNORECASE,
)
_PALLET_MENTION_RE = re.compile(
    r"(?<![\w.])(?:[Pp]allet|[Pp]allets)\s+([A-Z][\w]*(?:\.[A-Z][\w]*)?)\b"
)


def _normalize_call(name: str) -> tuple[str, str | None, str]:
    """Split a ``Pallet.call`` reference into ``(normalized, pallet, item)``."""
    if "." in name:
        pallet, item = name.split(".", 1)
        return f"{pallet}.{item}", pallet, item
    return name, None, name


@dataclass(frozen=True)
class ChangelogEntry:
    """One structured entry extracted from a runtime upgrade changelog.

    Attributes:
        spec_version: Runtime spec version the entry belongs to.
        level: Zero-based ordinal of the entry's spec block inside the document.
        pallets: Sorted tuple of pallet names mentioned by the entry.
        calls_added: Sorted tuple of call references (``Pallet.call`` or a bare
            call name when no pallet is given) added by the entry.
        calls_removed: Sorted tuple of call references removed by the entry.
        breaking: Whether the entry carries a breaking marker.
        text: The original (stripped) changelog line.
    """

    spec_version: int
    text: str
    pallets: tuple[str, ...] = ()
    calls_added: tuple[str, ...] = ()
    calls_removed: tuple[str, ...] = ()
    breaking: bool = False
    level: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "pallets", tuple(sorted(set(self.pallets))))
        object.__setattr__(self, "calls_added", tuple(sorted(set(self.calls_added))))
        object.__setattr__(self, "calls_removed", tuple(sorted(set(self.calls_removed))))
        object.__setattr__(self, "breaking", bool(self.breaking))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly mapping with lists instead of tuples."""
        return {
            "spec_version": self.spec_version,
            "level": self.level,
            "pallets": list(self.pallets),
            "calls_added": list(self.calls_added),
            "calls_removed": list(self.calls_removed),
            "breaking": self.breaking,
            "text": self.text,
        }


def _is_breaking(line: str) -> bool:
    stripped = _BULLET_PREFIX_RE.sub("", line).strip()
    if stripped.upper().startswith("BREAKING CHANGE"):
        return True
    return bool(BREAKING_MARKER_PATTERN.search(stripped))


def _parse_line(spec_version: int, level: int, raw: str) -> ChangelogEntry:
    text = raw.strip()
    pallets: set[str] = set()
    added: set[str] = set()
    removed: set[str] = set()

    for pattern, bucket in ((_ADD_CALL_RE, added), (_REMOVE_CALL_RE, removed)):
        for match in pattern.finditer(text):
            name = match.group(1) or match.group(2)
            normalized, pallet, _item = _normalize_call(name)
            bucket.add(normalized)
            if pallet is not None:
                pallets.add(pallet)

    for pattern in (_PALLET_KEYWORD_RE, _PALLET_MENTION_RE):
        for match in pattern.finditer(text):
            start, end = match.span(1)
            # A dotted reference such as ``Foo.bar`` is a call path, not a pallet.
            if text[end:end + 1] == ".":
                continue
            pallets.add(match.group(1))

    return ChangelogEntry(
        spec_version=spec_version,
        text=text,
        pallets=tuple(sorted(pallets)),
        calls_added=tuple(sorted(added)),
        calls_removed=tuple(sorted(removed)),
        breaking=_is_breaking(text),
        level=level,
    )


def parse_protocol_upgrade_changelog(text: str | Iterable[str]) -> list[ChangelogEntry]:
    """Parse ``text`` into a list of :class:`ChangelogEntry` objects.

    Args:
        text: The changelog document.  An iterable of lines is also accepted.

    Returns:
        Entries ordered by spec version (ascending), then by their position
        within the document.  Empty lines and spec-version heading lines are
        not emitted as entries.

    Raises:
        TypeError: If ``text`` is neither a string nor an iterable of strings.
    """
    if isinstance(text, str):
        lines: Sequence[str] = text.splitlines()
    else:
        lines = list(text)
        if not all(isinstance(line, str) for line in lines):
            raise TypeError("changelog lines must be strings")

    entries: list[ChangelogEntry] = []
    current_spec: int | None = None
    level = -1
    in_fence = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        heading = _SPEC_HEADING_RE.match(line)
        if heading:
            current_spec = int(heading.group(2) or heading.group(1))
            level += 1
            in_fence = False
            continue
        spec_line = _SPEC_LINE_RE.match(line)
        if spec_line:
            current_spec = int(spec_line.group(2) or spec_line.group(1))
            in_fence = False
            continue
        if current_spec is None:
            # Preamble lines before the first spec heading are ignored.
            continue
        if line.startswith("#"):
            # An unrelated heading terminates the current spec block.
            current_spec = None
            continue
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        entries.append(_parse_line(current_spec, level, line))

    entries.sort(key=lambda entry: (entry.spec_version, entry.level))
    return entries


def parse_spec_blocks(
    text: str | Iterable[str],
) -> dict[int, list[ChangelogEntry]]:
    """Group all parsed entries by spec version in ascending spec order.

    This is a convenience wrapper around :func:`parse_protocol_upgrade_changelog`
    for callers that want every entry of a spec version (not only breaking
    ones) keyed by spec.  Spec versions without entries are omitted.
    """
    grouped: dict[int, list[ChangelogEntry]] = {}
    for entry in parse_protocol_upgrade_changelog(text):
        grouped.setdefault(entry.spec_version, []).append(entry)
    return {spec: grouped[spec] for spec in sorted(grouped)}


def summarize_breaking_changes(
    entries: Iterable[ChangelogEntry | Mapping[str, object]],
) -> dict[int, list[ChangelogEntry]]:
    """Group breaking entries by spec version in ascending spec order.

    Args:
        entries: A sequence of :class:`ChangelogEntry` objects or mappings
            with the same field names (for example :meth:`ChangelogEntry.to_dict`).

    Returns:
        A mapping from spec version to the breaking entries for that version,
        preserving relative order.  Spec versions with no breaking entries are
        omitted.
    """
    grouped: dict[int, list[ChangelogEntry]] = {}
    for item in entries:
        if isinstance(item, Mapping):
            entry = ChangelogEntry(
                spec_version=int(item["spec_version"]),
                text=str(item.get("text", "")),
                pallets=tuple(item.get("pallets", ())),
                calls_added=tuple(item.get("calls_added", ())),
                calls_removed=tuple(item.get("calls_removed", ())),
                breaking=bool(item.get("breaking", False)),
                level=int(item.get("level", 0)),
            )
        elif isinstance(item, ChangelogEntry):
            entry = item
        else:
            raise TypeError("entries must be ChangelogEntry instances or mappings")
        if not entry.breaking:
            continue
        grouped.setdefault(entry.spec_version, []).append(entry)
    return {spec: grouped[spec] for spec in sorted(grouped)}


def format_breaking_summary(
    entries: Iterable[ChangelogEntry | Mapping[str, object]],
) -> str:
    """Render the sorted breaking-change summary as plain text lines."""
    lines: list[str] = []
    for spec_version, group in summarize_breaking_changes(entries).items():
        lines.append(f"Spec {spec_version}: {len(group)} breaking change(s)")
        lines.extend(f"  - {entry.text}" for entry in group)
    return "\n".join(lines)
