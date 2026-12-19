"""RSS 2.0 and Atom 1.0 changelog feeds for the capability map (stdlib only).

The feed announces three kinds of capability-map events:
  - ``capability_verified``: a capability was newly verified
  - ``integration_reproduced``: an integration was independently reproduced
  - ``rfc_opened``: a new Request for Capabilities was opened

An event is a :class:`ChangelogEvent` or a mapping with the same fields:
  - kind (one of :data:`KINDS`, required)
  - key (str, required, non-blank): stable identifier of the capability,
    integration or RFC the event is about
  - title (str, required, non-blank)
  - occurred (datetime, required; naive values are treated as UTC)
  - summary (str, optional)
  - link (str, optional)
  - guid (str, optional; overrides the derived GUID source)

GUIDs are derived from ``kind`` and ``key`` only (or the explicit ``guid``), so
rewording an event never changes its identity. Items are ordered newest first,
then by GUID, and no wall-clock or random input is used: repeated renders of
the same events are byte-identical. ``since`` keeps only events that occurred
strictly after a cut-off and ``limit`` caps the number of items, which together
select the "newly" changed entries for a feed refresh.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from email.utils import format_datetime
from typing import Any

from ..feed_atom import ATOM_NS, _utc, escape_xml, format_rfc3339

__all__ = [
    "KINDS",
    "ChangelogEvent",
    "changelog_guid",
    "select_changelog_events",
    "render_changelog_rss",
    "render_changelog_atom",
]

GENERATOR = "subnet-upgrade-radar"
GUID_PREFIX = "urn:subnet-upgrade-radar:capability-map:"
KINDS = ("capability_verified", "integration_reproduced", "rfc_opened")
KIND_LABELS = {
    "capability_verified": "Verified capability",
    "integration_reproduced": "Reproduced integration",
    "rfc_opened": "New RFC",
}


@dataclass(frozen=True)
class ChangelogEvent:
    """A validated capability-map changelog event; ``occurred`` is stored in UTC."""

    kind: str
    key: str
    title: str
    occurred: datetime
    summary: str = ""
    link: str = ""
    guid: str = ""

    def __post_init__(self) -> None:
        for name in ("kind", "key", "title", "summary", "link", "guid"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not self.key.strip():
            raise ValueError("key must not be blank")
        if not self.title.strip():
            raise ValueError("title must not be blank")
        object.__setattr__(self, "occurred", _utc(self.occurred, "occurred"))


def _coerce(event: Any) -> ChangelogEvent:
    if isinstance(event, ChangelogEvent):
        return event
    if isinstance(event, Mapping):
        return ChangelogEvent(**event)
    raise TypeError("each event must be a ChangelogEvent or a mapping")


def changelog_guid(event: ChangelogEvent | Mapping[str, Any]) -> str:
    """Return the stable GUID of an event, independent of its wording."""
    ev = _coerce(event)
    source = ev.guid or f"{ev.kind}|{ev.key.strip()}"
    return GUID_PREFIX + hashlib.sha256(source.encode("utf-8")).hexdigest()


def select_changelog_events(
    events: Iterable[Any],
    *,
    since: datetime | None = None,
    limit: int | None = None,
) -> list[tuple[str, ChangelogEvent]]:
    """Return ``(guid, event)`` pairs newest first, ties broken by GUID.

    Events at or before ``since`` are dropped and at most ``limit`` remain.
    Duplicate GUIDs are rejected so a feed never lists an item twice.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an int")
        if limit < 0:
            raise ValueError("limit must be >= 0")
    records = [(changelog_guid(ev), ev) for ev in map(_coerce, events)]
    guids = [guid for guid, _ in records]
    duplicates = sorted({guid for guid in guids if guids.count(guid) > 1})
    if duplicates:
        raise ValueError(f"duplicate changelog GUIDs: {', '.join(duplicates)}")
    if since is not None:
        cutoff = _utc(since, "since")
        records = [r for r in records if r[1].occurred > cutoff]
    records.sort(key=lambda r: r[0])
    records.sort(key=lambda r: r[1].occurred, reverse=True)
    return records if limit is None else records[:limit]


def _feed_updated(records: list[tuple[str, ChangelogEvent]], updated: Any) -> datetime:
    if updated is not None:
        return _utc(updated, "updated")
    if not records:
        raise ValueError("updated is required when there are no events")
    return records[0][1].occurred


def _item_title(ev: ChangelogEvent) -> str:
    return f"[{KIND_LABELS[ev.kind]}] {ev.title.strip()}"


def _rfc822(value: datetime) -> str:
    return format_datetime(value, usegmt=True)


def render_changelog_rss(
    events: Iterable[Any],
    *,
    title: str,
    link: str,
    description: str,
    updated: datetime | None = None,
    since: datetime | None = None,
    limit: int | None = None,
) -> str:
    """Render events as an RSS 2.0 document with a trailing newline.

    ``updated`` sets ``<lastBuildDate>``; it defaults to the newest selected
    event's ``occurred`` time and is required when no events are selected.
    """
    records = select_changelog_events(events, since=since, limit=limit)
    build_date = _rfc822(_feed_updated(records, updated))
    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<rss version="2.0">',
        "  <channel>",
        f"    <title>{escape_xml(title)}</title>",
        f"    <link>{escape_xml(link)}</link>",
        f"    <description>{escape_xml(description)}</description>",
        f"    <lastBuildDate>{build_date}</lastBuildDate>",
        f"    <generator>{GENERATOR}</generator>",
    ]
    for guid, ev in records:
        out.append("    <item>")
        out.append(f"      <title>{escape_xml(_item_title(ev))}</title>")
        if ev.link:
            out.append(f"      <link>{escape_xml(ev.link)}</link>")
        if ev.summary:
            out.append(f"      <description>{escape_xml(ev.summary)}</description>")
        out.append(f'      <guid isPermaLink="false">{guid}</guid>')
        out.append(f"      <pubDate>{_rfc822(ev.occurred)}</pubDate>")
        out.append(f"      <category>{ev.kind}</category>")
        out.append("    </item>")
    out.extend(["  </channel>", "</rss>"])
    return "\n".join(out) + "\n"


def render_changelog_atom(
    events: Iterable[Any],
    *,
    feed_id: str,
    title: str,
    link: str = "",
    updated: datetime | None = None,
    since: datetime | None = None,
    limit: int | None = None,
) -> str:
    """Render events as an Atom 1.0 document with a trailing newline.

    ``updated`` sets the feed-level ``<updated>``; it defaults to the newest
    selected event's ``occurred`` time and is required when no events are
    selected.
    """
    records = select_changelog_events(events, since=since, limit=limit)
    feed_updated = format_rfc3339(_feed_updated(records, updated))
    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<feed xmlns="{ATOM_NS}">',
        f"  <id>{escape_xml(feed_id)}</id>",
        f"  <title>{escape_xml(title)}</title>",
        f"  <updated>{feed_updated}</updated>",
    ]
    if link:
        out.append(f'  <link rel="alternate" href="{escape_xml(link)}"/>')
    out.append(f"  <author><name>{GENERATOR}</name></author>")
    out.append(f"  <generator>{GENERATOR}</generator>")
    for guid, ev in records:
        stamp = format_rfc3339(ev.occurred)
        out.append("  <entry>")
        out.append(f"    <id>{guid}</id>")
        out.append(f"    <title>{escape_xml(_item_title(ev))}</title>")
        out.append(f"    <updated>{stamp}</updated>")
        out.append(f"    <published>{stamp}</published>")
        if ev.link:
            out.append(f'    <link rel="alternate" href="{escape_xml(ev.link)}"/>')
        if ev.summary:
            out.append(f'    <summary type="text">{escape_xml(ev.summary)}</summary>')
        out.append(f'    <category term="{ev.kind}"/>')
        out.append("  </entry>")
    out.append("</feed>")
    return "\n".join(out) + "\n"
