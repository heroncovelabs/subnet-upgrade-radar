"""RSS 2.0 and Atom 1.0 feeds of Finney runtime upgrade advisories (stdlib only).

An advisory is an :class:`UpgradeAdvisory` or a mapping with the same fields:
  - spec_version (int >= 0, required): runtime spec version being rolled out
  - title (str, required, non-blank)
  - published (datetime, required; naive values are treated as UTC)
  - summary (str, optional)
  - link (str, optional)
  - severity ("info" or "breaking", default "info")
  - network (str, default "finney")
  - guid (str, optional; overrides the derived GUID source)

GUIDs are derived from ``network`` and ``spec_version`` only (or the explicit
``guid``), so editing an advisory's title or summary never changes its identity
and feed readers do not show it twice. Items are ordered newest first, then by
GUID, and no wall-clock or random input is used: repeated renders of the same
advisories are byte-identical. Character data is XML-escaped with control
characters that XML 1.0 forbids removed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from email.utils import format_datetime
from typing import Any

from .feed_atom import ATOM_NS, _utc, escape_xml, format_rfc3339

__all__ = [
    "UpgradeAdvisory",
    "advisory_guid",
    "render_advisory_rss",
    "render_advisory_atom",
]

GENERATOR = "subnet-upgrade-radar"
GUID_PREFIX = "urn:subnet-upgrade-radar:advisory:"
DEFAULT_NETWORK = "finney"
SEVERITIES = ("info", "breaking")


@dataclass(frozen=True)
class UpgradeAdvisory:
    """A validated runtime upgrade advisory; ``published`` is stored in UTC."""

    spec_version: int
    title: str
    published: datetime
    summary: str = ""
    link: str = ""
    severity: str = "info"
    network: str = DEFAULT_NETWORK
    guid: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.spec_version, bool) or not isinstance(self.spec_version, int):
            raise TypeError("spec_version must be an int")
        if self.spec_version < 0:
            raise ValueError("spec_version must be >= 0")
        for name in ("title", "summary", "link", "severity", "network", "guid"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        if not self.title.strip():
            raise ValueError("title must not be blank")
        if not self.network.strip():
            raise ValueError("network must not be blank")
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        object.__setattr__(self, "published", _utc(self.published, "published"))


def _coerce(advisory: Any) -> UpgradeAdvisory:
    if isinstance(advisory, UpgradeAdvisory):
        return advisory
    if isinstance(advisory, Mapping):
        return UpgradeAdvisory(**advisory)
    raise TypeError("each advisory must be an UpgradeAdvisory or a mapping")


def advisory_guid(advisory: UpgradeAdvisory | Mapping[str, Any]) -> str:
    """Return the stable GUID of an advisory, independent of its wording."""
    adv = _coerce(advisory)
    key = adv.guid or f"{adv.network.strip().lower()}|{adv.spec_version}"
    return GUID_PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()


def _ordered(advisories: Iterable[Any]) -> list[tuple[str, UpgradeAdvisory]]:
    """Coerce advisories and sort newest first, ties broken by GUID."""
    records = [(advisory_guid(adv), adv) for adv in map(_coerce, advisories)]
    guids = [guid for guid, _ in records]
    duplicates = sorted({guid for guid in guids if guids.count(guid) > 1})
    if duplicates:
        raise ValueError(f"duplicate advisory GUIDs: {', '.join(duplicates)}")
    records.sort(key=lambda r: r[0])
    records.sort(key=lambda r: r[1].published, reverse=True)
    return records


def _feed_updated(records: list[tuple[str, UpgradeAdvisory]], updated: Any) -> datetime:
    if updated is not None:
        return _utc(updated, "updated")
    if not records:
        raise ValueError("updated is required when there are no advisories")
    return records[0][1].published


def _item_title(adv: UpgradeAdvisory) -> str:
    prefix = "[BREAKING] " if adv.severity == "breaking" else ""
    return f"{prefix}{adv.title.strip()}"


def _rfc822(value: datetime) -> str:
    return format_datetime(value, usegmt=True)


def render_advisory_rss(
    advisories: Iterable[Any],
    *,
    title: str,
    link: str,
    description: str,
    updated: datetime | None = None,
) -> str:
    """Render advisories as an RSS 2.0 document with a trailing newline.

    ``updated`` sets ``<lastBuildDate>``; it defaults to the newest advisory's
    ``published`` time and is required when there are no advisories.
    """
    records = _ordered(advisories)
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
    for guid, adv in records:
        out.append("    <item>")
        out.append(f"      <title>{escape_xml(_item_title(adv))}</title>")
        if adv.link:
            out.append(f"      <link>{escape_xml(adv.link)}</link>")
        if adv.summary:
            out.append(f"      <description>{escape_xml(adv.summary)}</description>")
        out.append(f'      <guid isPermaLink="false">{guid}</guid>')
        out.append(f"      <pubDate>{_rfc822(adv.published)}</pubDate>")
        out.append(f"      <category>{adv.severity}</category>")
        out.append(f"      <category>{escape_xml(adv.network)}</category>")
        out.append("    </item>")
    out.extend(["  </channel>", "</rss>"])
    return "\n".join(out) + "\n"


def render_advisory_atom(
    advisories: Iterable[Any],
    *,
    feed_id: str,
    title: str,
    link: str = "",
    updated: datetime | None = None,
) -> str:
    """Render advisories as an Atom 1.0 document with a trailing newline.

    ``updated`` sets the feed-level ``<updated>``; it defaults to the newest
    advisory's ``published`` time and is required when there are no advisories.
    """
    records = _ordered(advisories)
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
    for guid, adv in records:
        stamp = format_rfc3339(adv.published)
        out.append("  <entry>")
        out.append(f"    <id>{guid}</id>")
        out.append(f"    <title>{escape_xml(_item_title(adv))}</title>")
        out.append(f"    <updated>{stamp}</updated>")
        out.append(f"    <published>{stamp}</published>")
        if adv.link:
            out.append(f'    <link rel="alternate" href="{escape_xml(adv.link)}"/>')
        if adv.summary:
            out.append(f'    <summary type="text">{escape_xml(adv.summary)}</summary>')
        out.append(f'    <category term="{adv.severity}"/>')
        out.append(f'    <category term="{escape_xml(adv.network)}"/>')
        out.append("  </entry>")
    out.append("</feed>")
    return "\n".join(out) + "\n"
