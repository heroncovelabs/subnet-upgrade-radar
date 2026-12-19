"""Atom 1.0 and RSS 2.0 feeds for the static Capability Map site (stdlib only).

The feed announces three kinds of items:
  - ``map_update``: the Bittensor Capability Map was updated
  - ``benchmark_publication``: a benchmark result was published; only
    ``verified=True`` publications are accepted
  - ``x_article``: an X Article was released

An item is a :class:`MapUpdateItem` or a mapping with the same fields:
  - kind (one of :data:`KINDS`, required)
  - key (str, required, non-blank): stable identifier of the update,
    benchmark or article
  - title (str, required, non-blank)
  - published (datetime, required; naive values are treated as UTC)
  - link (str, required, absolute ``http(s)://`` URL)
  - summary (str, optional)
  - verified (bool, optional; must be ``True`` for benchmark publications)
  - author (str, optional; must be exactly :data:`AUTHOR`)

Every item is attributed to :data:`AUTHOR` and nobody else. Entry IDs are
derived from ``kind`` and ``key`` only, so rewording an item never changes its
identity. Items are ordered newest first, then by ID, and the clock is never
read: the feed's own timestamp is the newest item's ``published`` time (or
:data:`EMPTY_FEED_UPDATED` for an empty feed), so repeated builds of the same
items are byte-identical.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import format_datetime
from typing import Any

from ..feed_atom import _INVALID_XML, ATOM_NS, _utc, format_rfc3339

__all__ = [
    "AUTHOR",
    "KINDS",
    "MapUpdateItem",
    "build_capmap_atom_xml",
    "build_capmap_rss_xml",
]

AUTHOR = "The Ormas team"
GENERATOR = "subnet-upgrade-radar"
KINDS = ("map_update", "benchmark_publication", "x_article")
KIND_LABELS = {
    "map_update": "Capability Map update",
    "benchmark_publication": "Verified benchmark",
    "x_article": "X Article",
}
FEED_ID = "urn:subnet-upgrade-radar:capability-map:site-feed"
ENTRY_ID_PREFIX = FEED_ID + ":"
FEED_TITLE = "Bittensor Capability Map"
FEED_DESCRIPTION = (
    "Bittensor Capability Map updates, verified benchmark publications "
    f"and X Article releases by {AUTHOR}."
)
DEFAULT_SITE_URL = "https://example.org/capability-map/"
EMPTY_FEED_UPDATED = datetime(1970, 1, 1, tzinfo=timezone.utc)
_XML_DECLARATION = '<?xml version="1.0" encoding="utf-8"?>'


@dataclass(frozen=True)
class MapUpdateItem:
    """A validated feed item; ``published`` is stored in UTC."""

    kind: str
    key: str
    title: str
    published: datetime
    link: str
    summary: str = ""
    verified: bool = False
    author: str = AUTHOR

    def __post_init__(self) -> None:
        for name in ("kind", "key", "title", "link", "summary", "author"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        if not isinstance(self.verified, bool):
            raise TypeError("verified must be a bool")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not self.key.strip():
            raise ValueError("key must not be blank")
        if not self.title.strip():
            raise ValueError("title must not be blank")
        if not _is_http_url(self.link):
            raise ValueError("link must be an absolute http(s) URL")
        if self.author != AUTHOR:
            raise ValueError(f"author must be {AUTHOR!r}")
        if self.kind == "benchmark_publication" and not self.verified:
            raise ValueError("benchmark publications must be verified")
        object.__setattr__(self, "published", _utc(self.published, "published"))

    @property
    def entry_id(self) -> str:
        """Stable ID derived from ``kind`` and ``key``, independent of wording."""
        source = f"{self.kind}|{self.key.strip()}"
        return ENTRY_ID_PREFIX + hashlib.sha256(source.encode("utf-8")).hexdigest()


def _is_http_url(value: str) -> bool:
    return value.startswith(("https://", "http://")) and not any(c.isspace() for c in value)


def _coerce(item: Any) -> MapUpdateItem:
    if isinstance(item, MapUpdateItem):
        return item
    if isinstance(item, Mapping):
        return MapUpdateItem(**item)
    raise TypeError("each item must be a MapUpdateItem or a mapping")


def _ordered(items: Iterable[Any]) -> list[MapUpdateItem]:
    records = sorted(map(_coerce, items), key=lambda item: item.entry_id)
    ids = [item.entry_id for item in records]
    duplicates = sorted({entry_id for entry_id in ids if ids.count(entry_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate feed item IDs: {', '.join(duplicates)}")
    records.sort(key=lambda item: item.published, reverse=True)
    return records


def _feed_updated(records: list[MapUpdateItem]) -> datetime:
    return records[0].published if records else EMPTY_FEED_UPDATED


def _text(value: str) -> str:
    return _INVALID_XML.sub("", value.strip())


def _item_title(item: MapUpdateItem) -> str:
    return f"[{KIND_LABELS[item.kind]}] {_text(item.title)}"


def _sub(parent: ET.Element, tag: str, text: str = "", **attrs: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attrs)
    if text:
        element.text = text
    return element


def _serialize(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return _XML_DECLARATION + "\n" + ET.tostring(root, encoding="unicode") + "\n"


def _check_site_url(site_url: str) -> None:
    if not isinstance(site_url, str) or not _is_http_url(site_url):
        raise ValueError("site_url must be an absolute http(s) URL")


def build_capmap_atom_xml(items: Iterable[Any], *, site_url: str = DEFAULT_SITE_URL) -> str:
    """Render items as an Atom 1.0 document with a trailing newline."""
    _check_site_url(site_url)
    records = _ordered(items)
    feed = ET.Element("feed", xmlns=ATOM_NS)
    _sub(feed, "id", FEED_ID)
    _sub(feed, "title", FEED_TITLE)
    _sub(feed, "subtitle", FEED_DESCRIPTION)
    _sub(feed, "updated", format_rfc3339(_feed_updated(records)))
    _sub(feed, "link", rel="alternate", href=site_url)
    _sub(_sub(feed, "author"), "name", AUTHOR)
    _sub(feed, "generator", GENERATOR)
    for item in records:
        stamp = format_rfc3339(item.published)
        entry = _sub(feed, "entry")
        _sub(entry, "id", item.entry_id)
        _sub(entry, "title", _item_title(item))
        _sub(entry, "updated", stamp)
        _sub(entry, "published", stamp)
        _sub(_sub(entry, "author"), "name", AUTHOR)
        _sub(entry, "link", rel="alternate", href=item.link)
        if item.summary.strip():
            _sub(entry, "summary", _text(item.summary), type="text")
        _sub(entry, "category", term=item.kind, label=KIND_LABELS[item.kind])
    return _serialize(feed)


def build_capmap_rss_xml(items: Iterable[Any], *, site_url: str = DEFAULT_SITE_URL) -> str:
    """Render items as an RSS 2.0 document with a trailing newline.

    RSS ``<author>`` must be an e-mail address, so attribution uses the
    widely supported ``dc:creator`` element instead.
    """
    _check_site_url(site_url)
    records = _ordered(items)
    rss = ET.Element("rss", {"version": "2.0", "xmlns:dc": "http://purl.org/dc/elements/1.1/"})
    channel = _sub(rss, "channel")
    _sub(channel, "title", FEED_TITLE)
    _sub(channel, "link", site_url)
    _sub(channel, "description", FEED_DESCRIPTION)
    _sub(channel, "lastBuildDate", format_datetime(_feed_updated(records), usegmt=True))
    _sub(channel, "generator", GENERATOR)
    _sub(channel, "dc:creator", AUTHOR)
    for item in records:
        entry = _sub(channel, "item")
        _sub(entry, "title", _item_title(item))
        _sub(entry, "link", item.link)
        if item.summary.strip():
            _sub(entry, "description", _text(item.summary))
        _sub(entry, "guid", item.entry_id, isPermaLink="false")
        _sub(entry, "pubDate", format_datetime(item.published, usegmt=True))
        _sub(entry, "dc:creator", AUTHOR)
        _sub(entry, "category", item.kind)
    return _serialize(rss)
