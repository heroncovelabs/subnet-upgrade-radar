"""RFC 4287 Atom 1.0 feed export for subnet runtime upgrades.

Pure standard library. Output is UTF-8-safe XML text with LF line endings,
RFC 3339 UTC timestamps (``YYYY-MM-DDTHH:MM:SSZ``), escaped character data and
deterministic entry IDs derived from event identity (no wall-clock or random
input), so repeated renders of the same events are byte-identical.

Each event is a mapping or object exposing:
  - start (datetime, required; naive values are treated as UTC)
  - subnet_id (int or str, optional)
  - kind (str, default "upgrade")
  - summary (str, optional; used as entry title, with a derived default)
  - description (str, optional; used as entry summary)
  - link (str, optional)
  - uid (str, optional; overrides the derived entry ID source)
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

__all__ = ["render_upgrade_atom_feed", "escape_xml", "make_entry_id", "format_rfc3339"]

ATOM_NS = "http://www.w3.org/2005/Atom"
GENERATOR = "subnet-upgrade-radar"
ID_PREFIX = "urn:subnet-upgrade-radar:"

# Characters not allowed in XML 1.0 documents (C0 controls except tab/LF/CR,
# plus surrogates and U+FFFE/U+FFFF).
_INVALID_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _field(event: Any, name: str, default: Any = None) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def _utc(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def format_rfc3339(value: Any, name: str = "timestamp") -> str:
    """Format a datetime as RFC 3339 UTC, e.g. ``2024-01-02T03:04:05Z``."""
    return _utc(value, name).strftime("%Y-%m-%dT%H:%M:%SZ")


def escape_xml(value: Any) -> str:
    """Escape a value for use as XML character data or attribute content."""
    text = _INVALID_XML.sub("", str(value))
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def make_entry_id(feed_id: str, kind: str, subnet_id: Any, start: datetime, summary: str) -> str:
    """Stable Atom entry ID derived from the event identity."""
    key = "|".join([feed_id, kind, str(subnet_id), format_rfc3339(start), summary])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"{ID_PREFIX}{digest}"


def _entry_lines(feed_id: str, event: Any) -> tuple[datetime, list[str]]:
    start = _utc(_field(event, "start"), "start")
    kind = str(_field(event, "kind", "upgrade") or "upgrade")
    subnet_id = _field(event, "subnet_id")
    if subnet_id is None:
        default_title = kind.capitalize()
    else:
        default_title = f"Subnet {subnet_id} {kind}"
    title = str(_field(event, "summary") or default_title)
    description = _field(event, "description")
    link = _field(event, "link")
    uid = _field(event, "uid")
    if uid:
        entry_id = f"{ID_PREFIX}{hashlib.sha256(str(uid).encode('utf-8')).hexdigest()}"
    else:
        entry_id = make_entry_id(feed_id, kind, subnet_id, start, title)
    stamp = format_rfc3339(start)
    lines = [
        "  <entry>",
        f"    <title>{escape_xml(title)}</title>",
        f"    <id>{escape_xml(entry_id)}</id>",
        f"    <updated>{stamp}</updated>",
        f"    <published>{stamp}</published>",
    ]
    if link:
        lines.append(f'    <link href="{escape_xml(link)}"/>')
    if description:
        lines.append(f'    <summary type="text">{escape_xml(description)}</summary>')
    lines.append(f"    <category term=\"{escape_xml(kind)}\"/>")
    lines.append("  </entry>")
    return start, lines


def render_upgrade_atom_feed(
    events: Iterable[Any],
    *,
    feed_id: str,
    title: str,
    updated_utc: Any,
) -> str:
    """Render events as an RFC 4287 Atom 1.0 feed document.

    ``updated_utc`` is the feed-level ``<updated>`` timestamp (a datetime;
    naive values are treated as UTC). Entries are sorted by (start, id) so the
    output is deterministic. Returns an XML string with a trailing newline.
    """
    feed_updated = format_rfc3339(updated_utc, "updated_utc")
    records = []
    for ev in events:
        start, lines = _entry_lines(feed_id, ev)
        entry_id = lines[2][len("    <id>"):-len("</id>")]
        records.append((start, entry_id, lines))
    records.sort(key=lambda r: (r[0], r[1]))

    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<feed xmlns="{ATOM_NS}">',
        f"  <id>{escape_xml(feed_id)}</id>",
        f"  <title>{escape_xml(title)}</title>",
        f"  <updated>{feed_updated}</updated>",
        f'  <generator>{escape_xml(GENERATOR)}</generator>',
    ]
    for _, _, lines in records:
        out.extend(lines)
    out.append("</feed>")
    return "\n".join(out) + "\n"
