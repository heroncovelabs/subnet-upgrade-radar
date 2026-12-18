"""RFC 5545 iCalendar (.ics) export for subnet runtime upgrades and tempo windows.

Pure standard library. Output uses CRLF line endings, UTC timestamps, escaped
TEXT values, 75-octet line folding and deterministic UIDs derived from the
event contents (no wall-clock or random input), so repeated renders of the
same events are byte-identical.

Each event is a mapping or object exposing:
  - start (datetime, required; naive values are treated as UTC)
  - end (datetime, optional; must not precede start)
  - subnet_id (int or str, optional)
  - kind (str, default "upgrade"; e.g. "upgrade" or "tempo")
  - summary, description, location (str, optional)
  - uid (str, optional; overrides the derived UID)
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

__all__ = ["render_upgrade_ics", "escape_text", "fold_line", "make_uid"]

PRODID = "-//subnet-upgrade-radar//Upgrade Radar//EN"
UID_DOMAIN = "subnet-upgrade-radar"
_MAX_OCTETS = 75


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


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M%SZ")


def escape_text(value: Any) -> str:
    """Escape a value for use as an RFC 5545 TEXT property value."""
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace(";", "\\;").replace(",", "\\,")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("\n", "\\n")


def fold_line(line: str) -> str:
    """Fold a content line so each physical line is at most 75 octets.

    Continuation lines start with a single space. Multi-byte UTF-8 characters
    are never split across lines.
    """
    if len(line.encode("utf-8")) <= _MAX_OCTETS:
        return line
    parts: list[str] = []
    current = ""
    current_len = 0
    limit = _MAX_OCTETS
    for char in line:
        width = len(char.encode("utf-8"))
        if current_len + width > limit:
            parts.append(current)
            current = ""
            current_len = 0
            limit = _MAX_OCTETS - 1  # room for the leading space
        current += char
        current_len += width
    parts.append(current)
    return "\r\n ".join(parts)


def make_uid(kind: str, subnet_id: Any, start: datetime, summary: str) -> str:
    """Deterministic UID derived from the event identity."""
    key = "|".join([kind, str(subnet_id), _fmt(start), summary])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return f"{digest}@{UID_DOMAIN}"


def _event_record(event: Any) -> dict[str, Any]:
    start = _utc(_field(event, "start"), "start")
    end_raw = _field(event, "end")
    end = _utc(end_raw, "end") if end_raw is not None else None
    if end is not None and end < start:
        raise ValueError("event end precedes start")
    kind = str(_field(event, "kind", "upgrade") or "upgrade")
    subnet_id = _field(event, "subnet_id")
    if subnet_id is None:
        default_summary = f"{kind.capitalize()}"
    else:
        default_summary = f"Subnet {subnet_id} {kind}"
    summary = str(_field(event, "summary") or default_summary)
    uid = _field(event, "uid")
    if not uid:
        uid = make_uid(kind, subnet_id, start, summary)
    return {
        "start": start,
        "end": end,
        "uid": str(uid),
        "summary": summary,
        "description": _field(event, "description"),
        "location": _field(event, "location"),
    }


def _vevent_lines(rec: dict[str, Any]) -> list[str]:
    lines = [
        "BEGIN:VEVENT",
        f"UID:{escape_text(rec['uid'])}",
        f"DTSTAMP:{_fmt(rec['start'])}",
        f"DTSTART:{_fmt(rec['start'])}",
    ]
    if rec["end"] is not None:
        lines.append(f"DTEND:{_fmt(rec['end'])}")
    lines.append(f"SUMMARY:{escape_text(rec['summary'])}")
    if rec["description"]:
        lines.append(f"DESCRIPTION:{escape_text(rec['description'])}")
    if rec["location"]:
        lines.append(f"LOCATION:{escape_text(rec['location'])}")
    lines.append("END:VEVENT")
    return lines


def render_upgrade_ics(
    events: Iterable[Any],
    *,
    calendar_name: str = "Bittensor Upgrade Radar",
) -> str:
    """Render events as an RFC 5545 VCALENDAR document.

    Events are sorted by (start, uid) for determinism. Returns a string with
    CRLF line endings and a trailing CRLF.
    """
    records = sorted(
        (_event_record(ev) for ev in events),
        key=lambda r: (r["start"], r["uid"]),
    )
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"PRODID:{PRODID}",
        "CALSCALE:GREGORIAN",
        f"X-WR-CALNAME:{escape_text(calendar_name)}",
    ]
    for rec in records:
        lines.extend(_vevent_lines(rec))
    lines.append("END:VCALENDAR")
    return "\r\n".join(fold_line(line) for line in lines) + "\r\n"
