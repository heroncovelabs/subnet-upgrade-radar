"""Cross-lane markdown inbox SLA tracking.

A shared inbox is a markdown document in which every entry starts with a
level-two heading carrying a UTC timestamp and pipe-separated fields::

    ## 2026-12-20T09:15:00Z | from: public-repo | to: private-repo | id: REQ-1 | kind: request
    Please confirm the Graded review window.

    ## 2026-12-20T11:00:00Z | from: private-repo | to: public-repo | id: RE-1 | kind: reply | re: REQ-1
    Confirmed.

Text before the first entry heading is treated as preamble and ignored.
A request is answered once its recipient lane posts a ``reply`` whose ``re``
field names the request, at or after the request time and no later than the
evaluation instant. Unanswered requests whose response window (configured
per responding lane, in seconds) has elapsed are reported as breaches.

All functions are pure and deterministic: the evaluation instant is always
passed in explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "KIND_NOTE",
    "KIND_REPLY",
    "KIND_REQUEST",
    "KINDS",
    "InboxEntry",
    "InboxParseError",
    "SlaBreach",
    "find_sla_breaches",
    "parse_inbox",
    "render_breach_report",
    "track_inbox_sla",
]

KIND_REQUEST = "request"
KIND_REPLY = "reply"
KIND_NOTE = "note"
KINDS = (KIND_REQUEST, KIND_REPLY, KIND_NOTE)

SIGNATURE = "The Ormas team"

_HEADER_PREFIX = "## "
_REQUIRED_FIELDS = ("from", "to", "id", "kind")
_OPTIONAL_FIELDS = ("re",)
_TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|\+00:00)$"
)
_LANE_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class InboxParseError(ValueError):
    """Raised when an inbox document is malformed; carries the line number."""

    def __init__(self, line_no: int, message: str) -> None:
        super().__init__(f"line {line_no}: {message}")
        self.line_no = line_no


@dataclass(frozen=True)
class InboxEntry:
    """One parsed inbox entry."""

    entry_id: str
    timestamp: datetime
    from_lane: str
    to_lane: str
    kind: str
    reply_to: str | None
    body: str
    line_no: int


@dataclass(frozen=True)
class SlaBreach:
    """An unanswered request whose response window has elapsed."""

    entry_id: str
    from_lane: str
    to_lane: str
    requested_at: datetime
    deadline: datetime
    overdue_seconds: int


def _parse_timestamp(text: str, line_no: int) -> datetime:
    if not _TIMESTAMP_RE.match(text):
        raise InboxParseError(
            line_no, f"timestamp {text!r} must be ISO-8601 UTC (suffix 'Z' or '+00:00')"
        )
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InboxParseError(line_no, f"invalid timestamp {text!r}: {exc}") from None
    return parsed.astimezone(timezone.utc)


def _parse_fields(segments: list[str], line_no: int) -> dict[str, str]:
    fields: dict[str, str] = {}
    for segment in segments:
        key, sep, value = segment.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not sep or not key or not value:
            raise InboxParseError(line_no, f"field {segment.strip()!r} must be 'key: value'")
        if key not in _REQUIRED_FIELDS and key not in _OPTIONAL_FIELDS:
            raise InboxParseError(line_no, f"unknown field {key!r}")
        if key in fields:
            raise InboxParseError(line_no, f"duplicate field {key!r}")
        fields[key] = value
    missing = [key for key in _REQUIRED_FIELDS if key not in fields]
    if missing:
        raise InboxParseError(line_no, f"missing field(s): {', '.join(missing)}")
    return fields


def _parse_header(line: str, line_no: int) -> tuple[datetime, dict[str, str]]:
    segments = line[len(_HEADER_PREFIX):].split("|")
    timestamp = _parse_timestamp(segments[0].strip(), line_no)
    fields = _parse_fields(segments[1:], line_no)

    for lane_key in ("from", "to"):
        lane = fields[lane_key].lower()
        if not _LANE_RE.match(lane):
            raise InboxParseError(line_no, f"invalid {lane_key} lane {fields[lane_key]!r}")
        fields[lane_key] = lane
    if fields["from"] == fields["to"]:
        raise InboxParseError(line_no, "entry must cross lanes ('from' equals 'to')")

    for id_key in ("id", "re"):
        if id_key in fields and not _ID_RE.match(fields[id_key]):
            raise InboxParseError(line_no, f"invalid {id_key} {fields[id_key]!r}")

    kind = fields["kind"].lower()
    if kind not in KINDS:
        raise InboxParseError(line_no, f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
    fields["kind"] = kind
    if kind == KIND_REPLY and "re" not in fields:
        raise InboxParseError(line_no, "reply entries require a 're' field")
    if kind != KIND_REPLY and "re" in fields:
        raise InboxParseError(line_no, "only reply entries may carry a 're' field")
    return timestamp, fields


def parse_inbox(markdown: str) -> list[InboxEntry]:
    """Parse a markdown inbox into entries in document order.

    Raises ``TypeError`` for non-string input and ``InboxParseError`` for
    malformed headings, duplicate ids, or replies naming unknown requests.
    """
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be str, got {type(markdown).__name__}")

    headers: list[tuple[int, datetime, dict[str, str], list[str]]] = []
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        if line.startswith(_HEADER_PREFIX):
            timestamp, fields = _parse_header(line, line_no)
            headers.append((line_no, timestamp, fields, []))
        elif headers:
            headers[-1][3].append(line)

    entries: list[InboxEntry] = []
    seen: dict[str, int] = {}
    for line_no, timestamp, fields, body_lines in headers:
        entry_id = fields["id"]
        if entry_id in seen:
            raise InboxParseError(
                line_no, f"duplicate id {entry_id!r} (first seen on line {seen[entry_id]})"
            )
        seen[entry_id] = line_no
        entries.append(
            InboxEntry(
                entry_id=entry_id,
                timestamp=timestamp,
                from_lane=fields["from"],
                to_lane=fields["to"],
                kind=fields["kind"],
                reply_to=fields.get("re"),
                body="\n".join(body_lines).strip(),
                line_no=line_no,
            )
        )

    requests = {entry.entry_id for entry in entries if entry.kind == KIND_REQUEST}
    for entry in entries:
        if entry.reply_to is not None and entry.reply_to not in requests:
            raise InboxParseError(
                entry.line_no, f"reply references unknown request {entry.reply_to!r}"
            )
    return entries


def _validate_window(lane: str, seconds: object) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError(f"response window for {lane!r} must be int seconds")
    if seconds <= 0:
        raise ValueError(f"response window for {lane!r} must be positive, got {seconds}")
    return seconds


def _validate_now(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise TypeError(f"now must be a datetime, got {type(now).__name__}")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def find_sla_breaches(
    entries: Iterable[InboxEntry],
    windows: Mapping[str, int],
    now: datetime,
    default_window_s: int | None = None,
) -> list[SlaBreach]:
    """Return unanswered requests past their response window as of ``now``.

    ``windows`` maps a responding (``to``) lane to its window in seconds;
    ``default_window_s`` covers lanes without an explicit window. A request
    whose lane has no window at all raises ``ValueError``. Requests stamped
    after ``now`` are ignored. Breaches are ordered by deadline, then id.
    """
    if not isinstance(windows, Mapping):
        raise TypeError("windows must be a mapping of lane to seconds")
    checked_windows = {
        str(lane).lower(): _validate_window(str(lane), seconds)
        for lane, seconds in windows.items()
    }
    if default_window_s is not None:
        default_window_s = _validate_window("default", default_window_s)
    now_utc = _validate_now(now)

    entry_list = list(entries)
    for entry in entry_list:
        if not isinstance(entry, InboxEntry):
            raise TypeError(f"entries must be InboxEntry, got {type(entry).__name__}")

    answered: set[str] = set()
    requests = {e.entry_id: e for e in entry_list if e.kind == KIND_REQUEST}
    for entry in entry_list:
        request = requests.get(entry.reply_to) if entry.reply_to else None
        if (
            request is not None
            and entry.from_lane == request.to_lane
            and request.timestamp <= entry.timestamp <= now_utc
        ):
            answered.add(request.entry_id)

    breaches: list[SlaBreach] = []
    for request in requests.values():
        if request.entry_id in answered or request.timestamp > now_utc:
            continue
        window = checked_windows.get(request.to_lane, default_window_s)
        if window is None:
            raise ValueError(f"no response window configured for lane {request.to_lane!r}")
        deadline = request.timestamp + timedelta(seconds=window)
        if now_utc > deadline:
            breaches.append(
                SlaBreach(
                    entry_id=request.entry_id,
                    from_lane=request.from_lane,
                    to_lane=request.to_lane,
                    requested_at=request.timestamp,
                    deadline=deadline,
                    overdue_seconds=int((now_utc - deadline).total_seconds()),
                )
            )
    breaches.sort(key=lambda breach: (breach.deadline, breach.entry_id))
    return breaches


def track_inbox_sla(
    markdown: str,
    windows: Mapping[str, int],
    now: datetime,
    default_window_s: int | None = None,
) -> list[SlaBreach]:
    """Parse ``markdown`` and return its SLA breaches as of ``now``."""
    return find_sla_breaches(parse_inbox(markdown), windows, now, default_window_s)


def _format_utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def render_breach_report(breaches: Iterable[SlaBreach], now: datetime) -> str:
    """Render breaches as a markdown report signed by the Ormas team."""
    now_utc = _validate_now(now)
    breach_list = list(breaches)
    lines = [f"# Inbox SLA report ({_format_utc(now_utc)})", ""]
    if not breach_list:
        lines.append("All requests are answered or within their response window.")
    else:
        lines.extend(
            [
                "| Request | From | To | Requested | Deadline | Overdue (s) |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for breach in breach_list:
            lines.append(
                f"| {breach.entry_id} | {breach.from_lane} | {breach.to_lane} | "
                f"{_format_utc(breach.requested_at)} | {_format_utc(breach.deadline)} | "
                f"{breach.overdue_seconds} |"
            )
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
