"""Parse ops-watchdog heartbeat logs and verify the 5-minute sweep cadence.

Each heartbeat line starts with an ISO-8601 timestamp (UTC ``Z`` or offset),
followed by free text containing the word ``heartbeat``. Standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional

EXPECTED_INTERVAL_SECONDS = 300
DEFAULT_TOLERANCE_SECONDS = 30
DEFAULT_DEAD_MAN_SECONDS = 900


@dataclass(frozen=True)
class Heartbeat:
    line_no: int
    timestamp: datetime
    message: str


@dataclass(frozen=True)
class Gap:
    start: datetime
    end: datetime
    seconds: float
    missed_sweeps: int
    severity: str  # "late" or "silent"


@dataclass(frozen=True)
class HeartbeatReport:
    heartbeats: tuple
    malformed_lines: tuple
    gaps: tuple
    out_of_order: tuple
    duplicates: int
    cadence_ok: bool
    trailing_silence: Optional[Gap]


def parse_timestamp(text: str) -> datetime:
    text = text.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_line(line: str, line_no: int = 1) -> Optional[Heartbeat]:
    stripped = line.strip()
    if not stripped:
        return None
    parts = stripped.split(None, 1)
    try:
        ts = parse_timestamp(parts[0])
    except ValueError:
        return None
    message = parts[1] if len(parts) > 1 else ""
    if "heartbeat" not in message.lower():
        return None
    return Heartbeat(line_no, ts, message)


def _classify(seconds, interval, tolerance, dead_man):
    if seconds >= dead_man:
        return "silent"
    if seconds > interval + tolerance:
        return "late"
    return None


def analyze_heartbeats(
    lines: Iterable[str],
    now: Optional[datetime] = None,
    interval_seconds: int = EXPECTED_INTERVAL_SECONDS,
    tolerance_seconds: int = DEFAULT_TOLERANCE_SECONDS,
    dead_man_seconds: int = DEFAULT_DEAD_MAN_SECONDS,
) -> HeartbeatReport:
    beats: List[Heartbeat] = []
    malformed: List[int] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        hb = parse_line(line, n)
        if hb is None:
            malformed.append(n)
        else:
            beats.append(hb)

    out_of_order = []
    for prev, cur in zip(beats, beats[1:]):
        if cur.timestamp < prev.timestamp:
            out_of_order.append(cur.line_no)

    ordered = sorted(beats, key=lambda b: (b.timestamp, b.line_no))
    gaps: List[Gap] = []
    duplicates = 0
    for prev, cur in zip(ordered, ordered[1:]):
        secs = (cur.timestamp - prev.timestamp).total_seconds()
        if secs == 0:
            duplicates += 1
            continue
        sev = _classify(secs, interval_seconds, tolerance_seconds, dead_man_seconds)
        if sev:
            gaps.append(Gap(prev.timestamp, cur.timestamp, secs,
                            max(int(secs // interval_seconds) - 1, 0), sev))

    trailing = None
    if now is not None and ordered:
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        last = ordered[-1].timestamp
        secs = (now.astimezone(timezone.utc) - last).total_seconds()
        if secs >= dead_man_seconds:
            trailing = Gap(last, now.astimezone(timezone.utc), secs,
                           max(int(secs // interval_seconds) - 1, 0), "silent")

    cadence_ok = not gaps and trailing is None and not out_of_order and bool(ordered)
    return HeartbeatReport(tuple(ordered), tuple(malformed), tuple(gaps),
                           tuple(out_of_order), duplicates, cadence_ok, trailing)


def silent_gaps(report: HeartbeatReport) -> List[Gap]:
    found = [g for g in report.gaps if g.severity == "silent"]
    if report.trailing_silence is not None:
        found.append(report.trailing_silence)
    return found
