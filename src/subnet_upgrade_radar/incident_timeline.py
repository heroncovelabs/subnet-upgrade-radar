"""Post-incident timeline builder (pure stdlib).

Input events are mappings with:
  - ``timestamp``: ISO-8601 string or ``datetime``. Naive values are taken as UTC.
  - ``type``: one of the known kinds below (or any other label, kept verbatim).
  - ``description`` (optional): human readable text.

Recognised incident kinds:
  - ``outage_start``: the outage began.
  - ``detected``: the outage was first detected (time-to-detect is measured from
    ``outage_start`` to the first ``detected`` event after it).
  - ``recovered``: service recovered (time-to-recover is measured from
    ``outage_start`` to the first ``recovered`` event after it).

Other kinds (e.g. ``upgrade``) are placed on the timeline in chronological order.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

OUTAGE_START = "outage_start"
DETECTED = "detected"
RECOVERED = "recovered"


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid timestamp: {value!r}") from exc
    else:
        raise ValueError(f"invalid timestamp: {value!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_timestamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(delta_start: datetime, delta_end: datetime) -> float:
    total = (delta_end - delta_start).total_seconds()
    return int(total) if float(total).is_integer() else total


def build_incident_timeline(events: Iterable[Mapping[str, Any]]) -> dict:
    """Sort events chronologically and compute detect/recover durations.

    Returns a dict with keys ``events``, ``event_count``, ``outage_start``,
    ``detected_at``, ``recovered_at``, ``time_to_detect_seconds`` and
    ``time_to_recover_seconds``. Missing values are ``None``.
    """
    normalised = []
    for index, raw in enumerate(events):
        if "timestamp" not in raw:
            raise ValueError(f"event {index} is missing 'timestamp'")
        if "type" not in raw:
            raise ValueError(f"event {index} is missing 'type'")
        when = _parse_timestamp(raw["timestamp"])
        normalised.append(
            {
                "_when": when,
                "_index": index,
                "timestamp": _format_timestamp(when),
                "type": str(raw["type"]),
                "description": str(raw.get("description", "") or ""),
            }
        )

    normalised.sort(key=lambda e: (e["_when"], e["_index"]))

    outage = next((e for e in normalised if e["type"] == OUTAGE_START), None)
    detected = None
    recovered = None
    if outage is not None:
        detected = next(
            (e for e in normalised if e["type"] == DETECTED and e["_when"] >= outage["_when"]),
            None,
        )
        recovered = next(
            (e for e in normalised if e["type"] == RECOVERED and e["_when"] >= outage["_when"]),
            None,
        )

    out_events = []
    origin = normalised[0]["_when"] if normalised else None
    for e in normalised:
        out_events.append(
            {
                "timestamp": e["timestamp"],
                "type": e["type"],
                "description": e["description"],
                "offset_seconds": _seconds(origin, e["_when"]),
            }
        )

    return {
        "events": out_events,
        "event_count": len(out_events),
        "outage_start": outage["timestamp"] if outage else None,
        "detected_at": detected["timestamp"] if detected else None,
        "recovered_at": recovered["timestamp"] if recovered else None,
        "time_to_detect_seconds": (
            _seconds(outage["_when"], detected["_when"]) if outage and detected else None
        ),
        "time_to_recover_seconds": (
            _seconds(outage["_when"], recovered["_when"]) if outage and recovered else None
        ),
    }


def _fmt_duration(seconds: Any) -> str:
    if seconds is None:
        return "n/a"
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes or hours:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    text = " ".join(parts)
    if seconds != total:
        text += f" ({seconds}s)"
    return text


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_incident_markdown(timeline: Mapping[str, Any]) -> str:
    """Render a timeline dict (from ``build_incident_timeline``) as markdown."""
    lines = ["# Incident Timeline", "", "## Summary", ""]
    lines.append(f"- Events: {timeline.get('event_count', 0)}")
    lines.append(f"- Outage start: {timeline.get('outage_start') or 'n/a'}")
    lines.append(f"- Detected at: {timeline.get('detected_at') or 'n/a'}")
    lines.append(f"- Recovered at: {timeline.get('recovered_at') or 'n/a'}")
    lines.append(
        f"- Time to detect: {_fmt_duration(timeline.get('time_to_detect_seconds'))}"
    )
    lines.append(
        f"- Time to recover: {_fmt_duration(timeline.get('time_to_recover_seconds'))}"
    )
    lines.append("")
    lines.append("## Timeline")
    lines.append("")
    events = timeline.get("events") or []
    if not events:
        lines.append("_No events recorded._")
    else:
        lines.append("| Time (UTC) | Offset | Type | Description |")
        lines.append("| --- | --- | --- | --- |")
        for e in events:
            lines.append(
                "| {ts} | +{off} | {typ} | {desc} |".format(
                    ts=_escape_cell(str(e.get("timestamp", ""))),
                    off=_fmt_duration(e.get("offset_seconds", 0)),
                    typ=_escape_cell(str(e.get("type", ""))),
                    desc=_escape_cell(str(e.get("description", ""))),
                )
            )
    return "\n".join(lines) + "\n"
