"""Deterministic weekly digest of subnet upgrade events (stdlib only).

Each event is a mapping with:

* ``timestamp_utc`` (required): ISO 8601 string (a trailing ``Z`` is accepted)
  or :class:`~datetime.datetime`. Naive values are interpreted as UTC.
* ``severity`` (required): one of ``critical``, ``high``, ``medium`` or
  ``low`` (case-insensitive, surrounding whitespace ignored).
* ``netuid`` (optional): integer in ``0..65535``; events without one count
  towards the totals but not towards any subnet.

:func:`build_weekly_digest` keeps the events whose timestamp lies in the
inclusive window ``[window_start, window_end]`` and aggregates them into a
JSON-serializable dict. :func:`render_digest_markdown` renders that dict as a
stable Markdown report. No wall clock, randomness or I/O is involved.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

SEVERITIES = ("critical", "high", "medium", "low")
MAX_NETUID = 65535

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _parse_timestamp(value: Any, context: str) -> datetime:
    """Return ``value`` as an aware UTC datetime or raise ``ValueError``."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"{context} is not a valid ISO 8601 timestamp") from None
    else:
        raise ValueError(f"{context} must be an ISO 8601 string or datetime")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_severity(value: Any, context: str) -> str:
    severity = value.strip().lower() if isinstance(value, str) else None
    if severity not in SEVERITIES:
        raise ValueError(f"{context} must be one of {', '.join(SEVERITIES)}")
    return severity


def _parse_netuid(value: Any, context: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_NETUID:
        raise ValueError(f"{context} must be an integer between 0 and {MAX_NETUID}")
    return value


def _empty_counts() -> dict[str, int]:
    return {severity: 0 for severity in SEVERITIES}


def build_weekly_digest(
    events: Iterable[Mapping[str, Any]],
    *,
    window_start: datetime | str,
    window_end: datetime | str,
) -> dict[str, Any]:
    """Aggregate the events inside ``[window_start, window_end]`` into a digest.

    Every event is validated, including those outside the window. The result
    has the keys ``window_start``/``window_end`` (``YYYY-MM-DDTHH:MM:SSZ``),
    ``total_events``, ``severity_counts`` (always all four severities, in
    ``SEVERITIES`` order), ``affected_netuids`` (ascending) and ``netuids``:
    one ``{"netuid", "total_events", "severity_counts"}`` entry per affected
    subnet, sorted by netuid.

    Raises:
        ValueError: if the window is inverted or any event is malformed.
    """
    start = _parse_timestamp(window_start, "window_start")
    end = _parse_timestamp(window_end, "window_end")
    if start > end:
        raise ValueError("window_start must not be after window_end")

    severity_counts = _empty_counts()
    by_netuid: dict[int, dict[str, int]] = {}
    total = 0
    for index, event in enumerate(events):
        context = f"event #{index}"
        if not isinstance(event, Mapping):
            raise ValueError(f"{context} must be a mapping")
        timestamp = _parse_timestamp(event.get("timestamp_utc"), f"{context} timestamp_utc")
        severity = _parse_severity(event.get("severity"), f"{context} severity")
        netuid = _parse_netuid(event.get("netuid"), f"{context} netuid")
        if not start <= timestamp <= end:
            continue
        total += 1
        severity_counts[severity] += 1
        if netuid is not None:
            by_netuid.setdefault(netuid, _empty_counts())[severity] += 1

    affected = sorted(by_netuid)
    return {
        "window_start": start.strftime(_TIMESTAMP_FORMAT),
        "window_end": end.strftime(_TIMESTAMP_FORMAT),
        "total_events": total,
        "severity_counts": severity_counts,
        "affected_netuids": affected,
        "netuids": [
            {
                "netuid": netuid,
                "total_events": sum(by_netuid[netuid].values()),
                "severity_counts": by_netuid[netuid],
            }
            for netuid in affected
        ],
    }


def render_digest_markdown(digest: Mapping[str, Any]) -> str:
    """Render a digest produced by :func:`build_weekly_digest` as Markdown."""
    counts = digest["severity_counts"]
    lines = [
        "# Weekly Subnet Upgrade Digest",
        "",
        f"Window: {digest['window_start']} to {digest['window_end']}",
        "",
        "## Severity summary",
        "",
        "| Severity | Count |",
        "| --- | ---: |",
    ]
    lines += [f"| {severity} | {counts.get(severity, 0)} |" for severity in SEVERITIES]
    lines += [f"| **total** | {digest['total_events']} |", "", "## Affected subnets", ""]

    if digest["netuids"]:
        lines += [
            "| Netuid | Total | " + " | ".join(s.capitalize() for s in SEVERITIES) + " |",
            "| ---: | ---: |" + " ---: |" * len(SEVERITIES),
        ]
        for entry in digest["netuids"]:
            cells = [entry["netuid"], entry["total_events"]]
            cells += [entry["severity_counts"].get(severity, 0) for severity in SEVERITIES]
            lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    else:
        lines.append("_No subnets affected in this window._")
    return "\n".join(lines) + "\n"
