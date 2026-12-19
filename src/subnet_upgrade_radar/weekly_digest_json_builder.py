"""Deterministic weekly digest JSON for subnet upgrade events (stdlib only).

Each :class:`DigestEvent` records one observed subnet upgrade: the subnet
netuid, a category (e.g. ``hyperparameter``), a one-line description of the
change, the evidence backing it (block hash, extrinsic, URL, ...) and a
timezone-aware timestamp.

:func:`build_weekly_digest_json` keeps the events that fall inside the UTC week
``[week_start, week_start + 7 days)`` and returns a JSON-serializable dict.
The output depends only on the set of input events, never on their order:
exact duplicates are dropped, subnets are sorted by netuid, events by
timestamp then content, and every dict is built with a fixed key order so
``json.dumps`` produces identical text for identical input. This module never
performs I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable

SCHEMA_VERSION = "subnet_upgrade_radar.weekly_digest/v1"
MAX_SUBNET_ID = 65535  # netuids are u16 on-chain
WEEK = timedelta(days=7)

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class DigestError(ValueError):
    """Raised when a digest event or the week start is malformed."""


@dataclass(frozen=True)
class DigestEvent:
    """One subnet upgrade event to include in a weekly digest.

    Attributes:
        subnet_id: Netuid of the affected subnet (0-65535).
        category: Kind of upgrade; normalized to stripped lowercase.
        change: Non-empty description of what changed; stripped.
        evidence: Non-empty reference supporting the change; stripped.
        timestamp: Timezone-aware time the change was observed; stored in UTC.
    """

    subnet_id: int
    category: str
    change: str
    evidence: str
    timestamp: datetime

    def __post_init__(self) -> None:
        if (
            isinstance(self.subnet_id, bool)
            or not isinstance(self.subnet_id, int)
            or not 0 <= self.subnet_id <= MAX_SUBNET_ID
        ):
            raise DigestError(f"subnet_id must be an integer between 0 and {MAX_SUBNET_ID}")
        object.__setattr__(self, "category", _required_text(self.category, "category").lower())
        object.__setattr__(self, "change", _required_text(self.change, "change"))
        object.__setattr__(self, "evidence", _required_text(self.evidence, "evidence"))
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise DigestError("timestamp must be a timezone-aware datetime")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


def _required_text(value: Any, field: str) -> str:
    """Return ``value`` stripped, raising if it is not a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise DigestError(f"{field} must be a non-empty string")
    return value.strip()


def _sort_key(event: DigestEvent) -> tuple[datetime, str, str, str]:
    return (event.timestamp, event.category, event.change, event.evidence)


def _event_json(event: DigestEvent) -> dict[str, Any]:
    return {
        "timestamp": event.timestamp.strftime(_TIMESTAMP_FORMAT),
        "category": event.category,
        "change": event.change,
        "evidence": event.evidence,
    }


def build_weekly_digest_json(events: Iterable[DigestEvent], *, week_start: date) -> dict[str, Any]:
    """Build the weekly digest for the UTC week beginning at ``week_start``.

    Args:
        events: Upgrade events; those outside the week are ignored.
        week_start: First day of the week (a ``date``, not a ``datetime``).

    Returns:
        A dict with keys ``schema_version``, ``week_start``, ``week_end``
        (exclusive), ``event_count``, ``subnet_count``, ``categories``
        (category -> count, sorted by category) and ``subnets`` (sorted by
        ``subnet_id``, each with its ``event_count`` and ordered ``events``).

    Raises:
        DigestError: If ``week_start`` is not a date or an event is not a
            :class:`DigestEvent`.
    """
    if isinstance(week_start, datetime) or not isinstance(week_start, date):
        raise DigestError("week_start must be a date")
    window_start = datetime.combine(week_start, time.min, tzinfo=timezone.utc)
    window_end = window_start + WEEK

    by_subnet: dict[int, set[DigestEvent]] = {}
    for event in events:
        if not isinstance(event, DigestEvent):
            raise DigestError("each event must be a DigestEvent")
        if window_start <= event.timestamp < window_end:
            by_subnet.setdefault(event.subnet_id, set()).add(event)

    categories: dict[str, int] = {}
    subnets = []
    for subnet_id in sorted(by_subnet):
        subnet_events = sorted(by_subnet[subnet_id], key=_sort_key)
        for event in subnet_events:
            categories[event.category] = categories.get(event.category, 0) + 1
        subnets.append(
            {
                "subnet_id": subnet_id,
                "event_count": len(subnet_events),
                "events": [_event_json(event) for event in subnet_events],
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "week_start": window_start.date().isoformat(),
        "week_end": window_end.date().isoformat(),
        "event_count": sum(subnet["event_count"] for subnet in subnets),
        "subnet_count": len(subnets),
        "categories": {category: categories[category] for category in sorted(categories)},
        "subnets": subnets,
    }
