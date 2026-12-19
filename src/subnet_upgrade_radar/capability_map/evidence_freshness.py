"""Audit the freshness of Capability Map verification evidence (stdlib only).

Every Capability Map record carries a ``verified_at`` timestamp saying when its
evidence was last checked. :func:`audit_freshness` classifies each record
against configurable day thresholds:

* ``fresh`` - verified no more than ``aging_after_days`` ago;
* ``aging`` - older than ``aging_after_days`` but not past ``stale_after_days``;
* ``stale`` - verified more than ``stale_after_days`` ago;
* ``unverified`` - no timestamp at all;
* ``invalid`` - an unparseable timestamp or one later than the audit time.

:func:`render_badge` turns a status (or a whole report via
:func:`report_badge`) into a shields.io badge. The reference time is always
passed in explicitly, so results are deterministic. Naive datetimes and ISO
strings without an offset are interpreted as UTC.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping
from urllib.parse import quote

STATUS_FRESH = "fresh"
STATUS_AGING = "aging"
STATUS_STALE = "stale"
STATUS_UNVERIFIED = "unverified"
STATUS_INVALID = "invalid"

# Ordered from best to worst; a report's overall status is its worst record.
STATUSES = (STATUS_FRESH, STATUS_AGING, STATUS_STALE, STATUS_UNVERIFIED, STATUS_INVALID)
_SEVERITY = {status: rank for rank, status in enumerate(STATUSES)}

# status -> (badge message, shields.io named colour)
_BADGE_STYLES: dict[str, tuple[str, str]] = {
    STATUS_FRESH: ("fresh", "brightgreen"),
    STATUS_AGING: ("aging", "yellow"),
    STATUS_STALE: ("stale", "red"),
    STATUS_UNVERIFIED: ("unverified", "lightgrey"),
    STATUS_INVALID: ("invalid", "critical"),
}

DEFAULT_BADGE_LABEL = "evidence"
DEFAULT_AGING_AFTER_DAYS = 30
DEFAULT_STALE_AFTER_DAYS = 90


@dataclass(frozen=True)
class FreshnessThresholds:
    """Day limits after which evidence counts as aging and then stale."""

    aging_after_days: int = DEFAULT_AGING_AFTER_DAYS
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS

    def __post_init__(self) -> None:
        for name in ("aging_after_days", "stale_after_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.aging_after_days > self.stale_after_days:
            raise ValueError("aging_after_days must not exceed stale_after_days")

    def classify(self, age: timedelta) -> str:
        """Return the status for evidence that is ``age`` old (``age`` >= 0)."""
        if age > timedelta(days=self.stale_after_days):
            return STATUS_STALE
        if age > timedelta(days=self.aging_after_days):
            return STATUS_AGING
        return STATUS_FRESH


@dataclass(frozen=True)
class FreshnessRecord:
    """The audit outcome for one Capability Map record."""

    record_id: str
    status: str
    verified_at: datetime | None = None
    age_days: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class FreshnessReport:
    """All audited records, in input order, plus the audit reference time."""

    audited_at: datetime
    thresholds: FreshnessThresholds
    records: tuple[FreshnessRecord, ...]

    def counts(self) -> dict[str, int]:
        """Number of records per status, with every status present."""
        result = dict.fromkeys(STATUSES, 0)
        for record in self.records:
            result[record.status] += 1
        return result

    def with_status(self, *statuses: str) -> tuple[FreshnessRecord, ...]:
        """Records whose status is one of ``statuses``."""
        return tuple(record for record in self.records if record.status in statuses)

    @property
    def stale_records(self) -> tuple[FreshnessRecord, ...]:
        return self.with_status(STATUS_STALE)

    @property
    def overall_status(self) -> str:
        """The worst record status; ``unverified`` when there are no records."""
        if not self.records:
            return STATUS_UNVERIFIED
        return max((record.status for record in self.records), key=_SEVERITY.__getitem__)


@dataclass(frozen=True)
class Badge:
    """A shields.io badge: left ``label``, right ``message`` and its ``color``."""

    label: str
    message: str
    color: str

    def url(self) -> str:
        """A shields.io static badge URL for this badge."""
        parts = (_shields_escape(part) for part in (self.label, self.message, self.color))
        return "https://img.shields.io/badge/" + "-".join(parts)

    def markdown(self) -> str:
        return f"![{self.label}: {self.message}]({self.url()})"


def _shields_escape(text: str) -> str:
    # shields.io static badges use "-" as separator, so literal "-" and "_" are doubled.
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def parse_timestamp(value: Any) -> datetime:
    """Parse a ``datetime`` or ISO 8601 string (``Z`` suffix allowed) into UTC.

    Raises ``ValueError`` for anything else.
    """
    if isinstance(value, datetime):
        return _as_utc(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"unsupported timestamp: {value!r}")
    text = value.strip()
    if text[-1] in "zZ":
        text = text[:-1] + "+00:00"
    try:
        return _as_utc(datetime.fromisoformat(text))
    except ValueError:
        raise ValueError(f"unparseable timestamp: {value!r}") from None


def assess_record(
    record_id: str,
    verified_at: Any,
    now: datetime,
    thresholds: FreshnessThresholds = FreshnessThresholds(),
) -> FreshnessRecord:
    """Classify one record verified at ``verified_at`` as of ``now``."""
    if verified_at is None:
        return FreshnessRecord(record_id, STATUS_UNVERIFIED, detail="no verification timestamp")
    try:
        verified = parse_timestamp(verified_at)
    except ValueError as exc:
        return FreshnessRecord(record_id, STATUS_INVALID, detail=str(exc))
    age = _as_utc(now) - verified
    if age < timedelta(0):
        return FreshnessRecord(
            record_id, STATUS_INVALID, verified, detail="verification timestamp is in the future"
        )
    status = thresholds.classify(age)
    return FreshnessRecord(
        record_id, status, verified, age.days, detail=f"verified {age.days} day(s) ago"
    )


def audit_freshness(
    records: Iterable[Mapping[str, Any]],
    now: datetime,
    thresholds: FreshnessThresholds = FreshnessThresholds(),
    *,
    id_key: str = "id",
    timestamp_key: str = "verified_at",
) -> FreshnessReport:
    """Audit Capability Map ``records`` as of ``now``.

    Each record must have a unique, non-empty string under ``id_key``; its
    timestamp is read from ``timestamp_key`` (missing means unverified).
    """
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime")
    seen: set[str] = set()
    audited = []
    for index, record in enumerate(records):
        record_id = record.get(id_key)
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"record {index} has no non-empty string {id_key!r}")
        if record_id in seen:
            raise ValueError(f"duplicate record id {record_id!r}")
        seen.add(record_id)
        audited.append(assess_record(record_id, record.get(timestamp_key), now, thresholds))
    return FreshnessReport(_as_utc(now), thresholds, tuple(audited))


def render_badge(status: str, label: str = DEFAULT_BADGE_LABEL) -> Badge:
    """The badge for a single freshness ``status``."""
    if status not in _BADGE_STYLES:
        raise ValueError(f"unknown freshness status: {status!r}")
    message, color = _BADGE_STYLES[status]
    return Badge(label, message, color)


def report_badge(report: FreshnessReport, label: str = DEFAULT_BADGE_LABEL) -> Badge:
    """A summary badge coloured by the report's overall status.

    The message names how many records share that worst status, e.g.
    ``2/5 stale``, or ``5/5 fresh`` when everything is current.
    """
    if not report.records:
        return Badge(label, "no records", _BADGE_STYLES[STATUS_UNVERIFIED][1])
    status = report.overall_status
    message, color = _BADGE_STYLES[status]
    count = report.counts()[status]
    return Badge(label, f"{count}/{len(report.records)} {message}", color)
