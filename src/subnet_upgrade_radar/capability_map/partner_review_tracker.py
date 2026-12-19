"""Track subnet-team review sign-offs for Capability Map listings (stdlib only).

Each Capability Map listing moves through a partner review lifecycle::

    draft -> invited -> reviewed -> disputed -> verified

A :class:`PartnerReviewRecord` captures where a listing currently is, when the
subnet team last signed it off, and any "what did we get wrong?" correction
tickets raised against it. :func:`compute_review_status` derives an effective
status for every listing as of an explicit ``now_iso`` reference time:

* any open correction ticket on a ``reviewed`` or ``verified`` listing makes it
  ``disputed`` - the listing needs fixing before it can be trusted again;
* a ``reviewed`` or ``verified`` sign-off older than ``stale_after_days`` is
  ``expired`` and has to be re-confirmed by the subnet team;
* otherwise the effective status is the recorded stage.

:func:`render_review_board_md` renders the result as a deterministic Markdown
status matrix. Records identify organizations and subnets only; there are no
fields for personal names, so none can leak into the board.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

from subnet_upgrade_radar.capability_map.evidence_freshness import parse_timestamp

STAGE_DRAFT = "draft"
STAGE_INVITED = "invited"
STAGE_REVIEWED = "reviewed"
STAGE_DISPUTED = "disputed"
STAGE_VERIFIED = "verified"
STAGES = (STAGE_DRAFT, STAGE_INVITED, STAGE_REVIEWED, STAGE_DISPUTED, STAGE_VERIFIED)

STATUS_EXPIRED = "expired"
# Every effective status, in the order used for counts and the board summary.
STATUSES = STAGES + (STATUS_EXPIRED,)

# Stages that represent a sign-off by the subnet team and therefore need a date.
_SIGNED_OFF_STAGES = (STAGE_REVIEWED, STAGE_VERIFIED)

DEFAULT_STALE_AFTER_DAYS = 90


def _format_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class CorrectionTicket:
    """A "what did we get wrong?" ticket against one field of a listing."""

    ticket_id: str
    field: str
    opened_at: str
    resolved_at: str | None = None

    def __post_init__(self) -> None:
        _require_text("ticket_id", self.ticket_id)
        _require_text("field", self.field)
        opened = parse_timestamp(self.opened_at)
        if self.resolved_at is not None and parse_timestamp(self.resolved_at) < opened:
            raise ValueError(f"ticket {self.ticket_id!r} resolved before it was opened")

    @property
    def is_open(self) -> bool:
        return self.resolved_at is None


@dataclass(frozen=True)
class PartnerReviewRecord:
    """The partner review state of one Capability Map listing."""

    listing_id: str
    organization: str
    subnet_uid: int
    stage: str = STAGE_DRAFT
    signed_off_at: str | None = None
    corrections: tuple[CorrectionTicket, ...] = ()

    def __post_init__(self) -> None:
        _require_text("listing_id", self.listing_id)
        _require_text("organization", self.organization)
        if isinstance(self.subnet_uid, bool) or not isinstance(self.subnet_uid, int):
            raise ValueError("subnet_uid must be an integer")
        if self.subnet_uid < 0:
            raise ValueError("subnet_uid must not be negative")
        if self.stage not in STAGES:
            raise ValueError(f"unknown review stage: {self.stage!r}")
        if self.stage in _SIGNED_OFF_STAGES and self.signed_off_at is None:
            raise ValueError(f"listing {self.listing_id!r} is {self.stage} but has no signed_off_at")
        if self.signed_off_at is not None:
            parse_timestamp(self.signed_off_at)
        object.__setattr__(self, "corrections", tuple(self.corrections))
        ticket_ids = [ticket.ticket_id for ticket in self.corrections]
        if len(set(ticket_ids)) != len(ticket_ids):
            raise ValueError(f"listing {self.listing_id!r} has duplicate correction ticket ids")

    @property
    def open_corrections(self) -> tuple[CorrectionTicket, ...]:
        return tuple(ticket for ticket in self.corrections if ticket.is_open)


@dataclass(frozen=True)
class ReviewStatusRow:
    """The effective review status of one listing as of the summary time."""

    listing_id: str
    organization: str
    subnet_uid: int
    stage: str
    status: str
    open_ticket_ids: tuple[str, ...]
    signed_off_at: str | None
    age_days: int | None


@dataclass(frozen=True)
class ReviewSummary:
    """All listing rows, sorted by subnet, organization and listing id."""

    generated_at: str
    stale_after_days: int
    rows: tuple[ReviewStatusRow, ...]

    def counts(self) -> dict[str, int]:
        """Number of listings per effective status, with every status present."""
        result = dict.fromkeys(STATUSES, 0)
        for row in self.rows:
            result[row.status] += 1
        return result

    def with_status(self, *statuses: str) -> tuple[ReviewStatusRow, ...]:
        return tuple(row for row in self.rows if row.status in statuses)


def _effective_status(record: PartnerReviewRecord, age: timedelta | None, stale_after: timedelta) -> str:
    if record.stage in _SIGNED_OFF_STAGES:
        if record.open_corrections:
            return STAGE_DISPUTED
        if age is not None and age > stale_after:
            return STATUS_EXPIRED
    return record.stage


def compute_review_status(
    records: Iterable[PartnerReviewRecord],
    *,
    now_iso: str,
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
) -> ReviewSummary:
    """Derive the effective review status of every listing as of ``now_iso``.

    Raises ``ValueError`` for duplicate listing ids, a negative or non-integer
    ``stale_after_days``, or any timestamp later than ``now_iso``.
    """
    if isinstance(stale_after_days, bool) or not isinstance(stale_after_days, int) or stale_after_days < 0:
        raise ValueError("stale_after_days must be a non-negative integer")
    now = parse_timestamp(now_iso)
    stale_after = timedelta(days=stale_after_days)
    seen: set[str] = set()
    rows = []
    for record in records:
        if not isinstance(record, PartnerReviewRecord):
            raise TypeError("records must be PartnerReviewRecord instances")
        if record.listing_id in seen:
            raise ValueError(f"duplicate listing id {record.listing_id!r}")
        seen.add(record.listing_id)
        for ticket in record.corrections:
            if parse_timestamp(ticket.opened_at) > now:
                raise ValueError(f"ticket {ticket.ticket_id!r} was opened after {now_iso}")
        signed_off_at = None
        age = None
        if record.signed_off_at is not None:
            signed_off = parse_timestamp(record.signed_off_at)
            age = now - signed_off
            if age < timedelta(0):
                raise ValueError(f"listing {record.listing_id!r} was signed off after {now_iso}")
            signed_off_at = _format_timestamp(signed_off)
        rows.append(
            ReviewStatusRow(
                listing_id=record.listing_id,
                organization=record.organization,
                subnet_uid=record.subnet_uid,
                stage=record.stage,
                status=_effective_status(record, age, stale_after),
                open_ticket_ids=tuple(sorted(t.ticket_id for t in record.open_corrections)),
                signed_off_at=signed_off_at,
                age_days=None if age is None else age.days,
            )
        )
    rows.sort(key=lambda row: (row.subnet_uid, row.organization, row.listing_id))
    return ReviewSummary(_format_timestamp(now), stale_after_days, tuple(rows))


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_review_board_md(summary: ReviewSummary) -> str:
    """Render ``summary`` as a Markdown status board (ends with a newline)."""
    lines = [
        "# Capability Map partner review board",
        "",
        f"Generated: {summary.generated_at} · sign-offs expire after {summary.stale_after_days} day(s)",
        "",
        "| Status | Listings |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {status} | {count} |" for status, count in summary.counts().items())
    lines.append("")
    if not summary.rows:
        lines.append("_No listings tracked._")
        return "\n".join(lines) + "\n"
    lines.append("| Subnet | Organization | Listing | Stage | Status | Open corrections | Signed off | Age (days) |")
    lines.append("| ---: | --- | --- | --- | --- | --- | --- | ---: |")
    for row in summary.rows:
        cells = (
            f"SN{row.subnet_uid}",
            row.organization,
            row.listing_id,
            row.stage,
            row.status,
            ", ".join(row.open_ticket_ids) or "-",
            row.signed_off_at or "-",
            "-" if row.age_days is None else row.age_days,
        )
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"
