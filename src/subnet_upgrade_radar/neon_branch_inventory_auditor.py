"""Audit a PostgreSQL staging/rehearsal branch inventory against retention windows.

A *branch* in this module means an ephemeral PostgreSQL branching database
(a staging or rehearsal database cloned from a parent) recorded in an
inventory export. The auditor flags branches that are past their retention
window so storage growth stays under control, and reports which branches are
eligible for cleanup.

The module is pure standard library and deterministic: it never reads the
clock, the environment or the network, and every output collection is sorted.

Each branch is a mapping with these keys:

* ``branch_id`` (str, required, unique, non-empty): stable identifier of the
  branch as reported by the inventory export.
* ``project_id`` (str, required, non-empty): owning project identifier.
* ``kind`` (str, optional, default ``DEFAULT_KIND``): one of
  :data:`BRANCH_KINDS`, case-insensitive (``"ephemeral"``, ``"staging"``,
  ``"rehearsal"``, ``"persistent"``).
* ``created_at`` (required): when the branch was created, as a timezone-aware
  ``datetime``, a ``datetime`` treated as UTC when naive, or an ISO-8601 string
  (a missing offset is treated as UTC).
* ``parent_branch_id`` (str, optional): branch this one was cloned from.
* ``last_activity_at`` (optional): most recent recorded activity; when present
  the retention clock is the later of this and ``created_at``. Must not be
  earlier than ``created_at`` and must not be in the future at the audit time.
* ``retention_days`` (int, optional, in ``1..MAX_RETENTION_DAYS``): overrides
  the policy window for this branch. Persistent branches stay exempt.
* ``tags`` (list of str, optional): free-form labels carried through to the
  report.
* ``protected`` (bool, optional, default ``False``): pins a branch so it is
  never flagged for cleanup.

Retention windows live in :class:`RetentionPolicy` and are expressed in whole
days. A branch is flagged ``stale`` once its age is strictly greater than its
retention window, so a branch that reaches exactly its window is still
``active``; boundaries are inclusive of the window day. Persistent branches
(``kind == "persistent"``) carry no retention window and are always ``active``.

:func:`audit_branch_inventory` performs the classification,
:func:`summarize_inventory` returns a JSON-serialisable report, and
:func:`render_audit_markdown` renders a Markdown report signed by
:data:`SIGNATURE` (**The Ormas team**). Invalid inputs raise
:class:`InventoryError` (a ``ValueError``) whose message names the offending
field. The same code serves the public repo and private repo exports alike,
and the Graded test suite pins its exact output text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "BRANCH_KINDS",
    "DEFAULT_KIND",
    "DEFAULT_RETENTION_DAYS",
    "FLAG_PROTECTED_STALE",
    "FLAG_STALE",
    "MAX_RETENTION_DAYS",
    "SIGNATURE",
    "STATUS_ACTIVE",
    "STATUS_STALE",
    "BranchAssessment",
    "InventoryError",
    "InventoryReport",
    "RetentionPolicy",
    "audit_branch_inventory",
    "render_audit_markdown",
    "summarize_inventory",
]

SIGNATURE = "The Ormas team"

#: Branch kinds understood by the auditor, in canonical order.
BRANCH_KINDS: tuple[str, ...] = ("ephemeral", "staging", "rehearsal", "persistent")
DEFAULT_KIND = "ephemeral"

STATUS_ACTIVE = "active"
STATUS_STALE = "stale"
STATUSES: tuple[str, ...] = (STATUS_ACTIVE, STATUS_STALE)

FLAG_STALE = "past_retention"
FLAG_PROTECTED_STALE = "protected_past_retention"

DEFAULT_RETENTION_DAYS = 14
MAX_RETENTION_DAYS = 3650

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_KIND_MAX_LENGTH = 32
_TAG_MAX_LENGTH = 64

# ISO-8601 date plus a time part ("T" or " " separator); date-only or week
# forms are rejected so a truncated value cannot silently become midnight.
_ISO_TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?"
    r"(?:Z|z|[+-]\d{2}:?\d{2})?"
)

_MS_PER_DAY = 24 * 60 * 60 * 1000


class InventoryError(ValueError):
    """Raised when the inventory, a branch record or the policy is malformed."""


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _parse_timestamp(value: Any, field: str) -> datetime:
    """Parse a ``datetime`` or ISO-8601 timestamp string into a UTC ``datetime``.

    Naive datetimes and strings without an offset are treated as UTC. Strings
    must carry a date and a time (``YYYY-MM-DDTHH:MM[:SS[.ffffff]][Z|+HH:MM]``).
    """
    if isinstance(value, datetime):
        return _as_utc(value)
    if isinstance(value, str):
        text = value.strip()
        if _ISO_TIMESTAMP_RE.fullmatch(text):
            if text[-1] in "zZ":
                text = text[:-1] + "+00:00"
            try:
                return _as_utc(datetime.fromisoformat(text))
            except ValueError:
                pass
    raise InventoryError(f"{field} must be an ISO-8601 timestamp")


def _format_timestamp(value: datetime) -> str:
    return _as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch_ms(value: datetime) -> int:
    """Whole milliseconds since the Unix epoch, computed in exact integer arithmetic.

    Going through ``(days, seconds, microseconds)`` avoids ``timedelta``
    float rounding for dates far from the epoch.
    """
    utc = _as_utc(value)
    delta = utc - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * 1000 + delta.microseconds // 1000


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InventoryError(f"{field} must be a non-empty string")
    text = value.strip()
    if not _IDENTIFIER_RE.fullmatch(text) or len(text) > 128:
        raise InventoryError(f"{field} is malformed")
    return text


def _optional_identifier(value: Any, field: str) -> str | None:
    return None if value is None else _identifier(value, field)


def _bounded_int(value: Any, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InventoryError(f"{field} must be an integer >= {minimum}")
    if value > maximum:
        raise InventoryError(f"{field} must be <= {maximum}")
    return value


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-kind retention windows, in whole days.

    ``ephemeral_retention_days`` / ``staging_retention_days`` /
    ``rehearsal_retention_days`` are the windows for each branch kind;
    ``default_retention_days`` applies to any other non-persistent kind.
    Every window must be a positive integer no larger than
    :data:`MAX_RETENTION_DAYS`.
    """

    ephemeral_retention_days: int = DEFAULT_RETENTION_DAYS
    staging_retention_days: int = 30
    rehearsal_retention_days: int = 30
    default_retention_days: int = DEFAULT_RETENTION_DAYS

    def __post_init__(self) -> None:
        for field in (
            "ephemeral_retention_days",
            "staging_retention_days",
            "rehearsal_retention_days",
            "default_retention_days",
        ):
            _bounded_int(getattr(self, field), field, 1, MAX_RETENTION_DAYS)

    def window_for(self, kind: str, retention_days: int | None = None) -> int | None:
        """Return the retention window in days for ``kind``, or ``None`` for persistent."""
        if kind == "persistent":
            return None
        if retention_days is not None:
            return retention_days
        if kind == "ephemeral":
            return self.ephemeral_retention_days
        if kind == "staging":
            return self.staging_retention_days
        if kind == "rehearsal":
            return self.rehearsal_retention_days
        return self.default_retention_days

    def to_dict(self) -> dict[str, int]:
        """Return a JSON-serialisable view of the windows."""
        return asdict(self)


@dataclass(frozen=True)
class BranchAssessment:
    """Audit outcome for a single branch."""

    branch_id: str
    project_id: str
    kind: str
    status: str
    created_at: datetime
    age_days: int
    retention_days: int | None
    days_overdue: int
    parent_branch_id: str | None = None
    last_activity_at: datetime | None = None
    protected: bool = False
    flags: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of the assessment."""
        return {
            "branch_id": self.branch_id,
            "project_id": self.project_id,
            "kind": self.kind,
            "status": self.status,
            "created_at": _format_timestamp(self.created_at),
            "last_activity_at": (
                _format_timestamp(self.last_activity_at) if self.last_activity_at is not None else None
            ),
            "age_days": self.age_days,
            "retention_days": self.retention_days,
            "days_overdue": self.days_overdue,
            "parent_branch_id": self.parent_branch_id,
            "protected": self.protected,
            "flags": list(self.flags),
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class InventoryReport:
    """All assessed branches, sorted by ``(project_id, branch_id)``."""

    audited_at: datetime
    policy: RetentionPolicy
    branches: tuple[BranchAssessment, ...] = ()

    @property
    def stale_branches(self) -> tuple[BranchAssessment, ...]:
        """Branches flagged ``stale``, in report order."""
        return tuple(b for b in self.branches if b.status == STATUS_STALE)

    @property
    def cleanup_candidates(self) -> tuple[BranchAssessment, ...]:
        """Stale branches that are not protected and can be deleted now."""
        return tuple(
            b for b in self.stale_branches if not b.protected and FLAG_STALE in b.flags
        )

    @property
    def has_stale(self) -> bool:
        """Whether any branch is flagged ``stale``."""
        return any(b.status == STATUS_STALE for b in self.branches)

    def counts(self) -> dict[str, int]:
        """Number of branches per status, with every status present."""
        result = dict.fromkeys(STATUSES, 0)
        for branch in self.branches:
            result[branch.status] += 1
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of the report."""
        counts = self.counts()
        return {
            "audited_at": _format_timestamp(self.audited_at),
            "policy": self.policy.to_dict(),
            "total": len(self.branches),
            "counts": counts,
            "stale_count": counts[STATUS_STALE],
            "cleanup_candidate_count": len(self.cleanup_candidates),
            "branches": [b.to_dict() for b in self.branches],
        }


def _parse_tags(value: Any, branch_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise InventoryError(f"branch {branch_id!r}: tags must be a list of strings")
    tags: set[str] = set()
    for tag in value:
        if not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > _TAG_MAX_LENGTH:
            raise InventoryError(f"branch {branch_id!r}: tags must be non-empty strings")
        if not tag.strip().isprintable():
            raise InventoryError(f"branch {branch_id!r}: tags must be printable strings")
        tags.add(tag.strip())
    return tuple(sorted(tags))


def _parse_kind(value: Any, branch_id: str) -> str:
    if value is None:
        return DEFAULT_KIND
    if not isinstance(value, str):
        raise InventoryError(f"branch {branch_id!r}: kind must be a string")
    kind = value.strip().lower()
    if not kind or len(kind) > _KIND_MAX_LENGTH or not kind.isprintable():
        raise InventoryError(f"branch {branch_id!r}: kind is malformed")
    return kind


def _assess_branch(
    raw: Mapping[str, Any],
    *,
    audited_at: datetime,
    policy: RetentionPolicy,
) -> BranchAssessment:
    branch_id = _identifier(raw.get("branch_id"), "branch_id")
    project_id = _identifier(raw.get("project_id"), "project_id")
    kind = _parse_kind(raw.get("kind"), branch_id)

    created_at = _parse_timestamp(raw.get("created_at"), f"branch {branch_id!r}: created_at")
    if created_at > audited_at:
        raise InventoryError(f"branch {branch_id!r}: created_at is in the future")

    last_activity_raw = raw.get("last_activity_at")
    last_activity_at = (
        None
        if last_activity_raw is None
        else _parse_timestamp(last_activity_raw, f"branch {branch_id!r}: last_activity_at")
    )
    if last_activity_at is not None:
        if last_activity_at > audited_at:
            raise InventoryError(f"branch {branch_id!r}: last_activity_at is in the future")
        if last_activity_at < created_at:
            raise InventoryError(
                f"branch {branch_id!r}: last_activity_at is earlier than created_at"
            )

    parent_branch_id = _optional_identifier(
        raw.get("parent_branch_id"), f"branch {branch_id!r}: parent_branch_id"
    )
    if parent_branch_id == branch_id:
        raise InventoryError(f"branch {branch_id!r}: parent_branch_id must differ from branch_id")

    protected = raw.get("protected", False)
    if not isinstance(protected, bool):
        raise InventoryError(f"branch {branch_id!r}: protected must be a bool")

    retention_days_raw = raw.get("retention_days")
    retention_days_override = (
        None
        if retention_days_raw is None
        else _bounded_int(
            retention_days_raw, f"branch {branch_id!r}: retention_days", 1, MAX_RETENTION_DAYS
        )
    )

    tags = _parse_tags(raw.get("tags"), branch_id)

    reference = last_activity_at if last_activity_at is not None else created_at
    age_ms = _epoch_ms(audited_at) - _epoch_ms(reference)
    age_days = age_ms // _MS_PER_DAY

    retention_days = policy.window_for(kind, retention_days_override)
    days_overdue = 0
    flags: list[str] = []
    if retention_days is not None:
        overdue_ms = age_ms - retention_days * _MS_PER_DAY
        if overdue_ms > 0:
            status = STATUS_STALE
            days_overdue = -(-overdue_ms // _MS_PER_DAY)  # ceil(overdue_ms / day)
            flags.append(FLAG_PROTECTED_STALE if protected else FLAG_STALE)
        else:
            status = STATUS_ACTIVE
    else:
        status = STATUS_ACTIVE

    return BranchAssessment(
        branch_id=branch_id,
        project_id=project_id,
        kind=kind,
        status=status,
        created_at=created_at,
        age_days=age_days,
        retention_days=retention_days,
        days_overdue=days_overdue,
        parent_branch_id=parent_branch_id,
        last_activity_at=last_activity_at,
        protected=protected,
        flags=tuple(flags),
        tags=tags,
    )


def audit_branch_inventory(
    branches: Iterable[Mapping[str, Any]],
    *,
    now: datetime | str,
    policy: RetentionPolicy | None = None,
) -> InventoryReport:
    """Classify every branch in ``branches`` as of ``now``.

    ``now`` is the reference time for every age computation; pass it in
    explicitly so results never depend on the clock. It accepts a
    timezone-aware ``datetime`` (naive datetimes are treated as UTC) or an
    ISO-8601 string.

    Raises :class:`InventoryError` for malformed records, duplicate branch
    ids, an invalid policy or a bad ``now``. Input order never changes the
    report: branches are sorted by ``(project_id, branch_id)``.
    """
    if policy is None:
        policy = RetentionPolicy()
    elif not isinstance(policy, RetentionPolicy):
        raise InventoryError("policy must be a RetentionPolicy")
    audited_at = _parse_timestamp(now, "now")

    if isinstance(branches, (str, bytes, Mapping)) or not isinstance(branches, Iterable):
        raise InventoryError("branches must be an iterable of mappings")

    seen: set[str] = set()
    assessments: list[BranchAssessment] = []
    for index, raw in enumerate(branches):
        if not isinstance(raw, Mapping):
            raise InventoryError(f"branch {index} must be a mapping")
        assessment = _assess_branch(raw, audited_at=audited_at, policy=policy)
        if assessment.branch_id in seen:
            raise InventoryError(f"duplicate branch_id: {assessment.branch_id}")
        seen.add(assessment.branch_id)
        assessments.append(assessment)

    assessments.sort(key=lambda b: (b.project_id, b.branch_id))
    return InventoryReport(audited_at=audited_at, policy=policy, branches=tuple(assessments))


def summarize_inventory(report: InventoryReport) -> dict[str, Any]:
    """Return a JSON-serialisable summary of an :class:`InventoryReport`.

    The summary carries the audit time, the policy windows, per-status counts,
    the stale and cleanup-candidate branch ids (sorted) and the storage-impact
    totals: ``overdue_branch_days`` sums ``days_overdue`` over stale branches
    and ``avg_stale_age_days`` is rounded to two decimals (``0.0`` when no
    branch is stale).
    """
    if not isinstance(report, InventoryReport):
        raise InventoryError("report must be an InventoryReport")
    counts = report.counts()
    stale = report.stale_branches
    total_overdue = sum(b.days_overdue for b in stale)
    avg_age = round(sum(b.age_days for b in stale) / len(stale), 2) if stale else 0.0
    return {
        "audited_at": _format_timestamp(report.audited_at),
        "policy": report.policy.to_dict(),
        "total": len(report.branches),
        "counts": counts,
        "stale_branch_ids": [b.branch_id for b in stale],
        "cleanup_candidate_ids": [b.branch_id for b in report.cleanup_candidates],
        "overdue_branch_days": total_overdue,
        "avg_stale_age_days": avg_age,
    }


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")


def render_audit_markdown(report: InventoryReport, *, limit: int = 20) -> str:
    """Render ``report`` as a deterministic Markdown summary signed by :data:`SIGNATURE`.

    The document lists the stale branches first (at most ``limit`` rows,
    ordered by ``(project_id, branch_id)``) and states when more are hidden,
    followed by a one-line summary and the signature. ``limit`` must be a
    positive integer or ``0`` to hide the table entirely.
    """
    if not isinstance(report, InventoryReport):
        raise InventoryError("report must be an InventoryReport")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise InventoryError("limit must be a non-negative integer")

    stale = report.stale_branches
    lines = [
        "# Branch inventory audit",
        "",
        f"Audited at {_format_timestamp(report.audited_at)} against retention policy.",
        "",
        "## Stale branches",
        "",
    ]
    if not stale:
        lines.append("None: every branch is within its retention window.")
    elif limit == 0:
        lines.append(f"{len(stale)} stale branch(es) hidden (limit is 0).")
    else:
        shown = stale[:limit]
        lines.extend(
            [
                "| Branch | Project | Kind | Age (days) | Retention (days) | Days overdue | Protected |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for b in shown:
            retention = "-" if b.retention_days is None else str(b.retention_days)
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{_markdown_cell(b.branch_id)}`",
                        f"`{_markdown_cell(b.project_id)}`",
                        f"`{_markdown_cell(b.kind)}`",
                        str(b.age_days),
                        retention,
                        str(b.days_overdue),
                        "yes" if b.protected else "no",
                    ]
                )
                + " |"
            )
        remaining = len(stale) - len(shown)
        if remaining > 0:
            lines.extend(["", f"... and {remaining} more stale branch(es)."])
    counts = report.counts()
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Total branches: {len(report.branches)}",
            f"- Active: {counts[STATUS_ACTIVE]}",
            f"- Stale: {counts[STATUS_STALE]}",
            f"- Cleanup candidates: {len(report.cleanup_candidates)}",
            "",
            f"-- {SIGNATURE}",
            "",
        ]
    )
    return "\n".join(lines)
