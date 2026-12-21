"""Per-bid award_version monotonicity and gap auditor for outcomes_award_events.

Graded awards for a bid move through consecutive transition versions
``1..N``. This module checks, per bid and in event arrival order, that the
versions start at 1 and each next event is exactly previous + 1. Stdlib only,
deterministic and side-effect free.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

BID_KEY = "bid_id"
VERSION_KEY = "award_version"

GAP = "gap"
DUPLICATE = "duplicate"
REGRESSION = "regression"
BAD_START = "bad_start"


@dataclass(frozen=True)
class SequenceIssue:
    """One violation of the consecutive 1..N rule for a bid."""

    bid_id: str
    kind: str
    index: int  # position of the offending event within the bid's events
    version: int
    expected: int
    detail: str


@dataclass(frozen=True)
class BidSequenceReport:
    """Audit outcome for a single bid."""

    bid_id: str
    versions: tuple[int, ...]
    issues: tuple[SequenceIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class AwardSequenceReport:
    """Audit outcome for all bids, sorted by bid_id."""

    bids: tuple[BidSequenceReport, ...]

    @property
    def ok(self) -> bool:
        return all(b.ok for b in self.bids)

    @property
    def issues(self) -> tuple[SequenceIssue, ...]:
        return tuple(i for b in self.bids for i in b.issues)

    @property
    def failing_bid_ids(self) -> tuple[str, ...]:
        return tuple(b.bid_id for b in self.bids if not b.ok)


def audit_versions(bid_id: str, versions: Iterable[int]) -> BidSequenceReport:
    """Audit one bid's versions (in arrival order) against ``1..N``."""
    seq = tuple(versions)
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"award_version must be an int, got {v!r}")
        if v < 1:
            raise ValueError(f"award_version must be >= 1, got {v}")
    issues: list[SequenceIssue] = []
    prev = 0
    for idx, v in enumerate(seq):
        expected = prev + 1
        if v != expected:
            if v > expected:
                kind = BAD_START if idx == 0 else GAP
                missing = (
                    f"{expected}" if v - expected == 1 else f"{expected}..{v - 1}"
                )
                detail = f"missing version {missing} before {v}"
            elif v == prev:
                kind = DUPLICATE
                detail = f"version {v} repeated"
            else:
                kind = REGRESSION
                detail = f"version {v} follows {prev}"
            issues.append(SequenceIssue(bid_id, kind, idx, v, expected, detail))
        prev = max(prev, v)
    return BidSequenceReport(bid_id=bid_id, versions=seq, issues=tuple(issues))


def audit_award_events(events: Iterable[Mapping[str, Any]]) -> AwardSequenceReport:
    """Audit outcomes_award_events grouped by ``bid_id`` in arrival order.

    Raises ``ValueError`` for non-mapping events, missing/empty ``bid_id`` or
    invalid ``award_version`` values.
    """
    grouped: dict[str, list[int]] = {}
    for n, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise ValueError(f"event {n} must be a mapping")
        bid = event.get(BID_KEY)
        if not isinstance(bid, str) or not bid.strip():
            raise ValueError(f"event {n} has missing or invalid {BID_KEY}")
        if VERSION_KEY not in event:
            raise ValueError(f"event {n} is missing {VERSION_KEY}")
        grouped.setdefault(bid, []).append(event[VERSION_KEY])
    return AwardSequenceReport(
        bids=tuple(audit_versions(b, grouped[b]) for b in sorted(grouped))
    )


def render_report(report: AwardSequenceReport) -> str:
    """Render a deterministic plain-text summary."""
    lines = [
        "Graded award sequence audit: "
        + ("PASS" if report.ok else "FAIL")
        + f" ({len(report.bids)} bids, {len(report.issues)} issues)"
    ]
    for issue in report.issues:
        lines.append(f"- {issue.bid_id} [{issue.kind}] {issue.detail}")
    return "\n".join(lines)
