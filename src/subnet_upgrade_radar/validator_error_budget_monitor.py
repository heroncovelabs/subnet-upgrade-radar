"""Error-budget monitor for validator assignment decisions.

Each validator seat receives a stream of assignment decisions such as
``accept``, ``reject``, or ``error``. This module tracks the
``decision=error`` rate per seat against a configured error budget and
raises alerts *before* a single validator stalls: a run of consecutive
trailing errors on one seat triggers a warning well ahead of the stall
threshold, independently of the seat's overall error rate.

Evaluation is pure and deterministic: records are ordered by their
``sequence`` number, seats are reported in sorted order, and no clock or
randomness is consulted.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "AssignmentDecision",
    "ErrorBudgetPolicy",
    "SeatErrorBudget",
    "ErrorBudgetReport",
    "ERROR_DECISION",
    "STATUS_OK",
    "STATUS_WARNING",
    "STATUS_CRITICAL",
    "evaluate_error_budgets",
    "render_error_budget_summary",
]

ERROR_DECISION = "error"

STATUS_OK = "ok"
STATUS_WARNING = "warning"
STATUS_CRITICAL = "critical"
_STATUS_RANK = {STATUS_OK: 0, STATUS_WARNING: 1, STATUS_CRITICAL: 2}

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class AssignmentDecision:
    """One assignment decision recorded for a validator seat."""

    seat: str
    decision: str
    sequence: int


@dataclass(frozen=True)
class ErrorBudgetPolicy:
    """Thresholds for the per-seat error budget and stall early warning.

    Attributes:
        error_budget: Maximum tolerated error rate in ``(0, 1]``.
        warn_fraction: Fraction of the budget, in ``(0, 1]``, at which a
            seat is flagged as a warning.
        stall_streak: Consecutive trailing errors treated as a stall.
        stall_warn_streak: Consecutive trailing errors that raise an early
            warning; must be at least 1 and below ``stall_streak``.
        min_assignments: Assignments required before rate-based alerts
            apply, so a single early error does not exhaust the budget.
    """

    error_budget: float = 0.05
    warn_fraction: float = 0.5
    stall_streak: int = 5
    stall_warn_streak: int = 2
    min_assignments: int = 20

    def __post_init__(self) -> None:
        _require_fraction("error_budget", self.error_budget)
        _require_fraction("warn_fraction", self.warn_fraction)
        _require_positive_int("stall_streak", self.stall_streak)
        _require_positive_int("stall_warn_streak", self.stall_warn_streak)
        _require_positive_int("min_assignments", self.min_assignments)
        if self.stall_warn_streak >= self.stall_streak:
            raise ValueError("stall_warn_streak must be lower than stall_streak")


@dataclass(frozen=True)
class SeatErrorBudget:
    """Error-budget state for one validator seat."""

    seat: str
    assignments: int
    errors: int
    error_rate: float
    budget_consumed: float
    trailing_error_streak: int
    status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ErrorBudgetReport:
    """Monitor output across all seats, sorted by seat id."""

    seats: tuple[SeatErrorBudget, ...]
    status: str

    @property
    def alerts(self) -> tuple[SeatErrorBudget, ...]:
        """Seats needing attention, most severe first, then by seat id."""
        flagged = [seat for seat in self.seats if seat.status != STATUS_OK]
        return tuple(
            sorted(flagged, key=lambda seat: (-_STATUS_RANK[seat.status], seat.seat))
        )


def _require_fraction(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1]")


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


def _validated(record: object) -> AssignmentDecision:
    if not isinstance(record, AssignmentDecision):
        raise TypeError("records must be AssignmentDecision instances")
    if not isinstance(record.seat, str) or not record.seat.strip():
        raise ValueError("seat must be a non-empty string")
    if not isinstance(record.decision, str) or not record.decision.strip():
        raise ValueError("decision must be a non-empty string")
    if isinstance(record.sequence, bool) or not isinstance(record.sequence, int):
        raise TypeError("sequence must be an int")
    if record.sequence < 0:
        raise ValueError("sequence must be non-negative")
    return AssignmentDecision(
        seat=record.seat.strip(),
        decision=record.decision.strip().lower(),
        sequence=record.sequence,
    )


def _evaluate_seat(
    seat: str, decisions: list[str], policy: ErrorBudgetPolicy
) -> SeatErrorBudget:
    assignments = len(decisions)
    errors = sum(1 for decision in decisions if decision == ERROR_DECISION)
    error_rate = errors / assignments
    budget_consumed = error_rate / policy.error_budget

    streak = 0
    for decision in reversed(decisions):
        if decision != ERROR_DECISION:
            break
        streak += 1

    critical: list[str] = []
    warning: list[str] = []
    if streak >= policy.stall_streak:
        critical.append(f"stalled: {streak} consecutive errors")
    elif streak >= policy.stall_warn_streak:
        warning.append(
            f"stall risk: {streak} consecutive errors "
            f"(stall at {policy.stall_streak})"
        )
    if assignments >= policy.min_assignments:
        if budget_consumed >= 1:
            critical.append(f"error budget exhausted: {budget_consumed:.0%} consumed")
        elif budget_consumed >= policy.warn_fraction:
            warning.append(f"error budget burning: {budget_consumed:.0%} consumed")

    if critical:
        status = STATUS_CRITICAL
    elif warning:
        status = STATUS_WARNING
    else:
        status = STATUS_OK
    return SeatErrorBudget(
        seat=seat,
        assignments=assignments,
        errors=errors,
        error_rate=round(error_rate, 6),
        budget_consumed=round(budget_consumed, 6),
        trailing_error_streak=streak,
        status=status,
        reasons=tuple(critical + warning),
    )


def evaluate_error_budgets(
    records: Iterable[AssignmentDecision],
    policy: ErrorBudgetPolicy | None = None,
) -> ErrorBudgetReport:
    """Evaluate the ``decision=error`` budget for every validator seat.

    Seat ids are stripped and decisions are compared case-insensitively.
    Records for a seat are ordered by ``sequence``; the trailing error
    streak counts consecutive errors at the end of that order.

    Raises:
        TypeError: If ``records`` is not an iterable of
            ``AssignmentDecision`` or a field has the wrong type.
        ValueError: If a field is empty or negative, or a seat repeats a
            sequence number.
    """
    if policy is None:
        policy = ErrorBudgetPolicy()
    elif not isinstance(policy, ErrorBudgetPolicy):
        raise TypeError("policy must be an ErrorBudgetPolicy")
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of AssignmentDecision")

    by_seat: dict[str, dict[int, str]] = {}
    for raw in records:
        record = _validated(raw)
        sequences = by_seat.setdefault(record.seat, {})
        if record.sequence in sequences:
            raise ValueError(
                f"duplicate sequence {record.sequence} for seat {record.seat!r}"
            )
        sequences[record.sequence] = record.decision

    seats = tuple(
        _evaluate_seat(
            seat,
            [by_seat[seat][sequence] for sequence in sorted(by_seat[seat])],
            policy,
        )
        for seat in sorted(by_seat)
    )
    status = max(
        (seat.status for seat in seats), key=_STATUS_RANK.__getitem__, default=STATUS_OK
    )
    return ErrorBudgetReport(seats=seats, status=status)


def render_error_budget_summary(report: ErrorBudgetReport) -> str:
    """Render a plain-text alert summary suitable for posting externally."""
    if not isinstance(report, ErrorBudgetReport):
        raise TypeError("report must be an ErrorBudgetReport")
    lines = [
        f"Validator error budget: {report.status.upper()} "
        f"({len(report.alerts)} of {len(report.seats)} seats flagged)"
    ]
    for seat in report.alerts:
        lines.append(
            f"- [{seat.status}] {seat.seat}: {seat.errors}/{seat.assignments} errors; "
            + "; ".join(seat.reasons)
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
