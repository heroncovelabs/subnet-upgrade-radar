import pytest

from subnet_upgrade_radar.validator_error_budget_monitor import (
    STATUS_CRITICAL,
    STATUS_OK,
    STATUS_WARNING,
    AssignmentDecision,
    ErrorBudgetPolicy,
    ErrorBudgetReport,
    evaluate_error_budgets,
    render_error_budget_summary,
)


def _stream(seat, decisions, start=0):
    return [
        AssignmentDecision(seat=seat, decision=decision, sequence=start + index)
        for index, decision in enumerate(decisions)
    ]


POLICY = ErrorBudgetPolicy(
    error_budget=0.1, warn_fraction=0.5, stall_streak=3, stall_warn_streak=2, min_assignments=10
)


def test_healthy_seat_is_ok():
    report = evaluate_error_budgets(_stream("seat-a", ["accept"] * 10), POLICY)
    (seat,) = report.seats
    assert seat.assignments == 10
    assert seat.errors == 0
    assert seat.error_rate == 0.0
    assert seat.budget_consumed == 0.0
    assert seat.trailing_error_streak == 0
    assert seat.status == STATUS_OK
    assert seat.reasons == ()
    assert report.status == STATUS_OK
    assert report.alerts == ()


def test_budget_burning_raises_warning():
    decisions = ["error"] + ["accept"] * 18 + ["error", "accept"]
    report = evaluate_error_budgets(_stream("seat-a", decisions), POLICY)
    (seat,) = report.seats
    assert seat.errors == 2
    assert seat.error_rate == round(2 / 21, 6)
    assert seat.status == STATUS_WARNING
    assert seat.reasons == ("error budget burning: 95% consumed",)


def test_budget_exhausted_is_critical():
    decisions = ["error", "accept"] * 5
    report = evaluate_error_budgets(_stream("seat-a", decisions), POLICY)
    (seat,) = report.seats
    assert seat.budget_consumed == 5.0
    assert seat.status == STATUS_CRITICAL
    assert seat.reasons == ("error budget exhausted: 500% consumed",)


def test_exact_budget_boundary_is_exhausted():
    decisions = ["error"] + ["accept"] * 9
    (seat,) = evaluate_error_budgets(_stream("seat-a", decisions), POLICY).seats
    assert seat.budget_consumed == 1.0
    assert seat.status == STATUS_CRITICAL


def test_rate_alerts_wait_for_min_assignments():
    (seat,) = evaluate_error_budgets(_stream("seat-a", ["error", "accept"]), POLICY).seats
    assert seat.error_rate == 0.5
    assert seat.status == STATUS_OK


def test_early_stall_warning_before_min_assignments():
    (seat,) = evaluate_error_budgets(
        _stream("seat-a", ["accept", "error", "error"]), POLICY
    ).seats
    assert seat.trailing_error_streak == 2
    assert seat.status == STATUS_WARNING
    assert seat.reasons == ("stall risk: 2 consecutive errors (stall at 3)",)


def test_stall_streak_is_critical():
    (seat,) = evaluate_error_budgets(_stream("seat-a", ["error"] * 3), POLICY).seats
    assert seat.status == STATUS_CRITICAL
    assert seat.reasons == ("stalled: 3 consecutive errors",)


def test_recovered_seat_resets_streak():
    (seat,) = evaluate_error_budgets(
        _stream("seat-a", ["error", "error", "accept"]), POLICY
    ).seats
    assert seat.trailing_error_streak == 0
    assert seat.status == STATUS_OK


def test_stall_and_budget_reasons_combine():
    decisions = ["accept"] * 7 + ["error"] * 3
    (seat,) = evaluate_error_budgets(_stream("seat-a", decisions), POLICY).seats
    assert seat.status == STATUS_CRITICAL
    assert seat.reasons == (
        "stalled: 3 consecutive errors",
        "error budget exhausted: 300% consumed",
    )


def test_records_are_ordered_by_sequence_not_input_order():
    records = [
        AssignmentDecision("seat-a", "error", 2),
        AssignmentDecision("seat-a", "accept", 9),
        AssignmentDecision("seat-a", "error", 1),
    ]
    (seat,) = evaluate_error_budgets(records, POLICY).seats
    assert seat.trailing_error_streak == 0


def test_decisions_and_seats_are_normalized():
    records = [
        AssignmentDecision(" seat-a ", "ERROR", 0),
        AssignmentDecision("seat-a", " Error ", 1),
    ]
    (seat,) = evaluate_error_budgets(records, POLICY).seats
    assert seat.seat == "seat-a"
    assert seat.errors == 2
    assert seat.trailing_error_streak == 2


def test_seats_sorted_and_alerts_ranked_by_severity():
    records = (
        _stream("seat-c", ["accept", "error", "error"])
        + _stream("seat-a", ["accept"] * 3)
        + _stream("seat-b", ["error"] * 4)
    )
    report = evaluate_error_budgets(records, POLICY)
    assert [seat.seat for seat in report.seats] == ["seat-a", "seat-b", "seat-c"]
    assert [seat.seat for seat in report.alerts] == ["seat-b", "seat-c"]
    assert report.status == STATUS_CRITICAL


def test_evaluation_is_deterministic():
    records = _stream("seat-b", ["error", "accept"] * 6) + _stream("seat-a", ["error"] * 2)
    first = evaluate_error_budgets(records, POLICY)
    second = evaluate_error_budgets(list(reversed(records)), POLICY)
    assert first == second


def test_empty_records_report_ok():
    report = evaluate_error_budgets([], POLICY)
    assert report == ErrorBudgetReport(seats=(), status=STATUS_OK)


def test_default_policy_is_used_when_omitted():
    (seat,) = evaluate_error_budgets(_stream("seat-a", ["error"] * 5)).seats
    assert seat.status == STATUS_CRITICAL


def test_accepts_generator_input():
    records = (record for record in _stream("seat-a", ["accept"] * 2))
    assert len(evaluate_error_budgets(records, POLICY).seats) == 1


def test_summary_lists_alerts_and_signature():
    records = _stream("seat-b", ["error"] * 3) + _stream("seat-a", ["accept"])
    text = render_error_budget_summary(evaluate_error_budgets(records, POLICY))
    assert text == (
        "Validator error budget: CRITICAL (1 of 2 seats flagged)\n"
        "- [critical] seat-b: 3/3 errors; stalled: 3 consecutive errors\n"
        "-- The Ormas team"
    )


def test_summary_rejects_non_report():
    with pytest.raises(TypeError):
        render_error_budget_summary({"status": "ok"})


def test_duplicate_sequence_rejected():
    records = [AssignmentDecision("seat-a", "accept", 1), AssignmentDecision("seat-a", "error", 1)]
    with pytest.raises(ValueError, match="duplicate sequence"):
        evaluate_error_budgets(records, POLICY)


def test_same_sequence_on_different_seats_allowed():
    records = [AssignmentDecision("seat-a", "accept", 1), AssignmentDecision("seat-b", "error", 1)]
    assert len(evaluate_error_budgets(records, POLICY).seats) == 2


@pytest.mark.parametrize(
    "record, error",
    [
        (("seat-a", "error", 0), TypeError),
        (AssignmentDecision("", "error", 0), ValueError),
        (AssignmentDecision("   ", "error", 0), ValueError),
        (AssignmentDecision(7, "error", 0), ValueError),
        (AssignmentDecision("seat-a", "", 0), ValueError),
        (AssignmentDecision("seat-a", None, 0), ValueError),
        (AssignmentDecision("seat-a", "error", -1), ValueError),
        (AssignmentDecision("seat-a", "error", 1.0), TypeError),
        (AssignmentDecision("seat-a", "error", True), TypeError),
    ],
)
def test_invalid_records_rejected(record, error):
    with pytest.raises(error):
        evaluate_error_budgets([record], POLICY)


@pytest.mark.parametrize("records", [None, 42, "seat-a", b"seat-a"])
def test_non_iterable_records_rejected(records):
    with pytest.raises(TypeError):
        evaluate_error_budgets(records, POLICY)


def test_invalid_policy_type_rejected():
    with pytest.raises(TypeError):
        evaluate_error_budgets([], {"error_budget": 0.1})


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"error_budget": 0}, ValueError),
        ({"error_budget": 1.5}, ValueError),
        ({"error_budget": float("nan")}, ValueError),
        ({"error_budget": "0.1"}, TypeError),
        ({"error_budget": True}, TypeError),
        ({"warn_fraction": 0}, ValueError),
        ({"warn_fraction": float("inf")}, ValueError),
        ({"stall_streak": 0}, ValueError),
        ({"stall_streak": 2.0}, TypeError),
        ({"stall_warn_streak": 0}, ValueError),
        ({"stall_streak": 3, "stall_warn_streak": 3}, ValueError),
        ({"min_assignments": 0}, ValueError),
        ({"min_assignments": False}, TypeError),
    ],
)
def test_invalid_policy_rejected(kwargs, error):
    with pytest.raises(error):
        ErrorBudgetPolicy(**kwargs)
