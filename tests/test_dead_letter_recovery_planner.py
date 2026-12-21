import pytest

from subnet_upgrade_radar.dead_letter_recovery_planner import (
    DROP,
    REQUEUE,
    REVIEW,
    DeadLetterEntry,
    RecoveryDecision,
    classify_error,
    decide,
    parse_entry,
    plan_recovery,
    render_summary,
)


@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (503, "Service Unavailable"),
        (502, "bad gateway"),
        (504, "gateway timeout"),
        (None, "read timed out after 30s"),
        (None, "upstream unavailable"),
        (None, "HTTP 503 from public repo mirror"),
        (429, "rate limited"),
    ],
)
def test_transient_errors(status_code, error):
    assert classify_error(status_code, error) == "transient"


@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (422, "unprocessable entity"),
        (400, "bad request"),
        (None, "Schema validation failed: field 'netuid'"),
        (None, "invalid spec_version"),
        (None, "malformed JSON payload"),
        (503, "validation failed before upstream became unavailable"),
    ],
)
def test_permanent_errors(status_code, error):
    assert classify_error(status_code, error) == "permanent"


def test_unknown_error():
    assert classify_error(500, "internal server error") == "unknown"
    assert classify_error(None, "") == "unknown"


def test_decide_requeues_transient_within_budget():
    entry = DeadLetterEntry("a", "Service Unavailable", 503, attempts=2)
    assert decide(entry) == RecoveryDecision("a", REQUEUE, "transient_failure")


def test_decide_reviews_exhausted_transient():
    entry = DeadLetterEntry("a", "timeout", None, attempts=3)
    assert decide(entry, max_attempts=3) == RecoveryDecision("a", REVIEW, "attempts_exhausted")


def test_decide_drops_permanent_regardless_of_attempts():
    entry = DeadLetterEntry("a", "schema validation failed", 422, attempts=0)
    assert decide(entry) == RecoveryDecision("a", DROP, "permanent_validation_failure")


def test_decide_reviews_unclassified():
    entry = DeadLetterEntry("a", "segfault", 500)
    assert decide(entry) == RecoveryDecision("a", REVIEW, "unclassified_failure")


def test_plan_recovery_separates_and_sorts():
    entries = [
        {"id": "c", "error": "invalid hotkey", "status_code": 400},
        {"id": "a", "error": "Service Unavailable", "status_code": 503},
        DeadLetterEntry("b", "read timed out", attempts=9),
        {"id": "d", "error": "connection timeout"},
        {"id": "e", "error": "boom", "status_code": 500},
    ]
    plan = plan_recovery(entries)
    assert plan.requeue == ("a", "d")
    assert plan.drop == ("c",)
    assert plan.review == ("b", "e")
    assert [d.entry_id for d in plan.decisions] == ["a", "b", "c", "d", "e"]


def test_plan_recovery_is_order_independent():
    entries = [
        {"id": "x", "error": "503"},
        {"id": "y", "error": "malformed"},
        {"id": "z", "error": "???"},
    ]
    assert plan_recovery(entries) == plan_recovery(list(reversed(entries)))


def test_plan_recovery_empty():
    plan = plan_recovery([])
    assert plan.decisions == ()
    assert plan.requeue == plan.drop == plan.review == ()


def test_plan_recovery_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        plan_recovery([{"id": "a", "error": "503"}, {"id": "a", "error": "timeout"}])


@pytest.mark.parametrize("entries", ["abc", b"abc", {"id": "a", "error": "x"}])
def test_plan_recovery_rejects_non_iterable_batches(entries):
    with pytest.raises(TypeError):
        plan_recovery(entries)


@pytest.mark.parametrize("max_attempts", [0, -1])
def test_max_attempts_must_be_positive(max_attempts):
    with pytest.raises(ValueError):
        plan_recovery([], max_attempts=max_attempts)


@pytest.mark.parametrize("max_attempts", [True, 2.0, "3"])
def test_max_attempts_must_be_int(max_attempts):
    with pytest.raises(TypeError):
        decide(DeadLetterEntry("a", "503"), max_attempts=max_attempts)


@pytest.mark.parametrize(
    ("raw", "exc"),
    [
        ("not a mapping", TypeError),
        ({"error": "503"}, ValueError),
        ({"id": "a"}, ValueError),
        ({"id": "", "error": "503"}, ValueError),
        ({"id": "   ", "error": "503"}, ValueError),
        ({"id": 7, "error": "503"}, ValueError),
        ({"id": "a", "error": None}, TypeError),
        ({"id": "a", "error": "x", "status_code": "503"}, TypeError),
        ({"id": "a", "error": "x", "status_code": True}, TypeError),
        ({"id": "a", "error": "x", "status_code": 99}, ValueError),
        ({"id": "a", "error": "x", "status_code": 600}, ValueError),
        ({"id": "a", "error": "x", "attempts": -1}, ValueError),
        ({"id": "a", "error": "x", "attempts": 1.5}, TypeError),
        ({"id": "a", "error": "x", "attempts": False}, TypeError),
    ],
)
def test_parse_entry_rejects_invalid_input(raw, exc):
    with pytest.raises(exc):
        parse_entry(raw)


def test_parse_entry_defaults():
    assert parse_entry({"id": "a", "error": "x"}) == DeadLetterEntry("a", "x", None, 1)


def test_render_summary_is_signed_and_deterministic():
    plan = plan_recovery(
        [
            {"id": "b", "error": "invalid payload", "status_code": 422},
            {"id": "a", "error": "Service Unavailable", "status_code": 503},
        ]
    )
    text = render_summary(plan)
    assert text == render_summary(plan)
    assert text == (
        "## Feeder dead-letter recovery plan\n"
        "\n"
        "- Requeue: 1\n"
        "- Drop: 1\n"
        "- Review: 0\n"
        "\n"
        "- `a`: requeue (transient_failure)\n"
        "- `b`: drop (permanent_validation_failure)\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_summary_empty_plan():
    assert render_summary(plan_recovery([])).endswith("- Review: 0\n\n-- The Ormas team\n")
