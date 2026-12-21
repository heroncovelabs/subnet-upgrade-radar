"""Unit tests for the PostgreSQL transaction retry-budget tracker.

Covers the 40001 / 40P01 classification helpers, bounded exponential backoff,
budget exhaustion, per-statement caps, hotspot ranking, and invalid inputs.
"""
import json

import pytest

from subnet_upgrade_radar.postgres_tx_retry_budget import (
    DEFAULT_HOTSPOT_LIMIT,
    DEFAULT_MAX_DELAY_SECONDS,
    DEADLOCK,
    MAX_BACKOFF_SHIFT,
    RETRYABLE_SQLSTATES,
    SERIALIZATION_FAILURE,
    RetryBudgetConfig,
    RetryBudgetTracker,
    RetryDecision,
    TableHotspot,
    classify_sqlstate,
    compute_delay_seconds,
    extract_statement_tables,
    is_retryable_sqlstate,
)

SERIALIZE_SQL = "UPDATE accounts SET balance = balance - 10 WHERE id = 1"
DEADLOCK_SQL = (
    "SELECT * FROM orders o JOIN ledger l ON o.id = l.order_id WHERE o.id = 7"
)


def make_tracker(**overrides):
    return RetryBudgetTracker(RetryBudgetConfig(**overrides))


# --- constants and classification -----------------------------------------


def test_constants_are_the_two_transaction_errors():
    assert SERIALIZATION_FAILURE == "40001"
    assert DEADLOCK == "40P01"
    assert RETRYABLE_SQLSTATES == frozenset({"40001", "40P01"})
    assert DEFAULT_MAX_DELAY_SECONDS == 30.0
    assert DEFAULT_HOTSPOT_LIMIT == 5
    assert MAX_BACKOFF_SHIFT >= 1


@pytest.mark.parametrize("sqlstate", ["40001", "40P01"])
def test_retryable_sqlstates_are_recognised(sqlstate):
    assert is_retryable_sqlstate(sqlstate) is True
    assert classify_sqlstate(sqlstate) is not None


@pytest.mark.parametrize(
    "sqlstate",
    [
        "23505",
        "40P02",
        "40001 ",
        "40001\n",
        "57014",
        "",
        None,
        40001,
        400001,
        True,
        b"40001",
        ["40001"],
    ],
)
def test_non_retryable_values_return_false_and_none(sqlstate):
    assert is_retryable_sqlstate(sqlstate) is False
    assert classify_sqlstate(sqlstate) is None


def test_classify_labels_each_code():
    assert classify_sqlstate(SERIALIZATION_FAILURE) == "serialization_failure"
    assert classify_sqlstate(DEADLOCK) == "deadlock_detected"
    assert classify_sqlstate("23505") is None


# --- backoff ---------------------------------------------------------------


def test_backoff_doubles_and_is_deterministic():
    delays = [compute_delay_seconds(n, base_delay_seconds=0.1) for n in range(1, 6)]
    assert delays == [0.1, 0.2, 0.4, 0.8, 1.6]
    assert delays == [compute_delay_seconds(n, base_delay_seconds=0.1) for n in range(1, 6)]


def test_backoff_respects_custom_multiplier():
    assert compute_delay_seconds(1, base_delay_seconds=2.0, multiplier=3.0) == 2.0
    assert compute_delay_seconds(2, base_delay_seconds=2.0, multiplier=3.0) == 6.0
    assert compute_delay_seconds(3, base_delay_seconds=2.0, multiplier=3.0) == 18.0


def test_backoff_is_capped_at_max_delay():
    assert compute_delay_seconds(1, base_delay_seconds=1.0, max_delay_seconds=3.0) == 1.0
    assert compute_delay_seconds(2, base_delay_seconds=1.0, max_delay_seconds=3.0) == 2.0
    assert compute_delay_seconds(3, base_delay_seconds=1.0, max_delay_seconds=3.0) == 3.0
    assert compute_delay_seconds(50, base_delay_seconds=1.0, max_delay_seconds=3.0) == 3.0


def test_backoff_never_overflows_for_huge_attempts():
    assert compute_delay_seconds(10**6, base_delay_seconds=1.0) == DEFAULT_MAX_DELAY_SECONDS
    assert compute_delay_seconds(500, base_delay_seconds=1.0, max_delay_seconds=1.0) == 1.0


def test_backoff_accepts_integer_zero_delay_and_unit_multiplier():
    assert compute_delay_seconds(4, base_delay_seconds=0) == 0.0
    assert compute_delay_seconds(4, base_delay_seconds=0.5, multiplier=1) == 0.5


@pytest.mark.parametrize("attempt", [0, -1, -100])
def test_backoff_rejects_non_positive_attempt(attempt):
    with pytest.raises(ValueError):
        compute_delay_seconds(attempt)


@pytest.mark.parametrize("attempt", [1.0, "1", True, None])
def test_backoff_rejects_non_int_attempt(attempt):
    with pytest.raises(TypeError):
        compute_delay_seconds(attempt)


@pytest.mark.parametrize("value", [-1, -0.01, float("inf"), float("nan")])
def test_backoff_rejects_bad_delays(value):
    with pytest.raises(ValueError):
        compute_delay_seconds(1, base_delay_seconds=value)
    with pytest.raises(ValueError):
        compute_delay_seconds(1, max_delay_seconds=value)


@pytest.mark.parametrize("value", ["0.1", True, None])
def test_backoff_rejects_non_numeric_delays(value):
    with pytest.raises(TypeError):
        compute_delay_seconds(1, base_delay_seconds=value)
    with pytest.raises(TypeError):
        compute_delay_seconds(1, max_delay_seconds=value)


@pytest.mark.parametrize("value", [0.5, 0, -1])
def test_backoff_rejects_multiplier_below_one(value):
    with pytest.raises(ValueError):
        compute_delay_seconds(1, multiplier=value)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_backoff_rejects_non_finite_multiplier(value):
    with pytest.raises(ValueError):
        compute_delay_seconds(1, multiplier=value)


@pytest.mark.parametrize("value", ["2", True, None])
def test_backoff_rejects_non_numeric_multiplier(value):
    with pytest.raises(TypeError):
        compute_delay_seconds(1, multiplier=value)


# --- SQL table scanning ----------------------------------------------------


def test_extract_tables_from_from_and_join():
    sql = "SELECT * FROM accounts a JOIN orders o ON a.id = o.account_id"
    assert extract_statement_tables(sql) == ("accounts", "orders")


def test_extract_tables_includes_update_target_and_dedups_in_sorted_order():
    sql = "UPDATE accounts SET x = 1 FROM ledger WHERE accounts.id = ledger.id"
    assert extract_statement_tables(sql) == ("accounts", "ledger")
    sql = "UPDATE accounts SET x = 1"
    assert extract_statement_tables(sql) == ("accounts",)
    sql = "SELECT * FROM b, a JOIN b ON 1 = 1"
    # Only keyword-led relation names are reported; the comma list after FROM gives "b".
    assert extract_statement_tables(sql) == ("b",)


def test_extract_tables_keeps_schema_qualifier_and_lowercases():
    assert extract_statement_tables("SELECT * FROM Public.Accounts") == ("public.accounts",)
    assert extract_statement_tables("DELETE FROM x USING y JOIN public.z ON 1=1") == (
        "public.z",
        "x",
        "y",
    )


def test_extract_tables_handles_delete_using_clause():
    assert extract_statement_tables("DELETE FROM x USING y") == ("x", "y")


def test_extract_tables_handles_whitespace_around_dot():
    assert extract_statement_tables("SELECT * FROM app . accounts") == ("app.accounts",)


def test_extract_tables_handles_quoted_identifiers():
    sql = 'SELECT * FROM "Mixed Case" JOIN "public"."Orders" ON 1=1'
    assert extract_statement_tables(sql) == ("mixed case", "public.orders")


def test_extract_tables_ignores_string_literals_and_comments():
    sql = (
        "SELECT * FROM accounts -- JOIN secrets\n"
        "/* FROM hidden */ WHERE note = 'FROM fake JOIN other'"
    )
    assert extract_statement_tables(sql) == ("accounts",)


def test_extract_tables_ignores_doubled_quotes_inside_literals():
    sql = "SELECT * FROM accounts WHERE note = 'it''s FROM fake'"
    assert extract_statement_tables(sql) == ("accounts",)


def test_extract_tables_returns_empty_tuple_when_no_relation_keyword():
    assert extract_statement_tables("INSERT INTO t VALUES (1)") == ()
    assert extract_statement_tables("SELECT 1") == ()
    assert extract_statement_tables("") == ()
    assert extract_statement_tables("   ") == ()


def test_extract_tables_is_case_insensitive_on_keywords():
    assert extract_statement_tables("select * from t join u on 1=1") == ("t", "u")
    assert extract_statement_tables("select * FrOm t\nJoIn u on 1=1") == ("t", "u")


def test_extract_tables_does_not_match_substrings_of_other_words():
    sql = "SELECT transform FROM table_name JOIN thing ON 1=1"
    assert extract_statement_tables(sql) == ("table_name", "thing")


@pytest.mark.parametrize("statement", [None, 5, b"SELECT 1", ["SELECT 1"]])
def test_extract_tables_rejects_non_strings(statement):
    with pytest.raises(TypeError):
        extract_statement_tables(statement)


# --- config ----------------------------------------------------------------


def test_config_defaults():
    config = RetryBudgetConfig()
    assert config.max_attempts == 3
    assert config.base_delay_seconds == 0.05
    assert config.multiplier == 2.0
    assert config.max_delay_seconds == DEFAULT_MAX_DELAY_SECONDS
    assert config.max_retries_per_statement is None


def test_config_accepts_integer_delays_and_per_statement_cap():
    config = RetryBudgetConfig(
        max_attempts=5,
        base_delay_seconds=1,
        multiplier=2,
        max_delay_seconds=8,
        max_retries_per_statement=2,
    )
    assert config.base_delay_seconds == 1
    assert config.max_delay_seconds == 8
    assert config.max_retries_per_statement == 2


@pytest.mark.parametrize("value", [0, -1])
def test_config_rejects_non_positive_max_attempts(value):
    with pytest.raises(ValueError):
        RetryBudgetConfig(max_attempts=value)


@pytest.mark.parametrize("value", [1.5, "3", True, None])
def test_config_rejects_non_int_max_attempts(value):
    with pytest.raises(TypeError):
        RetryBudgetConfig(max_attempts=value)


@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_config_rejects_bad_delays(value):
    with pytest.raises(ValueError):
        RetryBudgetConfig(base_delay_seconds=value)
    with pytest.raises(ValueError):
        RetryBudgetConfig(max_delay_seconds=value)


@pytest.mark.parametrize("value", ["0.1", True, None])
def test_config_rejects_non_numeric_delays(value):
    with pytest.raises(TypeError):
        RetryBudgetConfig(base_delay_seconds=value)
    with pytest.raises(TypeError):
        RetryBudgetConfig(max_delay_seconds=value)


def test_config_rejects_base_above_max():
    with pytest.raises(ValueError):
        RetryBudgetConfig(base_delay_seconds=2.0, max_delay_seconds=1.0)


@pytest.mark.parametrize("value", [0.99, 0, -2])
def test_config_rejects_multiplier_below_one(value):
    with pytest.raises(ValueError):
        RetryBudgetConfig(multiplier=value)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_config_rejects_non_finite_multiplier(value):
    with pytest.raises(ValueError):
        RetryBudgetConfig(multiplier=value)


@pytest.mark.parametrize("value", [0, -1])
def test_config_rejects_non_positive_statement_cap(value):
    with pytest.raises(ValueError):
        RetryBudgetConfig(max_retries_per_statement=value)


@pytest.mark.parametrize("value", [1.5, True, "2"])
def test_config_rejects_non_int_statement_cap(value):
    with pytest.raises(TypeError):
        RetryBudgetConfig(max_retries_per_statement=value)


def test_tracker_rejects_wrong_config_type():
    with pytest.raises(TypeError):
        RetryBudgetTracker(config={"max_attempts": 3})  # type: ignore[arg-type]


# --- tracker happy path ----------------------------------------------------


def test_first_serialization_failure_grants_retry_with_base_delay():
    tracker = make_tracker(max_attempts=3, base_delay_seconds=0.25)
    decision = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert decision == RetryDecision(
        retry=True,
        reason="retry",
        sqlstate="40001",
        kind="serialization_failure",
        attempt=1,
        retries_used=1,
        remaining_attempts=2,
        delay_seconds=0.25,
        tables=("accounts",),
    )
    assert tracker.attempts == 1
    assert tracker.retries_used == 1
    assert tracker.remaining_attempts == 2
    assert tracker.exhausted is False


def test_deadlock_is_retried_and_labelled():
    tracker = make_tracker(max_attempts=2)
    decision = tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    assert decision.retry is True
    assert decision.kind == "deadlock_detected"
    assert decision.sqlstate == "40P01"
    assert decision.tables == ("ledger", "orders")


def test_delays_grow_exponentially_then_cap():
    tracker = make_tracker(
        max_attempts=6, base_delay_seconds=1.0, multiplier=2.0, max_delay_seconds=5.0
    )
    delays = [
        tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL).delay_seconds
        for _ in range(5)
    ]
    assert delays == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_retries_run_out_and_final_failure_is_refused():
    tracker = make_tracker(max_attempts=3, base_delay_seconds=1.0)
    first = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    second = tracker.record_failure(DEADLOCK, SERIALIZE_SQL)
    third = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert [first.retry, second.retry, third.retry] == [True, True, False]
    assert [first.delay_seconds, second.delay_seconds, third.delay_seconds] == [1.0, 2.0, None]
    assert third.reason == "attempt_budget_exhausted"
    assert third.remaining_attempts == 0
    assert tracker.exhausted is True
    assert tracker.retries_used == 2
    assert tracker.attempts == 3


def test_failures_after_exhaustion_keep_being_refused():
    tracker = make_tracker(max_attempts=2)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    extra = tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    assert extra.retry is False
    assert extra.reason == "attempt_budget_exhausted"
    assert tracker.attempts == 3
    assert tracker.remaining_attempts == 0
    assert tracker.retries_used == 1


def test_max_attempts_one_never_retries():
    tracker = make_tracker(max_attempts=1)
    decision = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZATION_FAILURE)
    assert decision.retry is False
    assert decision.reason == "attempt_budget_exhausted"
    assert decision.delay_seconds is None
    assert tracker.retries_used == 0


# --- non-retryable errors --------------------------------------------------


@pytest.mark.parametrize("sqlstate", ["23505", "57014", "XX000", None, 40001, ""])
def test_non_retryable_failure_consumes_attempt_without_retry(sqlstate):
    tracker = make_tracker(max_attempts=3)
    decision = tracker.record_failure(sqlstate, SERIALIZE_SQL)
    assert decision.retry is False
    assert decision.reason == "non_retryable"
    assert decision.kind is None
    assert decision.delay_seconds is None
    assert decision.tables == ()
    assert tracker.attempts == 1
    assert tracker.retries_used == 0
    assert tracker.retryable_failures == 0
    assert tracker.hotspots() == ()


def test_non_retryable_failure_then_retryable_still_gets_base_delay():
    tracker = make_tracker(max_attempts=4, base_delay_seconds=0.5)
    first = tracker.record_failure("23505", SERIALIZE_SQL)
    second = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert first.retry is False
    assert second.retry is True
    assert second.attempt == 2
    assert second.delay_seconds == 0.5
    assert second.remaining_attempts == 2


def test_non_retryable_failure_counts_under_invalid_bucket():
    tracker = make_tracker()
    tracker.record_failure(None, SERIALIZE_SQL)
    assert tracker.failures_by_sqlstate() == {"<invalid>": 1}
    assert tracker.history[-1].sqlstate is None


# --- per-statement budget --------------------------------------------------


def test_statement_cap_limits_retries_for_one_fingerprint():
    tracker = make_tracker(
        max_attempts=10,
        max_retries_per_statement=2,
        base_delay_seconds=1.0,
    )
    results = [tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL) for _ in range(4)]
    assert [r.retry for r in results] == [True, True, False, False]
    assert results[2].reason == "statement_budget_exhausted"
    assert results[3].reason == "statement_budget_exhausted"
    assert tracker.retries_used == 2
    assert tracker.remaining_attempts == 6


def test_statement_cap_allows_other_statements_to_retry():
    tracker = make_tracker(max_attempts=10, max_retries_per_statement=1)
    first = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    capped = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    other = tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    assert first.retry is True
    assert capped.retry is False
    assert capped.reason == "statement_budget_exhausted"
    assert other.retry is True


def test_statement_fingerprint_collapses_whitespace():
    tracker = make_tracker(max_attempts=10, max_retries_per_statement=1)
    tracker.record_failure(SERIALIZATION_FAILURE, "UPDATE t SET x=1")
    spaced = tracker.record_failure(SERIALIZATION_FAILURE, "UPDATE   t\nSET x=1")
    assert spaced.retry is False
    assert spaced.reason == "statement_budget_exhausted"


def test_statement_budget_reported_before_attempt_budget_when_both_spent():
    tracker = make_tracker(max_attempts=3, max_retries_per_statement=1)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    second = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert second.reason == "statement_budget_exhausted"
    third = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert third.reason == "attempt_budget_exhausted"


# --- next_delay_seconds ---------------------------------------------------


def test_next_delay_matches_recorded_delay():
    tracker = make_tracker(max_attempts=4, base_delay_seconds=0.5)
    assert tracker.next_delay_seconds() == 0.5
    first = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert first.delay_seconds == 0.5
    assert tracker.next_delay_seconds() == 1.0
    second = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert second.delay_seconds == 1.0


def test_next_delay_is_none_once_budget_is_spent():
    tracker = make_tracker(max_attempts=3, base_delay_seconds=1.0)
    assert tracker.next_delay_seconds() == 1.0
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert tracker.next_delay_seconds() == 2.0
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert tracker.next_delay_seconds() == 4.0
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert tracker.next_delay_seconds() is None
    assert tracker.remaining_attempts == 0


# --- hotspots ---------------------------------------------------------------


def test_hotspots_rank_by_retries_then_statements_then_name():
    tracker = make_tracker(max_attempts=20)
    # Hot "accounts" twice via two statements.
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM accounts WHERE id = 1")
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM accounts WHERE id = 2")
    # Hot "orders" twice via one statement.
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM orders WHERE id = 1")
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT  *  FROM orders WHERE id = 1")
    # Tie on retries=1, statements=1: "beta" should follow "alpha" alphabetically.
    tracker.record_failure(DEADLOCK, "SELECT * FROM beta")
    tracker.record_failure(DEADLOCK, "SELECT * FROM alpha")
    # One statement touching two tables.
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM accounts JOIN audit_log ON 1=1")

    assert tracker.hotspots() == (
        TableHotspot(table="accounts", retries=3, statements=3),
        TableHotspot(table="orders", retries=2, statements=1),
        TableHotspot(table="alpha", retries=1, statements=1),
        TableHotspot(table="audit_log", retries=1, statements=1),
        TableHotspot(table="beta", retries=1, statements=1),
    )
    assert tracker.hotspot_names(2) == ("accounts", "orders")


def test_hotspots_limit_zero_and_none():
    tracker = make_tracker(max_attempts=10)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    assert tracker.hotspots(0) == ()
    assert tracker.hotspot_names(None) == ("accounts", "ledger", "orders")
    assert tracker.hotspot_names(1) == ("accounts",)
    assert len(tracker.hotspots()) == 3  # below DEFAULT_HOTSPOT_LIMIT


@pytest.mark.parametrize("limit", [-1, -5])
def test_hotspots_reject_negative_limit(limit):
    tracker = make_tracker()
    with pytest.raises(ValueError):
        tracker.hotspots(limit)


@pytest.mark.parametrize("limit", [1.5, "2", True])
def test_hotspots_reject_non_int_limit(limit):
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.hotspots(limit)


def test_refused_failures_do_not_add_hotspots():
    tracker = make_tracker(max_attempts=2, base_delay_seconds=0.1)
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM accounts")
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM accounts")
    # Third failure is over budget and its different table must not be counted.
    refused = tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM other_table")
    assert refused.retry is False
    assert refused.tables == ("other_table",)
    assert tracker.hotspot_names() == ("accounts",)
    assert tracker.table_retry_counts() == {"accounts": 1}


def test_table_retry_counts_are_sorted_copy():
    tracker = make_tracker(max_attempts=5)
    tracker.record_failure(SERIALIZATION_FAILURE, "SELECT * FROM z JOIN a ON 1=1")
    counts = tracker.table_retry_counts()
    assert list(counts) == ["a", "z"]
    counts["a"] = 99
    assert tracker.table_retry_counts()["a"] == 1


# --- record_named_failure --------------------------------------------------


def test_record_named_failure_normalizes_and_ranks_tables():
    tracker = make_tracker(max_attempts=4)
    first = tracker.record_named_failure("40P01", [" Ledger ", "ORDERS", "orders", ""])
    assert first.retry is True
    assert first.tables == ("ledger", "orders")
    second = tracker.record_named_failure(SERIALIZATION_FAILURE, ["orders"])
    assert second.tables == ("orders",)
    assert tracker.hotspots() == (
        TableHotspot(table="orders", retries=2, statements=2),
        TableHotspot(table="ledger", retries=1, statements=1),
    )


def test_record_named_failure_uses_statement_key_for_budget():
    tracker = make_tracker(max_attempts=6, max_retries_per_statement=1)
    first = tracker.record_named_failure(SERIALIZATION_FAILURE, ["t"], statement_key="q1")
    second = tracker.record_named_failure(SERIALIZATION_FAILURE, ["other"], statement_key="q1")
    third = tracker.record_named_failure(SERIALIZATION_FAILURE, ["other"], statement_key="  q1  ")
    assert first.retry is True
    assert second.retry is False
    assert second.reason == "statement_budget_exhausted"
    assert third.retry is False


def test_record_named_failure_skips_hotspots_for_non_retryable():
    tracker = make_tracker()
    decision = tracker.record_named_failure("23505", ["orders"])
    assert decision.retry is False
    assert decision.tables == ()
    assert tracker.hotspots() == ()


@pytest.mark.parametrize("tables", ["orders", b"orders", None, 5])
def test_record_named_failure_rejects_non_iterables_or_strings(tables):
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.record_named_failure(SERIALIZATION_FAILURE, tables)


def test_record_named_failure_rejects_non_string_table_names():
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.record_named_failure(SERIALIZATION_FAILURE, ["orders", 3])


def test_record_named_failure_rejects_non_string_statement_key():
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.record_named_failure(SERIALIZATION_FAILURE, ["orders"], statement_key=5)


# --- invalid statement input ----------------------------------------------


@pytest.mark.parametrize("statement", [None, 1, b"SELECT 1", ["SELECT 1"]])
def test_record_failure_rejects_non_string_statement(statement):
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.record_failure(SERIALIZATION_FAILURE, statement)


def test_record_failure_accepts_empty_statement_without_hotspots():
    tracker = make_tracker(max_attempts=2)
    decision = tracker.record_failure(SERIALIZATION_FAILURE)
    assert decision.retry is True
    assert decision.tables == ()
    assert tracker.hotspots() == ()
    assert tracker.failures_by_statement() == {"": 1}


# --- read-only views, reset and snapshot ----------------------------------


def test_history_preserves_call_order_and_is_a_tuple():
    tracker = make_tracker(max_attempts=3)
    first = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    second = tracker.record_failure("23505", "INSERT INTO audit VALUES (1)")
    third = tracker.record_failure(DEADLOCK, SERIALIZE_SQL)
    assert tracker.history == (first, second, third)
    assert isinstance(tracker.history, tuple)


def test_failure_maps_are_copies():
    tracker = make_tracker(max_attempts=5)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    tracker.record_failure("23505", SERIALIZE_SQL)
    by_state = tracker.failures_by_sqlstate()
    by_statement = tracker.failures_by_statement()
    assert by_state == {"40001": 1, "23505": 1}
    assert by_statement == {"UPDATE accounts SET balance = balance - 10 WHERE id = 1": 2}
    by_state["40001"] = 0
    by_statement.clear()
    assert tracker.failures_by_sqlstate()["40001"] == 1
    assert tracker.failures_by_statement() != {}


def test_snapshot_is_deterministic_and_json_serialisable():
    tracker = make_tracker(max_attempts=4, base_delay_seconds=0.5)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    snapshot = tracker.snapshot()
    assert snapshot == {
        "max_attempts": 4,
        "attempts": 2,
        "retries_used": 2,
        "remaining_attempts": 2,
        "exhausted": False,
        "retryable_failures": 2,
        "failures_by_sqlstate": {"40001": 1, "40P01": 1},
        "hotspots": [
            {"table": "accounts", "retries": 1, "statements": 1},
            {"table": "ledger", "retries": 1, "statements": 1},
            {"table": "orders", "retries": 1, "statements": 1},
        ],
    }
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_reset_clears_everything():
    tracker = make_tracker(max_attempts=3, base_delay_seconds=1.0)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    tracker.record_failure(DEADLOCK, DEADLOCK_SQL)
    tracker.reset()
    assert tracker.attempts == 0
    assert tracker.retries_used == 0
    assert tracker.remaining_attempts == 3
    assert tracker.exhausted is False
    assert tracker.retryable_failures == 0
    assert tracker.history == ()
    assert tracker.failures_by_sqlstate() == {}
    assert tracker.failures_by_statement() == {}
    assert tracker.hotspots() == ()
    assert tracker.next_delay_seconds() == 1.0


def test_trackers_do_not_share_state():
    first = make_tracker(max_attempts=3)
    second = make_tracker(max_attempts=3)
    first.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert first.attempts == 1
    assert second.attempts == 0
    assert second.hotspots() == ()
    assert second.history == ()


def test_snapshot_has_fresh_hotspot_list_each_call():
    tracker = make_tracker(max_attempts=3)
    tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    first = tracker.snapshot()
    first["hotspots"].clear()
    assert len(tracker.snapshot()["hotspots"]) == 1


# --- additional scanner edge cases ----------------------------------------


def test_extract_tables_finds_nested_subquery_source():
    sql = "SELECT * FROM a WHERE id IN (SELECT id FROM c)"
    assert extract_statement_tables(sql) == ("a", "c")


def test_extract_tables_handles_unterminated_comment_and_literal():
    assert extract_statement_tables("SELECT * FROM foo /* unterminated") == ("foo",)
    assert extract_statement_tables("SELECT * FROM foo -- unterminated") == ("foo",)
    assert extract_statement_tables("SELECT * FROM foo WHERE a = 'unterminated") == ("foo",)


def test_extract_tables_handles_multiple_statements():
    assert extract_statement_tables("SELECT * FROM foo; UPDATE bar SET x = 1") == ("bar", "foo")


def test_extract_tables_ignores_keyword_inside_identifier_prefix():
    # "from" and "join" appearing only as substrings of names must not count.
    assert extract_statement_tables("SELECT from_date, join_count FROM events") == ("events",)


def test_tracker_with_default_config_permits_two_retries():
    tracker = RetryBudgetTracker()
    assert tracker.max_attempts == 3
    assert tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL).retry is True
    assert tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL).retry is True
    last = tracker.record_failure(SERIALIZATION_FAILURE, SERIALIZE_SQL)
    assert last.retry is False
    assert last.reason == "attempt_budget_exhausted"
    assert tracker.retries_used == 2
