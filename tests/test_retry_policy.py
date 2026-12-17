from datetime import datetime, timezone

import pytest

from subnet_upgrade_radar.retry_policy import (
    RetryDecision,
    RetryPolicy,
    compute_backoff_seconds,
    parse_retry_after,
    should_retry_status,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# --- RetryPolicy -----------------------------------------------------------


def test_default_policy_is_valid_and_frozen():
    policy = RetryPolicy()
    assert policy.max_attempts == 5
    with pytest.raises(AttributeError):
        policy.max_attempts = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_attempts": 0}, ValueError),
        ({"max_attempts": 2.5}, TypeError),
        ({"max_attempts": True}, TypeError),
        ({"base_delay_seconds": -1}, ValueError),
        ({"base_delay_seconds": float("nan")}, ValueError),
        ({"max_delay_seconds": float("inf")}, ValueError),
        ({"base_delay_seconds": "1"}, TypeError),
        ({"base_delay_seconds": 10, "max_delay_seconds": 5}, ValueError),
        ({"multiplier": 0.5}, ValueError),
        ({"jitter": 1.5}, ValueError),
        ({"jitter": -0.1}, ValueError),
    ],
)
def test_policy_rejects_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        RetryPolicy(**kwargs)


# --- compute_backoff_seconds -----------------------------------------------


def test_backoff_grows_exponentially_without_seed():
    policy = RetryPolicy(base_delay_seconds=0.5, multiplier=2.0, max_delay_seconds=30.0)
    delays = [compute_backoff_seconds(n, policy) for n in range(1, 6)]
    assert delays == [0.5, 1.0, 2.0, 4.0, 8.0]
    assert all(isinstance(d, float) for d in delays)


def test_backoff_is_capped_at_max_delay():
    policy = RetryPolicy(base_delay_seconds=1.0, multiplier=3.0, max_delay_seconds=10.0)
    assert compute_backoff_seconds(10, policy) == 10.0


def test_backoff_handles_huge_attempt_without_overflow():
    policy = RetryPolicy(max_delay_seconds=60.0, jitter=0.5)
    assert compute_backoff_seconds(10**6, policy) == 60.0
    assert 0.0 <= compute_backoff_seconds(10**6, policy, seed=7) <= 60.0


def test_constant_backoff_with_multiplier_one():
    policy = RetryPolicy(base_delay_seconds=2.0, multiplier=1.0)
    assert {compute_backoff_seconds(n, policy) for n in range(1, 10)} == {2.0}


def test_zero_base_delay_yields_zero():
    policy = RetryPolicy(base_delay_seconds=0.0)
    assert compute_backoff_seconds(3, policy, seed=1) == 0.0


def test_seeded_jitter_is_deterministic_and_bounded():
    policy = RetryPolicy(base_delay_seconds=1.0, multiplier=2.0, max_delay_seconds=100.0, jitter=0.25)
    first = [compute_backoff_seconds(n, policy, seed=42) for n in range(1, 6)]
    second = [compute_backoff_seconds(n, policy, seed=42) for n in range(1, 6)]
    assert first == second
    for n, delay in enumerate(first, start=1):
        nominal = 2.0 ** (n - 1)
        assert nominal * 0.75 <= delay <= nominal * 1.25


def test_different_seeds_produce_different_jitter():
    policy = RetryPolicy(base_delay_seconds=1.0, jitter=0.5)
    assert compute_backoff_seconds(2, policy, seed=1) != compute_backoff_seconds(2, policy, seed=2)


def test_jitter_never_exceeds_max_delay():
    policy = RetryPolicy(base_delay_seconds=1.0, max_delay_seconds=4.0, jitter=1.0)
    for seed in range(200):
        assert 0.0 <= compute_backoff_seconds(5, policy, seed=seed) <= 4.0


def test_zero_jitter_ignores_seed():
    policy = RetryPolicy(jitter=0.0)
    assert compute_backoff_seconds(3, policy, seed=99) == compute_backoff_seconds(3, policy)


@pytest.mark.parametrize("attempt, error", [(0, ValueError), (-1, ValueError), (1.0, TypeError), (True, TypeError), ("1", TypeError)])
def test_backoff_rejects_invalid_attempt(attempt, error):
    with pytest.raises(error):
        compute_backoff_seconds(attempt, RetryPolicy())


def test_backoff_rejects_invalid_policy_and_seed():
    with pytest.raises(TypeError):
        compute_backoff_seconds(1, {"base_delay_seconds": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_backoff_seconds(1, RetryPolicy(), seed="abc")  # type: ignore[arg-type]


# --- parse_retry_after -----------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ("120", 120.0),
        (" 0 ", 0.0),
        (30, 30.0),
        (1.5, 1.5),
        ("Thu, 01 Jan 2026 12:00:30 GMT", 30.0),
        ("Thu, 01 Jan 2026 11:59:00 GMT", 0.0),
        (None, None),
        ("", None),
        ("   ", None),
        ("-5", None),
        ("1.5", None),
        ("soon", None),
        ("²", None),
        ("9" * 400, None),
        (-3, None),
        (float("nan"), None),
        (True, None),
        (["5"], None),
    ],
)
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value, now=NOW) == expected


def test_parse_retry_after_accepts_naive_now():
    naive = datetime(2026, 1, 1, 12, 0, 0)
    assert parse_retry_after("Thu, 01 Jan 2026 12:01:00 GMT", now=naive) == 60.0


# --- should_retry_status ---------------------------------------------------


def test_429_is_retried_with_retry_after_seconds():
    decision = should_retry_status(429, "POST", False, retry_after="7")
    assert decision == RetryDecision(retry=True, reason="rate_limited", delay_seconds=7.0)


def test_429_with_http_date_retry_after():
    decision = should_retry_status(429, "GET", False, retry_after="Thu, 01 Jan 2026 12:00:10 GMT", now=NOW)
    assert decision.retry and decision.delay_seconds == 10.0


def test_429_with_missing_or_malformed_retry_after_falls_back_to_none():
    assert should_retry_status(429, "GET", False).delay_seconds is None
    bad = should_retry_status(429, "GET", False, retry_after="secret-token-abc")
    assert bad.retry is True and bad.delay_seconds is None
    assert "secret-token-abc" not in repr(bad)


@pytest.mark.parametrize("status", [502, 503, 504])
@pytest.mark.parametrize("method", ["GET", "head", " put ", "DELETE", "OPTIONS"])
def test_transient_errors_retried_for_idempotent_methods(status, method):
    decision = should_retry_status(status, method, False)
    assert decision.retry is True
    assert decision.reason == "transient_server_error"


@pytest.mark.parametrize("status", [502, 503, 504])
def test_transient_errors_on_post_require_idempotency_key(status):
    assert should_retry_status(status, "POST", False) == RetryDecision(False, "unsafe_to_replay")
    assert should_retry_status(status, "POST", True).retry is True
    assert should_retry_status(status, "PATCH", True).retry is True


def test_503_honours_retry_after_but_502_does_not():
    assert should_retry_status(503, "GET", False, retry_after="4").delay_seconds == 4.0
    assert should_retry_status(502, "GET", False, retry_after="4").delay_seconds is None


@pytest.mark.parametrize("method", ["", None, 123, "   "])
def test_malformed_method_is_treated_as_unsafe(method):
    assert should_retry_status(503, method, False).retry is False  # type: ignore[arg-type]
    assert should_retry_status(503, method, True).retry is True  # type: ignore[arg-type]


def test_truthy_non_bool_idempotency_key_is_not_trusted():
    assert should_retry_status(502, "POST", "yes").retry is False  # type: ignore[arg-type]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 405, 409, 410, 422, 499])
def test_non_retryable_client_errors(status):
    decision = should_retry_status(status, "GET", True, retry_after="5")
    assert decision == RetryDecision(False, "non_retryable_client_error")


@pytest.mark.parametrize("status", [500, 501, 505, 599])
def test_other_server_errors_not_retried(status):
    assert should_retry_status(status, "GET", True) == RetryDecision(False, "non_retryable_server_error")


@pytest.mark.parametrize("status", [100, 200, 204, 301, 399])
def test_non_error_statuses_not_retried(status):
    assert should_retry_status(status, "GET", False) == RetryDecision(False, "not_an_error")


@pytest.mark.parametrize("status", [0, 99, 600, -429, "429", 429.0, None, True])
def test_invalid_status_codes_handled_cleanly(status):
    assert should_retry_status(status, "GET", False) == RetryDecision(False, "invalid_status")  # type: ignore[arg-type]


def test_should_retry_status_is_deterministic():
    calls = [should_retry_status(s, "POST", k, retry_after="3") for s in (429, 503, 404) for k in (True, False)]
    assert calls == [should_retry_status(s, "POST", k, retry_after="3") for s in (429, 503, 404) for k in (True, False)]
