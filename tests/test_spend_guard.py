import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.spend_guard import (
    MultiSubnetGuard,
    RefusalReason,
    SpendDecision,
    SpendLedger,
    SpendPolicy,
    SpendTotals,
)


def make_policy(**overrides):
    params = dict(
        max_workflow_usd=100,
        max_workflow_alpha=10,
        max_subnet_usd=150,
        max_subnet_alpha=20,
        max_consecutive_errors=3,
        idempotency_cache_size=4,
    )
    params.update(overrides)
    return SpendPolicy(**params)


def make_guard(**overrides):
    return MultiSubnetGuard(make_policy(**overrides))


# --- SpendPolicy -----------------------------------------------------------


def test_policy_normalises_amounts_to_decimal():
    policy = make_policy(max_workflow_usd="12.50", max_subnet_alpha=0.1)
    assert policy.max_workflow_usd == Decimal("12.50")
    assert policy.max_subnet_alpha == Decimal("0.1")
    assert isinstance(policy.max_workflow_alpha, Decimal)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_workflow_usd", -1),
        ("max_workflow_alpha", float("nan")),
        ("max_subnet_usd", float("inf")),
        ("max_subnet_alpha", "abc"),
        ("max_subnet_alpha", ""),
        ("max_workflow_usd", None),
        ("max_workflow_usd", True),
        ("max_consecutive_errors", 0),
        ("max_consecutive_errors", 1.5),
        ("max_consecutive_errors", True),
        ("idempotency_cache_size", 0),
        ("idempotency_cache_size", "8"),
    ],
)
def test_policy_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        make_policy(**{field: value})


def test_policy_is_immutable():
    policy = make_policy()
    with pytest.raises(AttributeError):
        policy.max_workflow_usd = Decimal(1)


def test_guard_requires_policy_instance():
    with pytest.raises(TypeError):
        MultiSubnetGuard({"max_workflow_usd": 1})


# --- SpendLedger -----------------------------------------------------------


def test_ledger_starts_empty_and_accumulates():
    ledger = SpendLedger()
    assert ledger.workflow_totals("wf") == SpendTotals()
    assert ledger.subnet_totals(1) == SpendTotals()
    ledger.record("wf", 1, usd="1.10", alpha=2)
    ledger.record("wf", 2, usd="2.20")
    ledger.record("other", 1, alpha="0.5")
    assert ledger.workflow_totals("wf") == SpendTotals(Decimal("3.30"), Decimal("2"))
    assert ledger.subnet_totals(1) == SpendTotals(Decimal("1.10"), Decimal("2.5"))
    assert ledger.subnet_totals(2) == SpendTotals(Decimal("2.20"), Decimal("0"))


def test_ledger_float_amounts_are_exact():
    ledger = SpendLedger()
    for _ in range(3):
        ledger.record("wf", 0, usd=0.1)
    assert ledger.workflow_totals("wf").usd == Decimal("0.3")


@pytest.mark.parametrize(
    "workflow_id,netuid,usd,alpha",
    [
        ("", 1, 1, 0),
        ("  ", 1, 1, 0),
        (None, 1, 1, 0),
        ("wf", -1, 1, 0),
        ("wf", "1", 1, 0),
        ("wf", True, 1, 0),
        ("wf", 1, -1, 0),
        ("wf", 1, 0, "nope"),
        ("wf", 1, [1], 0),
    ],
)
def test_ledger_rejects_malformed_records_without_mutation(workflow_id, netuid, usd, alpha):
    ledger = SpendLedger()
    with pytest.raises(ValueError):
        ledger.record(workflow_id, netuid, usd, alpha)
    assert ledger.snapshot() == {"workflows": {}, "subnets": {}}


def test_ledger_snapshot_is_sorted_and_serialisable():
    ledger = SpendLedger()
    ledger.record("b", 10, usd=1)
    ledger.record("a", 2, alpha=1)
    snap = ledger.snapshot()
    assert list(snap["workflows"]) == ["a", "b"]
    assert list(snap["subnets"]) == ["2", "10"]
    json.dumps(snap)


# --- authorize: happy path and ceilings ------------------------------------


def test_authorize_allows_and_records_spend():
    guard = make_guard()
    decision = guard.authorize("wf", 1, usd=40, alpha=2, idempotency_key="k1")
    assert decision == SpendDecision(True, None, "allowed", "wf", 1)
    assert guard.ledger.workflow_totals("wf") == SpendTotals(Decimal(40), Decimal(2))
    assert guard.ledger.subnet_totals(1) == SpendTotals(Decimal(40), Decimal(2))


def test_ceilings_are_inclusive():
    guard = make_guard()
    assert guard.authorize("wf", 1, usd=100, alpha=10, idempotency_key="k1").allowed
    decision = guard.authorize("wf", 1, usd="0.01", idempotency_key="k2")
    assert decision.reason is RefusalReason.WORKFLOW_USD_CEILING


def test_zero_spend_is_allowed_even_at_ceiling():
    guard = make_guard()
    assert guard.authorize("wf", 1, usd=100, idempotency_key="k1").allowed
    assert guard.authorize("wf", 1, idempotency_key="k2").allowed


def test_workflow_alpha_ceiling():
    guard = make_guard()
    decision = guard.authorize("wf", 1, alpha="10.5", idempotency_key="k1")
    assert not decision.allowed
    assert decision.reason is RefusalReason.WORKFLOW_ALPHA_CEILING


def test_workflow_ceiling_spans_subnets():
    guard = make_guard()
    assert guard.authorize("wf", 1, usd=60, idempotency_key="k1").allowed
    decision = guard.authorize("wf", 2, usd=60, idempotency_key="k2")
    assert decision.reason is RefusalReason.WORKFLOW_USD_CEILING
    assert guard.ledger.subnet_totals(2) == SpendTotals()


def test_subnet_usd_ceiling_spans_workflows():
    guard = make_guard()
    assert guard.authorize("a", 7, usd=100, idempotency_key="k1").allowed
    decision = guard.authorize("b", 7, usd=51, idempotency_key="k2")
    assert decision.reason is RefusalReason.SUBNET_USD_CEILING
    assert decision.detail == "subnet USD total 151 would exceed ceiling 150"
    assert guard.authorize("b", 7, usd=50, idempotency_key="k3").allowed


def test_subnet_alpha_ceiling_spans_workflows():
    guard = make_guard()
    assert guard.authorize("a", 7, alpha=10, idempotency_key="k1").allowed
    assert guard.authorize("b", 7, alpha=10, idempotency_key="k2").allowed
    decision = guard.authorize("c", 7, alpha=1, idempotency_key="k3")
    assert decision.reason is RefusalReason.SUBNET_ALPHA_CEILING


def test_zero_ceiling_blocks_any_positive_spend():
    guard = make_guard(max_subnet_alpha=0)
    assert guard.authorize("wf", 1, usd=1, idempotency_key="k1").allowed
    decision = guard.authorize("wf", 1, alpha="0.000001", idempotency_key="k2")
    assert decision.reason is RefusalReason.SUBNET_ALPHA_CEILING


def test_refused_spend_is_not_recorded():
    guard = make_guard()
    guard.authorize("wf", 1, usd=101, idempotency_key="k1")
    assert guard.ledger.workflow_totals("wf") == SpendTotals()
    assert guard.ledger.subnet_totals(1) == SpendTotals()


# --- authorize: malformed input --------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(workflow_id="", netuid=1, usd=1, idempotency_key="k"),
        dict(workflow_id=42, netuid=1, usd=1, idempotency_key="k"),
        dict(workflow_id="wf", netuid=None, usd=1, idempotency_key="k"),
        dict(workflow_id="wf", netuid=-3, usd=1, idempotency_key="k"),
        dict(workflow_id="wf", netuid=1, usd=-5, idempotency_key="k"),
        dict(workflow_id="wf", netuid=1, usd=float("nan"), idempotency_key="k"),
        dict(workflow_id="wf", netuid=1, alpha="Infinity", idempotency_key="k"),
        dict(workflow_id="wf", netuid=1, alpha={}, idempotency_key="k"),
        dict(workflow_id="wf", netuid=1, usd=1, idempotency_key=""),
        dict(workflow_id="wf", netuid=1, usd=1, idempotency_key=None),
    ],
)
def test_malformed_requests_are_refused_not_raised(kwargs):
    guard = make_guard()
    decision = guard.authorize(**kwargs)
    assert not decision.allowed
    assert decision.reason is RefusalReason.INVALID_REQUEST
    assert guard.ledger.snapshot() == {"workflows": {}, "subnets": {}}


def test_identifiers_are_stripped():
    guard = make_guard()
    decision = guard.authorize("  wf  ", 1, usd=1, idempotency_key=" k ")
    assert decision.workflow_id == "wf"
    assert guard.authorize("wf", 1, usd=1, idempotency_key="k").reason is RefusalReason.DUPLICATE_REQUEST


# --- idempotency -----------------------------------------------------------


def test_duplicate_key_is_refused_and_not_charged_twice():
    guard = make_guard()
    assert guard.authorize("wf", 1, usd=10, idempotency_key="pay-1").allowed
    decision = guard.authorize("wf", 1, usd=10, idempotency_key="pay-1")
    assert decision.reason is RefusalReason.DUPLICATE_REQUEST
    assert guard.ledger.workflow_totals("wf").usd == Decimal(10)


def test_refused_request_does_not_consume_key():
    guard = make_guard()
    assert guard.authorize("wf", 1, usd=500, idempotency_key="k").reason is RefusalReason.WORKFLOW_USD_CEILING
    assert guard.authorize("wf", 1, usd=5, idempotency_key="k").allowed


def test_idempotency_cache_evicts_least_recently_used():
    guard = make_guard(idempotency_cache_size=2)
    assert guard.authorize("wf", 1, idempotency_key="a").allowed
    assert guard.authorize("wf", 1, idempotency_key="b").allowed
    # Touching "a" makes "b" the least recently used entry.
    assert guard.authorize("wf", 1, idempotency_key="a").reason is RefusalReason.DUPLICATE_REQUEST
    assert guard.authorize("wf", 1, idempotency_key="c").allowed
    assert guard.authorize("wf", 1, idempotency_key="a").reason is RefusalReason.DUPLICATE_REQUEST
    assert guard.authorize("wf", 1, idempotency_key="b").allowed
    assert guard.snapshot()["idempotency_keys_cached"] == 2


def test_idempotency_keys_never_leak():
    guard = make_guard()
    secret = "sk-live-super-secret"
    guard.authorize("wf", 1, usd=1, idempotency_key=secret)
    dup = guard.authorize("wf", 1, usd=1, idempotency_key=secret)
    assert secret not in json.dumps(dup.to_dict())
    assert secret not in json.dumps(guard.snapshot())
    assert secret not in repr(dup)


# --- circuit breaker -------------------------------------------------------


def test_breaker_trips_after_consecutive_errors():
    guard = make_guard(max_consecutive_errors=2)
    assert guard.record_error(5) == 1
    assert not guard.is_circuit_open(5)
    assert guard.record_error(5) == 2
    assert guard.is_circuit_open(5)
    decision = guard.authorize("wf", 5, usd=1, idempotency_key="k")
    assert decision.reason is RefusalReason.CIRCUIT_OPEN
    assert decision.detail == "subnet 5 circuit open after 2 consecutive errors"
    assert guard.authorize("wf", 6, usd=1, idempotency_key="k").allowed


def test_success_resets_streak_before_trip():
    guard = make_guard(max_consecutive_errors=2)
    guard.record_error(5)
    guard.record_success(5)
    guard.record_error(5)
    assert not guard.is_circuit_open(5)
    assert guard.consecutive_errors(5) == 1


def test_open_breaker_requires_manual_reset():
    guard = make_guard(max_consecutive_errors=1)
    guard.record_error(5)
    guard.record_success(5)
    assert guard.is_circuit_open(5)
    guard.reset_breaker(5)
    assert not guard.is_circuit_open(5)
    assert guard.authorize("wf", 5, usd=1, idempotency_key="k").allowed


def test_breaker_takes_precedence_over_ceilings():
    guard = make_guard(max_consecutive_errors=1)
    guard.record_error(1)
    decision = guard.authorize("wf", 1, usd=10_000, idempotency_key="k")
    assert decision.reason is RefusalReason.CIRCUIT_OPEN


@pytest.mark.parametrize("bad", [-1, "1", None, True, 1.0, [1]])
def test_breaker_methods_reject_bad_netuid(bad):
    guard = make_guard()
    methods = (
        guard.record_error,
        guard.record_success,
        guard.reset_breaker,
        guard.consecutive_errors,
        guard.is_circuit_open,
    )
    for method in methods:
        with pytest.raises(ValueError):
            method(bad)


def test_unknown_subnet_has_closed_breaker():
    guard = make_guard()
    assert guard.consecutive_errors(99) == 0
    assert not guard.is_circuit_open(99)


# --- determinism -----------------------------------------------------------


def _run_scenario():
    guard = make_guard()
    decisions = [
        guard.authorize("wf-b", 3, usd="25.5", alpha=1, idempotency_key="1"),
        guard.authorize("wf-a", 1, usd=80, idempotency_key="2"),
        guard.authorize("wf-a", 1, usd=30, idempotency_key="3"),
        guard.authorize("wf-a", 1, usd=1, idempotency_key="2"),
        guard.authorize("", 1, usd=1, idempotency_key="4"),
    ]
    guard.record_error(3)
    guard.record_error(3)
    guard.record_error(3)
    guard.record_error(1)
    decisions.append(guard.authorize("wf-b", 3, usd=1, idempotency_key="5"))
    return [d.to_dict() for d in decisions], guard.snapshot()


def test_identical_inputs_produce_identical_outputs():
    first = _run_scenario()
    assert first == _run_scenario()
    decisions, snapshot = first
    assert [d["reason"] for d in decisions] == [
        None,
        None,
        "workflow_usd_ceiling",
        "duplicate_request",
        "invalid_request",
        "circuit_open",
    ]
    assert snapshot == {
        "ledger": {
            "workflows": {
                "wf-a": {"usd": "80", "alpha": "0"},
                "wf-b": {"usd": "25.5", "alpha": "1"},
            },
            "subnets": {
                "1": {"usd": "80", "alpha": "0"},
                "3": {"usd": "25.5", "alpha": "1"},
            },
        },
        "consecutive_errors": {"1": 1, "3": 3},
        "open_circuits": [3],
        "idempotency_keys_cached": 2,
    }
    json.dumps(snapshot)


def test_shared_ledger_is_respected():
    ledger = SpendLedger()
    ledger.record("wf", 1, usd=95)
    guard = MultiSubnetGuard(make_policy(), ledger)
    assert guard.authorize("wf", 1, usd=6, idempotency_key="k").reason is RefusalReason.WORKFLOW_USD_CEILING
    assert guard.ledger is ledger
