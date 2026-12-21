import math

import pytest

from subnet_upgrade_radar.release_canary_gate_evaluator import (
    CanaryThresholds,
    evaluate_release_canary,
)

BASE = {"health_latency_ms": 100, "store_write_latency_ms": 20, "http_5xx_count": 2}


def cand(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


def test_promote_when_equal():
    v = evaluate_release_canary(BASE, dict(BASE))
    assert v.verdict == "promote"
    assert v.reasons == ()
    assert all(c["passed"] for c in v.checks.values())


def test_promote_at_exact_limit():
    v = evaluate_release_canary(BASE, cand(health_latency_ms=125, store_write_latency_ms=25))
    assert v.verdict == "promote"


def test_health_latency_regression():
    v = evaluate_release_canary(BASE, cand(health_latency_ms=126))
    assert v.verdict == "rollback"
    assert len(v.reasons) == 1 and "health_latency_ms" in v.reasons[0]


def test_store_latency_regression():
    v = evaluate_release_canary(BASE, cand(store_write_latency_ms=26))
    assert v.verdict == "rollback"
    assert "store_write_latency_ms" in v.reasons[0]


def test_5xx_increase_rolls_back_and_allowance():
    assert evaluate_release_canary(BASE, cand(http_5xx_count=3)).verdict == "rollback"
    th = CanaryThresholds(max_5xx_increase=1)
    assert evaluate_release_canary(BASE, cand(http_5xx_count=3), th).verdict == "promote"
    assert evaluate_release_canary(BASE, cand(http_5xx_count=4), th).verdict == "rollback"


def test_5xx_decrease_ok():
    assert evaluate_release_canary(BASE, cand(http_5xx_count=0)).verdict == "promote"


def test_zero_baseline_latency():
    b = {"health_latency_ms": 0, "store_write_latency_ms": 0, "http_5xx_count": 0}
    assert evaluate_release_canary(b, dict(b)).verdict == "promote"
    v = evaluate_release_canary(b, dict(b, health_latency_ms=1))
    assert v.verdict == "rollback"
    assert "unbounded" in v.reasons[0]


def test_multiple_reasons_sorted_and_deterministic():
    c = cand(health_latency_ms=500, store_write_latency_ms=500, http_5xx_count=9)
    a = evaluate_release_canary(BASE, c)
    b = evaluate_release_canary(BASE, c)
    assert a == b
    assert len(a.reasons) == 3
    assert list(a.reasons) == sorted(a.reasons)


@pytest.mark.parametrize(
    "bad",
    [None, [], "x", {}, cand(health_latency_ms=-1), cand(health_latency_ms=math.nan),
     cand(store_write_latency_ms=math.inf), cand(http_5xx_count=True),
     cand(http_5xx_count="3")],
)
def test_invalid_candidate_fails_closed(bad):
    v = evaluate_release_canary(BASE, bad)
    assert v.verdict == "rollback"
    assert v.reasons and all(r.startswith("invalid_input") for r in v.reasons)


def test_invalid_baseline_fails_closed():
    v = evaluate_release_canary({"health_latency_ms": 1}, dict(BASE))
    assert v.verdict == "rollback"
    assert len(v.reasons) == 2


@pytest.mark.parametrize(
    "th",
    [
        CanaryThresholds(max_health_latency_ratio=0),
        CanaryThresholds(max_store_write_latency_ratio=math.nan),
        CanaryThresholds(max_5xx_increase=-1),
        CanaryThresholds(max_5xx_increase=True),
        "nope",
    ],
)
def test_invalid_thresholds_fail_closed(th):
    assert evaluate_release_canary(BASE, dict(BASE), th).verdict == "rollback"


def test_to_dict():
    d = evaluate_release_canary(BASE, dict(BASE)).to_dict()
    assert d["verdict"] == "promote"
    assert d["reasons"] == []
    assert set(d["checks"]) == set(BASE)
