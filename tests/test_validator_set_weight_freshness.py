from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_set_weight_freshness import (
    check_weight_freshness,
)


def v(vid, stake, last):
    return {"id": vid, "stake": stake, "last_weight_block": last}


def run(vals, **kw):
    kw.setdefault("current_block", 1000)
    kw.setdefault("max_weight_age", 100)
    return check_weight_freshness(vals, **kw)


def statuses(res):
    return {r["id"]: r["status"] for r in res["validators"]}


def test_all_fresh_ok():
    res = run([v("a", 10, 990), v("b", 10, 950)])
    assert res["status"] == "ok"
    assert res["stale"] == [] and res["approaching"] == []
    assert res["fresh_pct"] == Decimal("100.00")
    assert res["quorum_at_risk"] is False


def test_threshold_boundaries():
    res = run([v("a", 1, 921), v("b", 1, 920), v("c", 1, 901), v("d", 1, 900)])
    assert statuses(res) == {
        "a": "fresh",
        "b": "approaching",
        "c": "approaching",
        "d": "stale",
    }
    by = {r["id"]: r for r in res["validators"]}
    assert by["c"]["blocks_remaining"] == 1
    assert by["d"]["blocks_remaining"] == 0


def test_sorted_by_age_then_id():
    res = run([v("b", 1, 990), v("a", 1, 990), v("z", 1, 800)])
    assert [r["id"] for r in res["validators"]] == ["z", "a", "b"]


def test_quorum_at_risk_when_approaching_lapse():
    res = run([v("a", 50, 990), v("b", 50, 910)])
    assert res["quorum_met"] is True
    assert res["quorum_at_risk"] is True
    assert res["projected_pct"] == Decimal("50.00")
    assert res["status"] == "warning"


def test_quorum_lost_is_critical():
    res = run([v("a", 50, 990), v("b", 50, 800)])
    assert res["quorum_met"] is False
    assert res["status"] == "critical"
    assert res["stale"] == ["b"]
    assert res["fresh_pct"] == Decimal("50.00")


def test_warning_without_risk():
    res = run([v("a", 95, 990), v("b", 5, 910)])
    assert res["quorum_at_risk"] is False
    assert res["status"] == "warning"
    assert res["approaching_stake"] == Decimal(5)


def test_custom_warn_ratio_and_quorum():
    res = run([v("a", 1, 960)], warn_ratio=Decimal("0.4"))
    assert statuses(res) == {"a": "approaching"}
    res = run([v("a", 60, 990), v("b", 40, 800)], quorum_pct=Decimal("60"))
    assert res["quorum_met"] is True


def test_empty_set_is_critical():
    res = run([])
    assert res["quorum_met"] is False
    assert res["status"] == "critical"
    assert res["fresh_pct"] == Decimal("0.00")


def test_default_id_and_decimal_string_stake():
    res = run([{"stake": "2.5", "last_weight_block": 1000}])
    assert res["validators"][0]["id"] == "validator[0]"
    assert res["total_stake"] == Decimal("2.5")


def test_deterministic():
    vals = [v("a", 3, 900), v("b", 4, 950), v("c", 5, 999)]
    assert run(vals) == run(list(vals))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_weight_age": 0},
        {"warn_ratio": Decimal("0")},
        {"warn_ratio": Decimal("1.1")},
        {"quorum_pct": Decimal("0")},
        {"quorum_pct": Decimal("101")},
        {"current_block": True},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        run([v("a", 1, 990)], **kwargs)


@pytest.mark.parametrize(
    "bad",
    [
        v("a", -1, 990),
        v("a", "x", 990),
        v("a", True, 990),
        v("a", float("nan"), 990),
        v("a", 1, 1001),
        v("a", 1, "990"),
        {"id": "a", "stake": 1},
    ],
)
def test_invalid_validators(bad):
    with pytest.raises(ValueError):
        run([bad])
