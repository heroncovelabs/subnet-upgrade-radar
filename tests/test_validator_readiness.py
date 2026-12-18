from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_readiness import (
    STATUS_AMBER,
    STATUS_GREEN,
    STATUS_RED,
    TOP_BLOCKING_LIMIT,
    score_validator_readiness,
)


def v(hotkey, stake, spec):
    return {"hotkey": hotkey, "stake": stake, "spec_version": spec}


def test_all_ready_is_green():
    res = score_validator_readiness(
        [v("a", "10", 506), v("b", "30", 507)], target_spec=506
    )
    assert res["status"] == STATUS_GREEN
    assert res["ready_stake_pct"] == Decimal("100.00")
    assert res["total_stake"] == Decimal("40")
    assert res["ready_stake"] == Decimal("40")
    assert res["blocking_stake"] == Decimal("0")
    assert res["ready_count"] == 2
    assert res["blocking_count"] == 0
    assert res["top_blocking"] == []


def test_partial_readiness_is_amber_with_blockers():
    res = score_validator_readiness(
        [v("a", "60", 506), v("b", "25", 505), v("c", "15", 504)], target_spec=506
    )
    assert res["status"] == STATUS_AMBER
    assert res["ready_stake_pct"] == Decimal("60.00")
    assert res["blocking_stake"] == Decimal("40")
    assert res["validator_count"] == 3
    assert res["blocking_count"] == 2
    assert res["top_blocking"] == [
        {"hotkey": "b", "stake": Decimal("25"), "spec_version": 505, "stake_pct": Decimal("25.00")},
        {"hotkey": "c", "stake": Decimal("15"), "spec_version": 504, "stake_pct": Decimal("15.00")},
    ]


def test_low_readiness_is_red():
    res = score_validator_readiness(
        [v("a", "30", 506), v("b", "70", 505)], target_spec=506
    )
    assert res["status"] == STATUS_RED
    assert res["ready_stake_pct"] == Decimal("30.00")


def test_green_threshold_is_inclusive():
    res = score_validator_readiness(
        [v("a", "75", 506), v("b", "25", 505)], target_spec=506
    )
    assert res["status"] == STATUS_GREEN


def test_amber_floor_is_half_of_threshold_and_inclusive():
    at_floor = score_validator_readiness(
        [v("a", "375", 506), v("b", "625", 505)], target_spec=506
    )
    assert at_floor["status"] == STATUS_AMBER
    below_floor = score_validator_readiness(
        [v("a", "374", 506), v("b", "626", 505)], target_spec=506
    )
    assert below_floor["status"] == STATUS_RED


def test_status_uses_exact_percentage_not_rounded():
    # 2/3 = 66.666...% rounds to 66.67 but must stay below a 66.67 threshold.
    res = score_validator_readiness(
        [v("a", "2", 506), v("b", "1", 505)],
        target_spec=506,
        min_stake_pct=Decimal("66.67"),
    )
    assert res["ready_stake_pct"] == Decimal("66.67")
    assert res["status"] == STATUS_AMBER


def test_custom_min_stake_pct():
    res = score_validator_readiness(
        [v("a", "60", 506), v("b", "40", 505)],
        target_spec=506,
        min_stake_pct=Decimal("60"),
    )
    assert res["status"] == STATUS_GREEN
    assert res["min_stake_pct"] == Decimal("60")


def test_empty_validators_are_red():
    res = score_validator_readiness([], target_spec=506)
    assert res["status"] == STATUS_RED
    assert res["ready_stake_pct"] == Decimal("0.00")
    assert res["total_stake"] == Decimal("0")
    assert res["validator_count"] == 0
    assert res["top_blocking"] == []


def test_zero_total_stake_is_red():
    res = score_validator_readiness(
        [v("a", "0", 506), v("b", 0, 505)], target_spec=506
    )
    assert res["status"] == STATUS_RED
    assert res["ready_stake_pct"] == Decimal("0.00")
    assert res["top_blocking"][0]["stake_pct"] == Decimal("0.00")


def test_top_blocking_is_limited_and_deterministically_ordered():
    validators = [v(f"hk{i}", "10", 505) for i in range(8)]
    validators += [v("big", "50", 500), v("ready", "1", 506)]
    res = score_validator_readiness(list(reversed(validators)), target_spec=506)
    assert len(res["top_blocking"]) == TOP_BLOCKING_LIMIT
    assert [b["hotkey"] for b in res["top_blocking"]] == [
        "big", "hk0", "hk1", "hk2", "hk3",
    ]
    assert res["blocking_count"] == 9


def test_result_is_independent_of_input_order():
    validators = [v("a", "5", 505), v("b", "7", 506), v("c", "5", 504)]
    assert score_validator_readiness(
        validators, target_spec=506
    ) == score_validator_readiness(list(reversed(validators)), target_spec=506)


def test_accepts_int_float_and_decimal_stakes_and_generators():
    res = score_validator_readiness(
        (x for x in [v("a", 1, 506), v("b", 0.5, 506), v("c", Decimal("1.5"), 505)]),
        target_spec=506,
    )
    assert res["total_stake"] == Decimal("3.0")
    assert res["ready_stake_pct"] == Decimal("50.00")


def test_hotkeys_are_stripped():
    res = score_validator_readiness([v("  hk  ", "1", 505)], target_spec=506)
    assert res["top_blocking"][0]["hotkey"] == "hk"


@pytest.mark.parametrize(
    "validator",
    [
        v("a", "-1", 506),
        v("a", "abc", 506),
        v("a", "NaN", 506),
        v("a", "Infinity", 506),
        v("a", True, 506),
        v("a", None, 506),
        v("a", "1", "506"),
        v("a", "1", True),
        v("a", "1", -1),
        v("", "1", 506),
        v(None, "1", 506),
        {"stake": "1", "spec_version": 506},
        "not-a-mapping",
    ],
)
def test_malformed_validators_raise(validator):
    with pytest.raises(ValueError):
        score_validator_readiness([validator], target_spec=506)


def test_duplicate_hotkeys_raise():
    with pytest.raises(ValueError, match="duplicate"):
        score_validator_readiness(
            [v("a", "1", 506), v(" a", "2", 505)], target_spec=506
        )


@pytest.mark.parametrize("pct", [Decimal("0"), Decimal("-5"), Decimal("100.01"), "x", True])
def test_invalid_min_stake_pct_raises(pct):
    with pytest.raises(ValueError):
        score_validator_readiness([v("a", "1", 506)], target_spec=506, min_stake_pct=pct)


@pytest.mark.parametrize("target", [-1, "506", 506.0, True, None])
def test_invalid_target_spec_raises(target):
    with pytest.raises(ValueError):
        score_validator_readiness([v("a", "1", 506)], target_spec=target)


def test_min_stake_pct_of_100_requires_full_readiness():
    res = score_validator_readiness(
        [v("a", "999", 506), v("b", "1", 505)],
        target_spec=506,
        min_stake_pct=Decimal("100"),
    )
    assert res["status"] == STATUS_AMBER
    assert res["ready_stake_pct"] == Decimal("99.90")
