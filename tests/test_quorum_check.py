from decimal import Decimal

import pytest

from subnet_upgrade_radar.quorum_check import (
    TOP_LAGGING_LIMIT,
    evaluate_upgrade_quorum,
)


def v(vid, stake, spec):
    return {"id": vid, "stake": stake, "spec_version": spec}


def test_all_ready_meets_quorum():
    res = evaluate_upgrade_quorum(
        [v("a", "10", 506), v("b", "30", 507)], target_spec_version=506
    )
    assert res["readiness_pct"] == Decimal("100.00")
    assert res["quorum_met"] is True
    assert res["top_lagging"] == []
    assert res["lagging_count"] == 0
    assert res["ready_count"] == 2


def test_partial_readiness_percentage_and_quorum_below_threshold():
    res = evaluate_upgrade_quorum(
        [v("a", "50", 506), v("b", "50", 505)], target_spec_version=506
    )
    assert res["readiness_pct"] == Decimal("50.00")
    assert res["quorum_met"] is False
    assert res["total_stake"] == Decimal("100")
    assert res["ready_stake"] == Decimal("50")


def test_quorum_boundary_is_inclusive():
    # 2/3 of stake = 66.666... % which is below 66.7 default -> not met
    res = evaluate_upgrade_quorum(
        [v("a", "2", 506), v("b", "1", 505)], target_spec_version=506
    )
    assert res["quorum_met"] is False
    # exactly 66.7 with quorum_pct=66.7
    res = evaluate_upgrade_quorum(
        [v("a", "667", 506), v("b", "333", 505)], target_spec_version=506
    )
    assert res["readiness_pct"] == Decimal("66.70")
    assert res["quorum_met"] is True


def test_custom_quorum_pct():
    res = evaluate_upgrade_quorum(
        [v("a", "60", 506), v("b", "40", 505)],
        target_spec_version=506,
        quorum_pct=Decimal("60"),
    )
    assert res["quorum_met"] is True
    assert res["quorum_pct"] == Decimal("60")


def test_empty_validators_not_met():
    res = evaluate_upgrade_quorum([], target_spec_version=506)
    assert res["readiness_pct"] == Decimal("0.00")
    assert res["quorum_met"] is False
    assert res["top_lagging"] == []
    assert res["validator_count"] == 0


def test_zero_total_stake_not_met():
    res = evaluate_upgrade_quorum(
        [v("a", "0", 506), v("b", 0, 400)], target_spec_version=506
    )
    assert res["readiness_pct"] == Decimal("0.00")
    assert res["quorum_met"] is False
    assert res["lagging_count"] == 1


def test_top_lagging_sorted_by_stake_then_id_and_limited():
    vals = [
        v("c", "5", 400),
        v("a", "9", 400),
        v("b", "9", 401),
        v("d", "1", 400),
        v("e", "7", 506),
        v("f", "3", 400),
        v("g", "2", 400),
    ]
    res = evaluate_upgrade_quorum(vals, target_spec_version=506)
    ids = [x["id"] for x in res["top_lagging"]]
    assert ids == ["a", "b", "c", "f", "g"][:TOP_LAGGING_LIMIT]
    assert len(res["top_lagging"]) == TOP_LAGGING_LIMIT
    assert res["lagging_count"] == 6


def test_top_lagging_deterministic_regardless_of_input_order():
    vals = [v("x", "4", 1), v("y", "4", 1), v("z", "8", 1)]
    r1 = evaluate_upgrade_quorum(vals, target_spec_version=2)
    r2 = evaluate_upgrade_quorum(list(reversed(vals)), target_spec_version=2)
    assert r1 == r2
    assert [x["id"] for x in r1["top_lagging"]] == ["z", "x", "y"]


def test_readiness_rounds_half_up_to_two_places():
    # 1/3 -> 33.33 ; 2/3 -> 66.67
    res = evaluate_upgrade_quorum(
        [v("a", "1", 506), v("b", "2", 505)], target_spec_version=506
    )
    assert res["readiness_pct"] == Decimal("33.33")
    assert res["quorum_met"] is False


def test_float_and_string_stakes_are_exact_decimals():
    res = evaluate_upgrade_quorum(
        [v("a", 0.1, 506), v("b", "0.2", 505)], target_spec_version=506
    )
    assert res["total_stake"] == Decimal("0.3")
    assert res["ready_stake"] == Decimal("0.1")


def test_negative_stake_rejected():
    with pytest.raises(ValueError):
        evaluate_upgrade_quorum([v("a", -1, 506)], target_spec_version=506)


def test_non_numeric_stake_rejected():
    with pytest.raises(ValueError):
        evaluate_upgrade_quorum([v("a", "abc", 506)], target_spec_version=506)


def test_bool_spec_version_rejected():
    with pytest.raises(ValueError):
        evaluate_upgrade_quorum([v("a", 1, True)], target_spec_version=506)


def test_invalid_quorum_pct_rejected():
    for bad in (Decimal("0"), Decimal("100.1"), Decimal("-5")):
        with pytest.raises(ValueError):
            evaluate_upgrade_quorum(
                [v("a", 1, 506)], target_spec_version=506, quorum_pct=bad
            )


def test_target_must_be_keyword_only():
    with pytest.raises(TypeError):
        evaluate_upgrade_quorum([v("a", 1, 506)], 506)
