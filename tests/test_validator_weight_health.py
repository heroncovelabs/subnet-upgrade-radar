import json

import pytest

from subnet_upgrade_radar.validator_weight_health import (
    DEFAULT_STALE_AFTER_BLOCKS,
    DEFAULT_TOP_N,
    DISCLAIMER,
    SCHEMA,
    analyze_validator_weight_health,
)


def _metagraph(validators, block=10_000):
    return {
        "block": block,
        "validators": [
            {"uid": uid, "hotkey": f"5Hk{uid}", "stake": stake, "last_update": last_update}
            for uid, stake, last_update in validators
        ],
    }


HEALTHY = _metagraph([(1, 500.0, 9_900), (2, 300.0, 9_950), (3, 200.0, 9_990)])
SAME_WEIGHTS = {1: {10: 1, 11: 1}, 2: {10: 1, 11: 1}, 3: {10: 1, 11: 1}}


def _row(report, uid):
    [row] = [r for r in report["validators"] if r["uid"] == uid]
    return row


def test_identical_weights_are_fully_aligned():
    report = analyze_validator_weight_health(HEALTHY, SAME_WEIGHTS)
    assert report["schema"] == SCHEMA
    assert report["block"] == 10_000
    assert [r["uid"] for r in report["validators"]] == [1, 2, 3]
    assert all(r["alignment_ratio"] == 1.0 and r["aligned"] for r in report["validators"])
    assert report["stake_weighted_alignment_pct"] == 100.0
    assert report["aligned_stake_pct"] == 100.0
    assert report["total_stake"] == 1000.0
    assert report["aligned_stake"] == 1000.0
    assert report["diverged_validators"] == []
    assert report["burn_only_validators"] == []
    assert report["stale_validators"] == []
    assert report["yuma_majority"] is True


def test_row_fields():
    report = analyze_validator_weight_health(HEALTHY, SAME_WEIGHTS)
    assert _row(report, 2) == {
        "uid": 2,
        "hotkey": "5Hk2",
        "stake": 300.0,
        "alignment_ratio": 1.0,
        "aligned": True,
        "burn_only": False,
        "stale": False,
        "last_update": 9_950,
        "blocks_since_update": 50,
        "reasons": [],
    }


def test_weights_are_normalized_per_validator():
    weights = {1: {10: 65535, 11: 65535}, 2: {10: 0.5, 11: 0.5}, 3: {10: 3, 11: 3}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    assert report["stake_weighted_alignment_pct"] == 100.0


def test_divergent_validator_has_partial_alignment():
    weights = {1: {10: 1}, 2: {10: 1}, 3: {11: 1}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    # consensus: 10 -> 0.8, 11 -> 0.2
    assert _row(report, 1)["alignment_ratio"] == 0.8
    assert _row(report, 3)["alignment_ratio"] == 0.2
    assert _row(report, 3)["reasons"] == ["low_alignment"]
    assert report["diverged_validators"] == [3]
    assert report["stake_weighted_alignment_pct"] == 68.0
    assert report["aligned_stake_pct"] == 80.0
    assert report["yuma_majority"] is True


def test_burn_only_validator_is_flagged_and_excluded_from_consensus():
    weights = {1: {0: 65535}, 2: {10: 1}, 3: {10: 1}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    burner = _row(report, 1)
    assert burner["burn_only"] is True
    assert burner["aligned"] is False
    assert burner["alignment_ratio"] == 0.0
    assert burner["reasons"] == ["burn_only"]
    assert _row(report, 2)["alignment_ratio"] == 1.0
    assert report["burn_only_validators"] == [1]
    assert report["diverged_validators"] == [1]
    assert report["aligned_stake_pct"] == 50.0
    assert report["yuma_majority"] is True


def test_partial_burn_is_not_burn_only():
    weights = {1: {0: 1, 10: 1}, 2: {0: 1, 10: 1}, 3: {0: 1, 10: 1}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    assert report["burn_only_validators"] == []
    assert report["yuma_majority"] is True


def test_zero_weights_on_other_uids_still_count_as_burn_only():
    weights = {1: {0: 1, 10: 0}, 2: {10: 1}, 3: {10: 1}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    assert _row(report, 1)["burn_only"] is True


def test_all_burn_only_has_no_majority():
    weights = {1: {0: 1}, 2: {0: 1}, 3: {0: 1}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    assert report["burn_only_validators"] == [1, 2, 3]
    assert report["stake_weighted_alignment_pct"] == 0.0
    assert report["aligned_stake_pct"] == 0.0
    assert report["yuma_majority"] is False


def test_stale_validator_uses_default_threshold():
    block = 10_000
    metagraph = _metagraph(
        [(1, 500.0, block - DEFAULT_STALE_AFTER_BLOCKS - 1), (2, 300.0, block), (3, 200.0, block)],
        block=block,
    )
    report = analyze_validator_weight_health(metagraph, SAME_WEIGHTS)
    stale = _row(report, 1)
    assert stale["stale"] is True
    assert stale["blocks_since_update"] == DEFAULT_STALE_AFTER_BLOCKS + 1
    assert stale["reasons"] == ["stale"]
    assert stale["alignment_ratio"] == 1.0
    assert report["stale_validators"] == [1]
    assert report["diverged_validators"] == [1]
    assert report["aligned_stake_pct"] == 50.0
    assert report["yuma_majority"] is True


def test_stale_threshold_is_exclusive_and_configurable():
    metagraph = _metagraph([(1, 1.0, 900), (2, 1.0, 899)], block=1_000)
    weights = {1: {5: 1}, 2: {5: 1}}
    report = analyze_validator_weight_health(metagraph, weights, options={"stale_after_blocks": 100})
    assert _row(report, 1)["stale"] is False
    assert _row(report, 2)["stale"] is True
    assert report["stale_validators"] == [2]


def test_stale_and_burn_only_reasons_combine():
    metagraph = _metagraph([(1, 10.0, 0), (2, 10.0, 5_000)], block=5_000)
    report = analyze_validator_weight_health(metagraph, {1: {0: 1}, 2: {3: 1}})
    assert _row(report, 1)["reasons"] == ["burn_only", "stale"]


def test_majority_boundary_exactly_half_is_majority():
    metagraph = _metagraph([(1, 50.0, 9_999), (2, 50.0, 9_999)])
    report = analyze_validator_weight_health(metagraph, {1: {7: 1}, 2: {0: 1}})
    assert report["aligned_stake_pct"] == 50.0
    assert report["yuma_majority"] is True


def test_majority_boundary_just_below_half_is_not_majority():
    metagraph = _metagraph([(1, 49.0, 9_999), (2, 51.0, 9_999)])
    report = analyze_validator_weight_health(metagraph, {1: {7: 1}, 2: {0: 1}})
    assert report["aligned_stake_pct"] == 49.0
    assert report["yuma_majority"] is False


def test_majority_threshold_is_configurable():
    metagraph = _metagraph([(1, 60.0, 9_999), (2, 40.0, 9_999)])
    weights = {1: {7: 1}, 2: {0: 1}}
    report = analyze_validator_weight_health(metagraph, weights, options={"majority_threshold": 0.66})
    assert report["yuma_majority"] is False
    report = analyze_validator_weight_health(metagraph, weights, options={"majority_threshold": 0.6})
    assert report["yuma_majority"] is True


def test_alignment_threshold_is_configurable():
    weights = {1: {10: 1}, 2: {10: 1}, 3: {10: 1, 11: 1}}
    # consensus: 10 -> 0.9, 11 -> 0.1, so uids 1 and 2 score 0.9 and uid 3 scores 0.6
    strict = analyze_validator_weight_health(HEALTHY, weights, options={"alignment_threshold": 0.7})
    assert _row(strict, 3)["alignment_ratio"] == 0.6
    assert strict["diverged_validators"] == [3]
    loose = analyze_validator_weight_health(HEALTHY, weights, options={"alignment_threshold": 0.5})
    assert loose["diverged_validators"] == []


def test_top_n_limits_by_stake_with_uid_tie_break():
    metagraph = _metagraph([(9, 5.0, 9_999), (4, 7.0, 9_999), (2, 5.0, 9_999), (1, 1.0, 9_999)])
    weights = {uid: {3: 1} for uid in (9, 4, 2, 1)}
    report = analyze_validator_weight_health(metagraph, weights, options={"top_n": 3})
    assert [r["uid"] for r in report["validators"]] == [4, 2, 9]
    assert report["validator_count"] == 3
    assert report["options"]["top_n"] == 3


def test_default_options_are_reported():
    report = analyze_validator_weight_health(HEALTHY, SAME_WEIGHTS)
    assert report["options"] == {
        "top_n": DEFAULT_TOP_N,
        "stale_after_blocks": DEFAULT_STALE_AFTER_BLOCKS,
        "alignment_threshold": 0.8,
        "majority_threshold": 0.5,
    }


def test_missing_or_empty_weights_are_diverged():
    weights = {1: {10: 1}, 2: {10: 0}}
    report = analyze_validator_weight_health(HEALTHY, weights)
    assert _row(report, 2)["reasons"] == ["no_weights"]
    assert _row(report, 3)["reasons"] == ["no_weights"]
    assert _row(report, 3)["alignment_ratio"] == 0.0
    assert report["diverged_validators"] == [2, 3]
    assert report["yuma_majority"] is True


def test_empty_metagraph():
    report = analyze_validator_weight_health({"block": 0, "validators": []}, {})
    assert report["validators"] == []
    assert report["validator_count"] == 0
    assert report["stake_weighted_alignment_pct"] == 0.0
    assert report["aligned_stake_pct"] == 0.0
    assert report["yuma_majority"] is False


def test_zero_total_stake_has_no_majority():
    metagraph = _metagraph([(1, 0.0, 9_999)])
    report = analyze_validator_weight_health(metagraph, {1: {2: 1}})
    assert report["aligned_stake_pct"] == 0.0
    assert report["yuma_majority"] is False


def test_hotkey_is_optional():
    metagraph = {"block": 10, "validators": [{"uid": 1, "stake": 1, "last_update": 10}]}
    report = analyze_validator_weight_health(metagraph, {1: {2: 1}})
    assert report["validators"][0]["hotkey"] is None


def test_inputs_are_not_mutated_and_output_is_deterministic_json():
    metagraph = json.loads(json.dumps(HEALTHY))
    weights = {1: {10: 1}, 2: {11: 1}, 3: {10: 1}}
    snapshot = (json.dumps(metagraph, sort_keys=True), repr(weights))
    first = analyze_validator_weight_health(metagraph, weights)
    second = analyze_validator_weight_health(metagraph, weights)
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert (json.dumps(metagraph, sort_keys=True), repr(weights)) == snapshot


def test_disclaimer_is_non_advisory():
    report = analyze_validator_weight_health(HEALTHY, SAME_WEIGHTS)
    assert report["disclaimer"] == DISCLAIMER
    assert "read-only" in DISCLAIMER.lower()
    assert "nothing here is financial, tax, or investment advice" in DISCLAIMER.lower()


@pytest.mark.parametrize(
    "metagraph, error",
    [
        ([], TypeError),
        ({"validators": []}, ValueError),
        ({"block": -1, "validators": []}, ValueError),
        ({"block": True, "validators": []}, TypeError),
        ({"block": 1, "validators": {"uid": 1}}, TypeError),
        ({"block": 1, "validators": [1]}, TypeError),
        ({"block": 1, "validators": [{"uid": 1, "stake": 1}]}, ValueError),
        ({"block": 1, "validators": [{"uid": 1, "stake": -1, "last_update": 1}]}, ValueError),
        ({"block": 1, "validators": [{"uid": 1, "stake": float("nan"), "last_update": 1}]}, ValueError),
        ({"block": 1, "validators": [{"uid": 1, "stake": "1", "last_update": 1}]}, TypeError),
        ({"block": 1, "validators": [{"uid": 1, "stake": 1, "last_update": 2}]}, ValueError),
        ({"block": 1, "validators": [{"uid": 1, "stake": 1, "last_update": 1, "hotkey": 5}]}, TypeError),
        (
            {
                "block": 1,
                "validators": [
                    {"uid": 1, "stake": 1, "last_update": 1},
                    {"uid": 1, "stake": 2, "last_update": 1},
                ],
            },
            ValueError,
        ),
    ],
)
def test_invalid_metagraph(metagraph, error):
    with pytest.raises(error):
        analyze_validator_weight_health(metagraph, {})


@pytest.mark.parametrize(
    "weights, error",
    [
        ([], TypeError),
        ({1: [1, 2]}, TypeError),
        ({1: {"2": 1}}, TypeError),
        ({1: {-2: 1}}, ValueError),
        ({1: {2: -1}}, ValueError),
        ({1: {2: float("inf")}}, ValueError),
        ({1: {2: None}}, TypeError),
    ],
)
def test_invalid_weights(weights, error):
    metagraph = _metagraph([(1, 1.0, 9_999)])
    with pytest.raises(error):
        analyze_validator_weight_health(metagraph, weights)


@pytest.mark.parametrize(
    "options, error",
    [
        ([], TypeError),
        ({"bogus": 1}, ValueError),
        ({"top_n": 0}, ValueError),
        ({"top_n": 1.5}, TypeError),
        ({"stale_after_blocks": -1}, ValueError),
        ({"alignment_threshold": 0}, ValueError),
        ({"alignment_threshold": 1.1}, ValueError),
        ({"majority_threshold": "0.5"}, TypeError),
        ({"majority_threshold": True}, TypeError),
    ],
)
def test_invalid_options(options, error):
    with pytest.raises(error):
        analyze_validator_weight_health(HEALTHY, SAME_WEIGHTS, options=options)
