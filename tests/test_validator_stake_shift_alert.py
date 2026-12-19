import math

import pytest

from subnet_upgrade_radar.validator_stake_shift_alert import (
    StakeShiftAlert,
    detect_stake_shifts,
    format_stake_alerts_md,
)


def snap(subnets):
    return {"subnets": subnets}


def v(stake, weights=None):
    return {"stake": stake, "weights": weights or {}}


def test_no_change_yields_no_alerts():
    s = snap({1: {"a": v(100, {"0": 1.0}), "b": v(100, {"1": 1.0})}})
    assert detect_stake_shifts(s, s) == []


def test_concentration_shift_and_unstake_spike():
    prev = snap({1: {"a": v(50), "b": v(50)}})
    curr = snap({1: {"a": v(50), "b": v(16.666666666666668)}})
    alerts = detect_stake_shifts(prev, curr)
    assert [(a.kind, a.hotkey, a.severity) for a in alerts] == [
        ("concentration_shift", "a", "warning"),
        ("concentration_shift", "b", "warning"),
        ("unstake_spike", "b", "critical"),
    ]
    assert alerts[0].metric == 25.0
    assert alerts[1].metric == -25.0
    assert alerts[2].metric == pytest.approx(66.6667)
    assert alerts[0].detail == "Stake share moved from 50.00% to 75.00% (+25.00 pp)."


def test_threshold_is_inclusive_and_configurable():
    prev = snap({3: {"a": v(100), "b": v(100)}})
    curr = snap({3: {"a": v(85), "b": v(100)}})
    alerts = detect_stake_shifts(prev, curr)
    assert [(a.kind, a.metric, a.severity) for a in alerts] == [("unstake_spike", 15.0, "warning")]
    assert detect_stake_shifts(prev, curr, shift_pct_threshold=20.0) == []


def test_disappeared_validator_counts_as_full_unstake():
    prev = snap({2: {"a": v(10), "b": v(90)}})
    curr = snap({2: {"b": v(90)}})
    alerts = detect_stake_shifts(prev, curr)
    unstake = [a for a in alerts if a.kind == "unstake_spike"]
    assert unstake == [
        StakeShiftAlert(
            netuid=2,
            kind="unstake_spike",
            hotkey="a",
            severity="critical",
            metric=100.0,
            detail="Stake fell from 10 to 0 (-100.00%).",
        )
    ]


def test_new_validator_concentration_shift_without_unstake():
    prev = snap({1: {"a": v(100)}})
    curr = snap({1: {"a": v(100), "whale": v(300)}})
    alerts = detect_stake_shifts(prev, curr)
    assert [(a.kind, a.hotkey, a.metric) for a in alerts] == [
        ("concentration_shift", "a", -75.0),
        ("concentration_shift", "whale", 75.0),
    ]


def test_zero_stake_subnet_is_safe():
    prev = snap({1: {"a": v(0), "b": v(0)}})
    curr = snap({1: {"a": v(0), "b": v(0)}})
    assert detect_stake_shifts(prev, curr) == []


def test_subnets_only_in_one_snapshot_are_ignored():
    prev = snap({1: {"a": v(100)}, 7: {"x": v(5)}})
    curr = snap({1: {"a": v(100)}, 9: {"y": v(5)}})
    assert detect_stake_shifts(prev, curr) == []


def test_weight_copy_of_lagged_weights_detected():
    prev = snap({4: {
        "leader": v(100, {"0": 0.7, "1": 0.3}),
        "copier": v(100, {"2": 1.0}),
    }})
    curr = snap({4: {
        "leader": v(100, {"0": 0.2, "1": 0.8}),
        "copier": v(100, {"0": 0.7, "1": 0.3}),
    }})
    alerts = detect_stake_shifts(prev, curr)
    assert len(alerts) == 1
    alert = alerts[0]
    assert (alert.kind, alert.hotkey, alert.counterpart, alert.severity) == (
        "weight_copy", "copier", "leader", "warning"
    )
    assert alert.metric == 1.0
    assert "leader" in alert.detail


def test_new_validator_copying_is_detected():
    prev = snap({4: {"leader": v(100, {"0": 1.0, "1": 1.0})}})
    curr = snap({4: {
        "leader": v(100, {"0": 1.0, "2": 1.0}),
        "newbie": v(0, {"0": 2.0, "1": 2.0}),
    }})
    alerts = detect_stake_shifts(prev, curr)
    assert [(a.kind, a.hotkey, a.counterpart) for a in alerts] == [("weight_copy", "newbie", "leader")]


def test_consensus_and_stale_weights_are_not_copy():
    # Both validators agree and neither moved: shared consensus, not copying.
    same = snap({5: {"a": v(100, {"0": 1.0}), "b": v(100, {"0": 1.0})}})
    assert detect_stake_shifts(same, same) == []
    # b keeps stale weights equal to a's old weights: stale, not copying.
    prev = snap({5: {"a": v(100, {"0": 1.0}), "b": v(100, {"0": 1.0})}})
    curr = snap({5: {"a": v(100, {"1": 1.0}), "b": v(100, {"0": 1.0})}})
    assert detect_stake_shifts(prev, curr) == []


def test_empty_weights_never_flag_copy():
    prev = snap({5: {"a": v(100, {"0": 1.0}), "b": v(100)}})
    curr = snap({5: {"a": v(100), "b": v(100)}})
    assert detect_stake_shifts(prev, curr) == []


def test_output_order_is_deterministic_across_input_order():
    prev_a = {"subnets": {"2": {"z": v(10), "y": v(90)}, "1": {"b": v(50), "a": v(50)}}}
    curr_a = {"subnets": {"1": {"a": v(5), "b": v(50)}, "2": {"y": v(90), "z": v(0)}}}
    prev_b = {"subnets": {1: {"a": v(50), "b": v(50)}, 2: {"y": v(90), "z": v(10)}}}
    curr_b = {"subnets": {2: {"z": v(0), "y": v(90)}, 1: {"b": v(50), "a": v(5)}}}
    first = detect_stake_shifts(prev_a, curr_a)
    assert first == detect_stake_shifts(prev_b, curr_b)
    keys = [(a.netuid, a.kind, a.hotkey) for a in first]
    assert keys == [
        (1, "concentration_shift", "a"),
        (1, "concentration_shift", "b"),
        (1, "unstake_spike", "a"),
        (2, "unstake_spike", "z"),
    ]


def test_missing_subnets_key_means_empty_snapshot():
    assert detect_stake_shifts({}, {}) == []


@pytest.mark.parametrize("threshold", [0, -1, 100.5, math.nan, True, "15"])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises((TypeError, ValueError)):
        detect_stake_shifts({}, {}, shift_pct_threshold=threshold)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"subnets": []},
        {"subnets": {-1: {}}},
        {"subnets": {"abc": {}}},
        {"subnets": {1: {"a": v(100)}, "1": {"b": v(1)}}},
        {"subnets": {1: []}},
        {"subnets": {1: {"": v(1)}}},
        {"subnets": {1: {"a": 5}}},
        {"subnets": {1: {"a": {}}}},
        {"subnets": {1: {"a": v(-1)}}},
        {"subnets": {1: {"a": v(math.inf)}}},
        {"subnets": {1: {"a": v(True)}}},
        {"subnets": {1: {"a": {"stake": 1, "weights": [1]}}}},
        {"subnets": {1: {"a": v(1, {"0": -0.5})}}},
    ],
)
def test_malformed_snapshots_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        detect_stake_shifts(bad, {})


def test_markdown_empty():
    assert format_stake_alerts_md([]) == (
        "# Validator stake shift alerts\n\nNo material stake shifts detected.\n"
    )


def test_markdown_bulletin_groups_by_subnet_and_escapes():
    alerts = [
        StakeShiftAlert(9, "weight_copy", "cp", "warning", 0.999, "Mirrors a|b.", "src"),
        StakeShiftAlert(1, "unstake_spike", "hk|1", "critical", 40.0, "Stake fell."),
    ]
    md = format_stake_alerts_md(alerts)
    assert md == (
        "# Validator stake shift alerts\n"
        "\n"
        "2 alert(s), 1 critical.\n"
        "\n"
        "## Subnet 1\n"
        "\n"
        "| Severity | Kind | Hotkey | Metric | Detail |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| critical | unstake_spike | `hk\\|1` | 40 | Stake fell. |\n"
        "\n"
        "## Subnet 9\n"
        "\n"
        "| Severity | Kind | Hotkey | Metric | Detail |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| warning | weight_copy | `cp` | 0.999 | Mirrors a\\|b. |\n"
    )
    assert format_stake_alerts_md(list(reversed(alerts))) == md


def test_end_to_end_markdown_from_detection():
    prev = snap({1: {"a": v(50), "b": v(50)}})
    curr = snap({1: {"a": v(50), "b": v(0)}})
    md = format_stake_alerts_md(detect_stake_shifts(prev, curr))
    assert "## Subnet 1" in md
    assert "| critical | unstake_spike | `b` | 100 |" in md
    assert "3 alert(s), 3 critical." in md
