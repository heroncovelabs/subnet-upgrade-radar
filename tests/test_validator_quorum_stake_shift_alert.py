from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_quorum_stake_shift_alert import (
    DIRECTION_NONE,
    DIRECTION_TO_ALIGNED,
    DIRECTION_TO_HOLDOUT,
    GROUP_ALIGNED,
    GROUP_HOLDOUT,
    SEVERITY_CRITICAL,
    SEVERITY_NONE,
    SEVERITY_WARNING,
    SIGNATURE,
    StakeShiftReport,
    ValidatorStakeMove,
    detect_stake_shift,
    format_stake_shift_alert,
)

ALIGNED = ["5Aligned1", "5Aligned2"]


def _detect(previous, current, aligned=ALIGNED, **kwargs):
    kwargs.setdefault("previous_epoch", 100)
    kwargs.setdefault("current_epoch", 101)
    return detect_stake_shift(previous, current, aligned, **kwargs)


def test_shift_toward_holdout_raises_warning():
    previous = {"5Aligned1": 300, "5Aligned2": 300, "5Holdout1": 400}
    current = {"5Aligned1": 300, "5Aligned2": 220, "5Holdout1": 480}
    report = _detect(previous, current)

    assert report.aligned_stake_before == Decimal(600)
    assert report.aligned_stake_after == Decimal(520)
    assert report.holdout_stake_before == Decimal(400)
    assert report.holdout_stake_after == Decimal(480)
    assert report.aligned_share_before == Decimal("0.600000")
    assert report.aligned_share_after == Decimal("0.520000")
    assert report.shift == Decimal("-0.080000")
    assert report.direction == DIRECTION_TO_HOLDOUT
    assert report.quorum_before is True
    assert report.quorum_after is True
    assert report.severity == SEVERITY_WARNING
    assert report.alert is True
    assert report.detail == (
        "Epoch 100->101: aligned stake share 60.00% -> 52.00% (-8.00 pts, toward_holdout); "
        "quorum held at 50.00%; severity warning."
    )


def test_shift_toward_aligned_gaining_quorum_is_critical():
    previous = {"5Aligned1": 40, "5Holdout1": 60}
    current = {"5Aligned1": 52, "5Holdout1": 48}
    report = _detect(previous, current)

    assert report.direction == DIRECTION_TO_ALIGNED
    assert report.shift == Decimal("0.120000")
    assert (report.quorum_before, report.quorum_after) == (False, True)
    assert report.severity == SEVERITY_CRITICAL
    assert "aligned validators gained quorum" in report.detail


def test_losing_quorum_is_critical_even_for_small_shift():
    previous = {"5Aligned1": 51, "5Holdout1": 49}
    current = {"5Aligned1": 49, "5Holdout1": 51}
    report = _detect(previous, current)

    assert report.shift == Decimal("-0.020000")
    assert report.severity == SEVERITY_CRITICAL
    assert "aligned validators lost quorum" in report.detail


def test_large_shift_without_quorum_change_is_critical():
    previous = {"5Aligned1": 90, "5Holdout1": 10}
    current = {"5Aligned1": 70, "5Holdout1": 30}
    report = _detect(previous, current)

    assert report.shift == Decimal("-0.200000")
    assert report.quorum_before and report.quorum_after
    assert report.severity == SEVERITY_CRITICAL


def test_quiet_epoch_has_no_alert():
    previous = {"5Aligned1": 600, "5Holdout1": 400}
    current = {"5Aligned1": 1200, "5Holdout1": 800}
    report = _detect(previous, current)

    assert report.shift == Decimal("0.000000")
    assert report.direction == DIRECTION_NONE
    assert report.severity == SEVERITY_NONE
    assert report.alert is False


def test_thresholds_are_inclusive():
    previous = {"5Aligned1": 60, "5Holdout1": 40}
    current = {"5Aligned1": 55, "5Holdout1": 45}
    assert _detect(previous, current).severity == SEVERITY_WARNING
    assert _detect(previous, current, warning_shift="0.04", critical_shift="0.05").severity == (
        SEVERITY_CRITICAL
    )
    assert _detect(previous, current, warning_shift="0.051").severity == SEVERITY_NONE


def test_quorum_threshold_is_configurable_and_inclusive():
    previous = {"5Aligned1": 60, "5Holdout1": 40}
    current = {"5Aligned1": 67, "5Holdout1": 33}
    report = _detect(previous, current, quorum="0.67")
    assert (report.quorum_before, report.quorum_after) == (False, True)
    assert report.quorum == Decimal("0.67")
    assert report.severity == SEVERITY_CRITICAL


def test_validators_missing_from_one_epoch_count_as_zero():
    previous = {"5Aligned1": 50, "5Holdout1": 50}
    current = {"5Aligned1": 50, "5Aligned2": 25, "5Holdout1": 25}
    report = _detect(previous, current)

    assert report.aligned_stake_after == Decimal(75)
    assert report.shift == Decimal("0.250000")
    moves = {m.hotkey: m for m in report.top_movers}
    assert moves["5Aligned2"] == ValidatorStakeMove(
        "5Aligned2", GROUP_ALIGNED, Decimal(0), Decimal(25), Decimal(25)
    )
    assert "5Aligned1" not in moves


def test_top_movers_are_ordered_and_capped():
    previous = {"5Aligned1": 100, "5Aligned2": 100, "5HoldoutA": 100, "5HoldoutB": 100}
    current = {"5Aligned1": 90, "5Aligned2": 130, "5HoldoutA": 70, "5HoldoutB": 110}
    report = _detect(previous, current, top_movers=3)

    assert [(m.hotkey, m.group, m.delta) for m in report.top_movers] == [
        ("5Aligned2", GROUP_ALIGNED, Decimal(30)),
        ("5HoldoutA", GROUP_HOLDOUT, Decimal(-30)),
        ("5Aligned1", GROUP_ALIGNED, Decimal(-10)),
    ]
    assert _detect(previous, current, top_movers=0).top_movers == ()


def test_zero_stake_epochs_report_zero_share():
    report = _detect({}, {"5Holdout1": 10})
    assert report.aligned_share_before == Decimal("0.000000")
    assert report.aligned_share_after == Decimal("0.000000")
    assert report.quorum_before is False
    assert report.severity == SEVERITY_NONE

    empty = _detect({}, {}, aligned=[])
    assert empty.shift == Decimal("0.000000")
    assert empty.top_movers == ()


def test_decimal_and_string_stakes_are_exact():
    previous = {"5Aligned1": Decimal("0.1"), "5Holdout1": "0.2"}
    current = {"5Aligned1": "0.2", "5Holdout1": Decimal("0.1")}
    report = _detect(previous, current)
    assert report.aligned_share_before == Decimal("0.333333")
    assert report.aligned_share_after == Decimal("0.666667")
    assert report.aligned_stake_before + report.holdout_stake_before == Decimal("0.3")


def test_hotkeys_are_stripped_and_aligned_accepts_sets():
    report = _detect({" 5Aligned1 ": 10, "5Holdout1": 10}, {"5Aligned1": 20, "5Holdout1": 10},
                     aligned={"5Aligned1"})
    assert report.aligned_stake_before == Decimal(10)
    assert report.aligned_stake_after == Decimal(20)


def test_result_is_deterministic_and_inputs_untouched():
    previous = {"5HoldoutB": 5, "5Aligned1": 7, "5HoldoutA": 5}
    current = {"5HoldoutA": 9, "5Aligned1": 3, "5HoldoutB": 1}
    snapshot = (dict(previous), dict(current))
    first = _detect(previous, current)
    second = _detect(dict(reversed(previous.items())), dict(reversed(current.items())))
    assert first == second
    assert (previous, current) == snapshot


def test_format_alert_is_signed_markdown():
    previous = {"5Aligned1": 60, "5Holdout1": 40}
    current = {"5Aligned1": 50, "5Holdout1": 50}
    text = format_stake_shift_alert(_detect(previous, current, top_movers=1))
    assert text == (
        "## Validator stake shift: WARNING\n"
        "\n"
        "Epoch 100->101: aligned stake share 60.00% -> 50.00% (-10.00 pts, toward_holdout); "
        "quorum held at 50.00%; severity warning.\n"
        "\n"
        "| Hotkey | Group | Before | After | Delta |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 5Aligned1 | aligned | 60 | 50 | -10 |\n"
        "\n"
        f"-- {SIGNATURE}\n"
    )
    assert SIGNATURE == "The Ormas team"


def test_format_alert_without_movers_and_bad_input():
    text = format_stake_shift_alert(_detect({"5Aligned1": 1}, {"5Aligned1": 1}))
    assert "| Hotkey |" not in text
    assert text.endswith("-- The Ormas team\n")
    with pytest.raises(TypeError):
        format_stake_shift_alert({"severity": "none"})


def test_report_type():
    assert isinstance(_detect({}, {}), StakeShiftReport)


@pytest.mark.parametrize(
    ("previous", "current", "aligned", "kwargs", "error"),
    [
        ([("5A", 1)], {}, ALIGNED, {}, TypeError),
        ({}, None, ALIGNED, {}, TypeError),
        ({1: 5}, {}, ALIGNED, {}, TypeError),
        ({"  ": 5}, {}, ALIGNED, {}, ValueError),
        ({"5A": 1, " 5A": 2}, {}, ALIGNED, {}, ValueError),
        ({"5A": -1}, {}, ALIGNED, {}, ValueError),
        ({"5A": 1.5}, {}, ALIGNED, {}, TypeError),
        ({"5A": True}, {}, ALIGNED, {}, TypeError),
        ({"5A": "lots"}, {}, ALIGNED, {}, ValueError),
        ({"5A": "NaN"}, {}, ALIGNED, {}, ValueError),
        ({"5A": Decimal("Infinity")}, {}, ALIGNED, {}, ValueError),
        ({}, {}, "5Aligned1", {}, TypeError),
        ({}, {}, {"5Aligned1": 1}, {}, TypeError),
        ({}, {}, [7], {}, TypeError),
        ({}, {}, ALIGNED, {"current_epoch": 100}, ValueError),
        ({}, {}, ALIGNED, {"previous_epoch": -1}, ValueError),
        ({}, {}, ALIGNED, {"previous_epoch": True}, TypeError),
        ({}, {}, ALIGNED, {"current_epoch": "101"}, TypeError),
        ({}, {}, ALIGNED, {"warning_shift": "0"}, ValueError),
        ({}, {}, ALIGNED, {"critical_shift": "1.5"}, ValueError),
        ({}, {}, ALIGNED, {"warning_shift": 0.05}, TypeError),
        ({}, {}, ALIGNED, {"warning_shift": "0.2", "critical_shift": "0.2"}, ValueError),
        ({}, {}, ALIGNED, {"quorum": "0"}, ValueError),
        ({}, {}, ALIGNED, {"quorum": "abc"}, ValueError),
        ({}, {}, ALIGNED, {"top_movers": -1}, ValueError),
        ({}, {}, ALIGNED, {"top_movers": 2.0}, TypeError),
    ],
)
def test_invalid_inputs_are_rejected(previous, current, aligned, kwargs, error):
    with pytest.raises(error):
        _detect(previous, current, aligned=aligned, **kwargs)
