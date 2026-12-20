import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_stake_concentration_lorenz_curve import (
    TOP_K,
    LorenzPoint,
    StakeLorenzReport,
    buildStakeLorenzCurve,
)
from subnet_upgrade_radar.validator_stake_gini_calculator import calculateValidatorStakeGini


def _validators(*stakes):
    return [{"hotkey": f"5Hk{index}", "stake": stake} for index, stake in enumerate(stakes)]


def _curve(*pairs):
    return tuple(LorenzPoint(x, y) for x, y in pairs)


def test_graded_stake_full_report():
    report = buildStakeLorenzCurve(_validators(4, 1, 3, 2))
    assert report == StakeLorenzReport(
        validator_count=4,
        total_stake=10.0,
        curve=_curve((0.0, 0.0), (0.25, 0.1), (0.5, 0.3), (0.75, 0.6), (1.0, 1.0)),
        gini=0.25,
        normalized_gini=0.333333,
        top_k_shares={1: 0.4, 3: 0.9, 5: 1.0, 10: 1.0},
    )


def test_equal_stake_follows_line_of_equality():
    report = buildStakeLorenzCurve(_validators(5, 5, 5, 5))
    assert report.curve == _curve((0.0, 0.0), (0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (1.0, 1.0))
    assert report.gini == 0.0
    assert report.normalized_gini == 0.0
    assert report.top_k_shares == {1: 0.25, 3: 0.75, 5: 1.0, 10: 1.0}


def test_single_whale_has_maximal_normalized_gini():
    report = buildStakeLorenzCurve(_validators(0, 0, 0, 100))
    assert report.curve == _curve((0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (1.0, 1.0))
    assert report.gini == 0.75
    assert report.normalized_gini == 1.0
    assert report.top_k_shares[1] == 1.0


def test_top_k_on_large_subnet():
    report = buildStakeLorenzCurve(_validators(*range(1, 21)))
    assert report.validator_count == 20
    assert report.total_stake == 210.0
    assert report.top_k_shares == {1: 0.095238, 3: 0.271429, 5: 0.428571, 10: 0.738095}
    assert len(report.curve) == 21
    assert report.curve[-1] == LorenzPoint(1.0, 1.0)


@pytest.mark.parametrize("stakes", [(1, 2, 3, 4), (0, 1, 1, 4), (1, 3, 6), (7, 7, 0, 2, 9)])
def test_gini_matches_closed_form_calculator(stakes):
    lorenz = buildStakeLorenzCurve(_validators(*stakes))
    assert lorenz.gini == calculateValidatorStakeGini(_validators(*stakes)).gini


def test_curve_is_monotonic_and_convex():
    curve = buildStakeLorenzCurve(_validators(3, 50, 8, 0, 21, 13)).curve
    xs = [point.population_share for point in curve]
    ys = [point.stake_share for point in curve]
    assert xs == sorted(xs)
    assert ys == sorted(ys)
    steps = [b - a for a, b in zip(ys, ys[1:])]
    assert steps == sorted(steps)
    assert all(y <= x for x, y in zip(xs, ys))


def test_report_is_independent_of_input_order():
    forward = buildStakeLorenzCurve(_validators(9, 1, 4, 4, 0))
    backward = buildStakeLorenzCurve(list(reversed(_validators(9, 1, 4, 4, 0))))
    assert forward == backward
    assert forward.to_json() == backward.to_json()


def test_mixed_stake_types_are_exact():
    report = buildStakeLorenzCurve(
        [
            {"hotkey": "a", "stake": 1},
            {"hotkey": "b", "stake": 2.5},
            {"hotkey": "c", "stake": Decimal("3.5")},
            {"hotkey": "d", "stake": " 3 "},
        ]
    )
    assert report.total_stake == 10.0
    assert report.curve == _curve((0.0, 0.0), (0.25, 0.1), (0.5, 0.35), (0.75, 0.65), (1.0, 1.0))
    assert report.gini == 0.2


def test_empty_subnet():
    report = buildStakeLorenzCurve([])
    assert report == StakeLorenzReport(
        validator_count=0,
        total_stake=0.0,
        curve=_curve((0.0, 0.0)),
        gini=0.0,
        normalized_gini=0.0,
        top_k_shares={k: 0.0 for k in TOP_K},
    )


def test_zero_total_stake_is_line_of_equality():
    report = buildStakeLorenzCurve(_validators(0, 0))
    assert report.curve == _curve((0.0, 0.0), (0.5, 0.5), (1.0, 1.0))
    assert report.gini == 0.0
    assert report.normalized_gini == 0.0
    assert report.top_k_shares == {k: 0.0 for k in TOP_K}


def test_single_validator():
    report = buildStakeLorenzCurve(_validators(42))
    assert report.curve == _curve((0.0, 0.0), (1.0, 1.0))
    assert report.gini == 0.0
    assert report.normalized_gini == 0.0
    assert report.top_k_shares == {k: 1.0 for k in TOP_K}


def test_accepts_generator_input():
    report = buildStakeLorenzCurve(v for v in _validators(1, 1))
    assert report.validator_count == 2


def test_to_json_is_stable():
    payload = json.loads(buildStakeLorenzCurve(_validators(1, 3)).to_json())
    assert payload == {
        "validator_count": 2,
        "total_stake": 4.0,
        "curve": [
            {"population_share": 0.0, "stake_share": 0.0},
            {"population_share": 0.5, "stake_share": 0.25},
            {"population_share": 1.0, "stake_share": 1.0},
        ],
        "gini": 0.25,
        "normalized_gini": 0.5,
        "top_k_shares": {"1": 0.75, "3": 1.0, "5": 1.0, "10": 1.0},
    }


@pytest.mark.parametrize(
    ("validators", "error"),
    [
        ("abc", TypeError),
        ({"hotkey": "a", "stake": 1}, TypeError),
        (None, TypeError),
        ([42], TypeError),
        ([{"hotkey": "a"}], ValueError),
        ([{"hotkey": "", "stake": 1}], ValueError),
        ([{"hotkey": "a", "stake": 1}, {"hotkey": "a", "stake": 2}], ValueError),
        ([{"hotkey": "a", "stake": -1}], ValueError),
        ([{"hotkey": "a", "stake": float("nan")}], ValueError),
        ([{"hotkey": "a", "stake": float("inf")}], ValueError),
        ([{"hotkey": "a", "stake": "lots"}], ValueError),
        ([{"hotkey": "a", "stake": True}], TypeError),
        ([{"hotkey": "a", "stake": None}], TypeError),
    ],
)
def test_rejects_invalid_input(validators, error):
    with pytest.raises(error):
        buildStakeLorenzCurve(validators)
