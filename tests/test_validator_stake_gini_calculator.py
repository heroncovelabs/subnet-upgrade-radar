import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_stake_gini_calculator import (
    StakeGiniReport,
    calculateValidatorStakeGini,
)


def _validators(*stakes):
    return [{"hotkey": f"5Hk{index}", "stake": stake} for index, stake in enumerate(stakes)]


def test_equal_stake_has_zero_gini():
    report = calculateValidatorStakeGini(_validators(10, 10, 10))
    assert report == StakeGiniReport(
        validator_count=3,
        total_stake=30.0,
        gini=0.0,
        top_hotkey="5Hk0",
        top_share=0.333333,
        nakamoto_coefficient=2,
        concentration="low",
    )


def test_graded_stake_gini_matches_closed_form():
    report = calculateValidatorStakeGini(_validators(1, 2, 3, 4))
    assert report.gini == 0.25
    assert report.top_hotkey == "5Hk3"
    assert report.top_share == 0.4
    assert report.nakamoto_coefficient == 2
    assert report.concentration == "low"


def test_single_whale_is_severe():
    report = calculateValidatorStakeGini(_validators(0, 0, 0, 100))
    assert report.gini == 0.75
    assert report.top_hotkey == "5Hk3"
    assert report.top_share == 1.0
    assert report.nakamoto_coefficient == 1
    assert report.concentration == "severe"


@pytest.mark.parametrize(
    ("stakes", "gini", "band"),
    [
        ((1, 3, 6), 0.333333, "moderate"),
        ((0, 1, 1, 4), 0.5, "high"),
        ((0, 100), 0.5, "high"),
    ],
)
def test_concentration_bands(stakes, gini, band):
    report = calculateValidatorStakeGini(_validators(*stakes))
    assert report.gini == gini
    assert report.concentration == band


def test_nakamoto_requires_strict_majority():
    assert calculateValidatorStakeGini(_validators(1, 1, 1, 1)).nakamoto_coefficient == 3


def test_result_is_independent_of_input_order():
    records = _validators(5, 40, 1, 12, 7)
    assert calculateValidatorStakeGini(records) == calculateValidatorStakeGini(records[::-1])


def test_top_validator_tie_breaks_by_hotkey():
    records = [{"hotkey": "bravo", "stake": 5}, {"hotkey": "alpha", "stake": 5}]
    assert calculateValidatorStakeGini(records).top_hotkey == "alpha"


def test_accepts_decimal_string_and_float_stakes():
    records = [
        {"hotkey": "a", "stake": Decimal("1.5")},
        {"hotkey": "b", "stake": " 2.5 "},
        {"hotkey": "c", "stake": 4.0},
    ]
    report = calculateValidatorStakeGini(records)
    assert report.total_stake == 8.0
    assert report.top_share == 0.5


def test_single_validator():
    report = calculateValidatorStakeGini(_validators(42))
    assert report.gini == 0.0
    assert report.top_share == 1.0
    assert report.nakamoto_coefficient == 1


@pytest.mark.parametrize("records", [[], _validators(0, 0)])
def test_empty_or_zero_stake_subnet(records):
    report = calculateValidatorStakeGini(records)
    assert report.validator_count == len(records)
    assert report.total_stake == 0.0
    assert report.gini == 0.0
    assert report.top_hotkey is None
    assert report.top_share == 0.0
    assert report.nakamoto_coefficient == 0
    assert report.concentration == "low"


def test_accepts_generator_and_does_not_mutate_input():
    records = _validators(3, 1)
    snapshot = [dict(record) for record in records]
    report = calculateValidatorStakeGini(record for record in records)
    assert report.validator_count == 2
    assert records == snapshot


def test_to_json_is_deterministic():
    report = calculateValidatorStakeGini(_validators(1, 2, 3, 4))
    payload = json.loads(report.to_json())
    assert payload == report.to_dict()
    assert payload["gini"] == 0.25
    assert report.to_json() == calculateValidatorStakeGini(_validators(1, 2, 3, 4)).to_json()


@pytest.mark.parametrize(
    "records",
    [
        [{"hotkey": "a"}],
        [{"stake": 1}],
        [{"hotkey": "", "stake": 1}],
        [{"hotkey": 7, "stake": 1}],
        [{"hotkey": "a", "stake": 1}, {"hotkey": "a", "stake": 2}],
        [{"hotkey": "a", "stake": -1}],
        [{"hotkey": "a", "stake": float("nan")}],
        [{"hotkey": "a", "stake": float("inf")}],
        [{"hotkey": "a", "stake": Decimal("NaN")}],
        [{"hotkey": "a", "stake": "lots"}],
    ],
)
def test_invalid_records_raise_value_error(records):
    with pytest.raises(ValueError):
        calculateValidatorStakeGini(records)


@pytest.mark.parametrize(
    "validators",
    [
        None,
        "validators",
        {"hotkey": "a", "stake": 1},
        [("a", 1)],
        [{"hotkey": "a", "stake": True}],
        [{"hotkey": "a", "stake": None}],
    ],
)
def test_invalid_types_raise_type_error(validators):
    with pytest.raises(TypeError):
        calculateValidatorStakeGini(validators)
