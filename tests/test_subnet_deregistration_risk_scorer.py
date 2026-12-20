import math

import pytest

from subnet_upgrade_radar.subnet_deregistration_risk_scorer import (
    WEIGHTS,
    DeregistrationRiskScore,
    scoreDeregistrationRisk,
    score_deregistration_risk,
)

DAY = 7_200


def _subnet(netuid=1, share=0.05, age=365 * DAY, immunity=30 * DAY):
    return {
        "netuid": netuid,
        "emission_share": share,
        "age_blocks": age,
        "immunity_remaining_blocks": immunity,
    }


def test_established_subnet_has_zero_risk():
    assert scoreDeregistrationRisk([_subnet()]) == [
        DeregistrationRiskScore(
            rank=1,
            netuid=1,
            score=0.0,
            level="low",
            emission_risk=0.0,
            age_risk=0.0,
            immunity_risk=0.0,
        )
    ]


def test_starved_new_exposed_subnet_has_maximum_risk():
    [result] = scoreDeregistrationRisk([_subnet(share=0.0, age=0, immunity=0)])
    assert result.score == 1.0
    assert result.level == "critical"
    assert (result.emission_risk, result.age_risk, result.immunity_risk) == (1.0, 1.0, 1.0)


def test_weights_sum_to_one():
    assert math.isclose(sum(WEIGHTS.values()), 1.0)


def test_weighted_score_combines_band_risks():
    [result] = scoreDeregistrationRisk([_subnet(share=0.007, age=20 * DAY, immunity=3 * DAY)])
    assert (result.emission_risk, result.age_risk, result.immunity_risk) == (0.5, 0.6, 0.4)
    assert result.score == 0.49
    assert result.level == "medium"


@pytest.mark.parametrize(
    ("share", "risk"),
    [
        (0.0, 1.0),
        (0.000999, 1.0),
        (0.001, 0.75),
        (0.004999, 0.75),
        (0.005, 0.5),
        (0.01, 0.25),
        (0.019999, 0.25),
        (0.02, 0.0),
        (1.0, 0.0),
    ],
)
def test_emission_band_boundaries(share, risk):
    [result] = scoreDeregistrationRisk([_subnet(share=share)])
    assert result.emission_risk == risk


@pytest.mark.parametrize(
    ("age", "risk"),
    [
        (0, 1.0),
        (7 * DAY - 1, 1.0),
        (7 * DAY, 0.6),
        (30 * DAY - 1, 0.6),
        (30 * DAY, 0.3),
        (90 * DAY - 1, 0.3),
        (90 * DAY, 0.0),
    ],
)
def test_age_band_boundaries(age, risk):
    [result] = scoreDeregistrationRisk([_subnet(age=age)])
    assert result.age_risk == risk


@pytest.mark.parametrize(
    ("immunity", "risk"),
    [
        (0, 1.0),
        (1, 0.75),
        (DAY - 1, 0.75),
        (DAY, 0.4),
        (7 * DAY - 1, 0.4),
        (7 * DAY, 0.0),
    ],
)
def test_immunity_band_boundaries(immunity, risk):
    [result] = scoreDeregistrationRisk([_subnet(immunity=immunity)])
    assert result.immunity_risk == risk


@pytest.mark.parametrize(
    ("subnet", "level"),
    [
        (_subnet(share=0.0, immunity=0), "critical"),  # 0.5 + 0.3 = 0.8
        (_subnet(share=0.0), "high"),  # 0.5
        (_subnet(share=0.0, age=40 * DAY, immunity=0), "critical"),  # 0.86
        (_subnet(age=0, immunity=DAY), "medium"),  # 0.2 + 0.12 = 0.32
        (_subnet(age=0), "low"),  # 0.2
    ],
)
def test_levels(subnet, level):
    [result] = scoreDeregistrationRisk([subnet])
    assert result.level == level


def test_ranks_riskiest_first_with_netuid_tiebreak_independent_of_order():
    subnets = [
        _subnet(netuid=5),
        _subnet(netuid=9, share=0.0, immunity=0),
        _subnet(netuid=2, share=0.0, immunity=0),
        _subnet(netuid=3, age=0),
    ]
    forward = scoreDeregistrationRisk(subnets)
    backward = scoreDeregistrationRisk(list(reversed(subnets)))
    assert forward == backward
    assert [(r.rank, r.netuid) for r in forward] == [(1, 2), (2, 9), (3, 3), (4, 5)]


def test_accepts_any_iterable_and_alias():
    subnets = [_subnet(netuid=1), _subnet(netuid=2, share=0.0)]
    assert scoreDeregistrationRisk(iter(subnets)) == score_deregistration_risk(subnets)


def test_empty_input_returns_empty_list():
    assert scoreDeregistrationRisk([]) == []


def test_records_are_frozen():
    [result] = scoreDeregistrationRisk([_subnet()])
    with pytest.raises(AttributeError):
        result.score = 1.0


def test_does_not_mutate_input():
    subnet = _subnet()
    snapshot = dict(subnet)
    scoreDeregistrationRisk([subnet])
    assert subnet == snapshot


def test_duplicate_netuid_rejected():
    with pytest.raises(ValueError, match="duplicate subnet 4"):
        scoreDeregistrationRisk([_subnet(netuid=4), _subnet(netuid=4)])


@pytest.mark.parametrize(
    "key", ["netuid", "emission_share", "age_blocks", "immunity_remaining_blocks"]
)
def test_missing_field_rejected(key):
    subnet = _subnet()
    del subnet[key]
    with pytest.raises(ValueError, match=key):
        scoreDeregistrationRisk([subnet])


def test_non_mapping_subnet_rejected():
    with pytest.raises(TypeError):
        scoreDeregistrationRisk([(1, 0.1, 0, 0)])


@pytest.mark.parametrize("netuid", [-1, 1.0, True, "1", None])
def test_invalid_netuid_rejected(netuid):
    with pytest.raises(ValueError, match="netuid"):
        scoreDeregistrationRisk([_subnet(netuid=netuid)])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("share", True, TypeError),
        ("share", "0.1", TypeError),
        ("share", None, TypeError),
        ("share", -0.01, ValueError),
        ("share", 1.5, ValueError),
        ("share", math.nan, ValueError),
        ("age", -1, ValueError),
        ("age", math.inf, ValueError),
        ("age", False, TypeError),
        ("immunity", -5, ValueError),
        ("immunity", math.nan, ValueError),
        ("immunity", "0", TypeError),
    ],
)
def test_invalid_numbers_rejected(field, value, error):
    with pytest.raises(error):
        scoreDeregistrationRisk([_subnet(**{field: value})])
