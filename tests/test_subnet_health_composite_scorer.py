import math

import pytest

from subnet_upgrade_radar.subnet_health_composite_scorer import (
    COMPONENTS,
    SubnetHealthScore,
    scoreSubnetHealth,
    score_subnet_health,
)


def _validator(hotkey, coldkey, stake):
    return {"hotkey": hotkey, "coldkey": coldkey, "stake": stake}


def _subnet(netuid=1, uptime=1.0, validators=None, emissions=None):
    if validators is None:
        validators = [_validator("h1", "c1", 100.0), _validator("h2", "c2", 100.0)]
    if emissions is None:
        emissions = [1.0, 1.0, 1.0]
    return {"netuid": netuid, "uptime": uptime, "validators": validators, "emissions": emissions}


def test_perfect_subnet_scores_one_on_every_component():
    assert scoreSubnetHealth([_subnet()]) == [
        SubnetHealthScore(
            rank=1,
            netuid=1,
            composite=1.0,
            uptime=1.0,
            stake_concentration=1.0,
            emission_stability=1.0,
            validator_diversity=1.0,
        )
    ]


def test_component_values_for_mixed_subnet():
    subnet = _subnet(
        uptime=0.9,
        validators=[
            _validator("h1", "c1", 300.0),
            _validator("h2", "c1", 100.0),
            _validator("h3", "c2", 0.0),
            _validator("h4", "c3", 0.0),
        ],
        emissions=[1.0, 3.0],
    )
    (score,) = scoreSubnetHealth([subnet])
    # HHI = 0.75**2 + 0.25**2 = 0.625; normalized = (0.625 - 0.25) / 0.75 = 0.5.
    assert score.stake_concentration == 0.5
    # pstdev([1, 3]) / mean = 1 / 2.
    assert score.emission_stability == 0.5
    assert score.validator_diversity == 0.75
    assert score.uptime == 0.9
    assert score.composite == round((0.9 + 0.5 + 0.5 + 0.75) / 4, 6)


def test_custom_weights_and_missing_components_weigh_zero():
    subnet = _subnet(uptime=0.5, emissions=[1.0, 3.0])
    (score,) = scoreSubnetHealth([subnet], {"uptime": 3, "emission_stability": 1})
    assert score.composite == 0.5
    (only_stake,) = scoreSubnetHealth([subnet], {"stake_concentration": 2.0})
    assert only_stake.composite == 1.0


def test_ranking_by_composite_then_netuid_is_order_independent():
    subnets = [
        _subnet(netuid=7, uptime=0.5),
        _subnet(netuid=3, uptime=0.9),
        _subnet(netuid=2, uptime=0.5),
    ]
    forward = scoreSubnetHealth(subnets)
    backward = scoreSubnetHealth(list(reversed(subnets)))
    assert forward == backward
    assert [(s.rank, s.netuid) for s in forward] == [(1, 3), (2, 2), (3, 7)]


def test_single_validator_is_fully_concentrated():
    (score,) = scoreSubnetHealth([_subnet(validators=[_validator("h1", "c1", 50)])])
    assert score.stake_concentration == 0.0
    assert score.validator_diversity == 1.0


def test_no_validators_and_zero_stake_score_zero():
    (empty,) = scoreSubnetHealth([_subnet(validators=[])])
    assert empty.stake_concentration == 0.0
    assert empty.validator_diversity == 0.0
    zero = _subnet(validators=[_validator("h1", "c1", 0), _validator("h2", "c2", 0)])
    assert scoreSubnetHealth([zero])[0].stake_concentration == 0.0


def test_emission_edge_cases():
    assert scoreSubnetHealth([_subnet(emissions=[])])[0].emission_stability == 0.0
    assert scoreSubnetHealth([_subnet(emissions=[0, 0])])[0].emission_stability == 0.0
    assert scoreSubnetHealth([_subnet(emissions=[2.5])])[0].emission_stability == 1.0
    # Coefficient of variation above 1 is floored at zero.
    assert scoreSubnetHealth([_subnet(emissions=[0, 0, 0, 10])])[0].emission_stability == 0.0


def test_empty_input_returns_empty_list():
    assert scoreSubnetHealth([]) == []


def test_snake_case_alias_and_components():
    assert score_subnet_health is scoreSubnetHealth
    assert COMPONENTS == (
        "uptime",
        "stake_concentration",
        "emission_stability",
        "validator_diversity",
    )


def test_results_are_rounded_and_never_negative_zero():
    (score,) = scoreSubnetHealth([_subnet(uptime=1 / 3)])
    assert score.uptime == 0.333333
    (zero,) = scoreSubnetHealth([_subnet(uptime=0.0, validators=[], emissions=[])])
    assert zero.composite == 0.0
    assert math.copysign(1.0, zero.composite) == 1.0


@pytest.mark.parametrize(
    "weights, error",
    [
        ({"uptime": 0, "stake_concentration": 0}, ValueError),
        ({"latency": 1}, ValueError),
        ({"uptime": -1}, ValueError),
        ({"uptime": float("nan")}, ValueError),
        ({"uptime": True}, TypeError),
        ({"uptime": "1"}, TypeError),
        ([("uptime", 1)], TypeError),
    ],
)
def test_invalid_weights_raise(weights, error):
    with pytest.raises(error):
        scoreSubnetHealth([_subnet()], weights)


@pytest.mark.parametrize(
    "subnet, error",
    [
        ("not a mapping", TypeError),
        ({"netuid": 1, "uptime": 1.0, "validators": []}, ValueError),
        (_subnet(netuid=-1), ValueError),
        (_subnet(netuid=True), ValueError),
        (_subnet(uptime=1.5), ValueError),
        (_subnet(uptime=float("inf")), ValueError),
        (_subnet(uptime=None), TypeError),
        (_subnet(validators="h1"), TypeError),
        (_subnet(validators=["h1"]), TypeError),
        (_subnet(validators=[_validator("", "c1", 1)]), ValueError),
        (_subnet(validators=[_validator("h1", None, 1)]), ValueError),
        (_subnet(validators=[_validator("h1", "c1", -1)]), ValueError),
        (_subnet(validators=[_validator("h1", "c1", 1), _validator("h1", "c2", 1)]), ValueError),
        (_subnet(emissions=(1.0,)), TypeError),
        (_subnet(emissions=[1.0, -0.5]), ValueError),
    ],
)
def test_invalid_subnets_raise(subnet, error):
    with pytest.raises(error):
        scoreSubnetHealth([subnet])


def test_duplicate_netuid_raises():
    with pytest.raises(ValueError, match="duplicate subnet 4"):
        scoreSubnetHealth([_subnet(netuid=4), _subnet(netuid=4)])
