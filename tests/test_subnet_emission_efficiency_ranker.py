import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.subnet_emission_efficiency_ranker import (
    EmissionEfficiencyRank,
    rankEmissionEfficiency,
)


def _subnet(netuid, emission, stake):
    return {"netuid": netuid, "emission": emission, "stake": stake}


def test_ranks_by_emission_per_stake_descending():
    ranking = rankEmissionEfficiency(
        [_subnet(1, 10, 100), _subnet(2, 30, 100), _subnet(3, 5, 10)]
    )
    assert ranking == [
        EmissionEfficiencyRank(rank=1, netuid=3, emission=5.0, stake=10.0, efficiency=0.5),
        EmissionEfficiencyRank(rank=2, netuid=2, emission=30.0, stake=100.0, efficiency=0.3),
        EmissionEfficiencyRank(rank=3, netuid=1, emission=10.0, stake=100.0, efficiency=0.1),
    ]


def test_equal_efficiency_is_tie_broken_by_netuid():
    ranking = rankEmissionEfficiency(
        [_subnet(9, 2, 4), _subnet(4, 1, 2), _subnet(7, 50, 100)]
    )
    assert [entry.netuid for entry in ranking] == [4, 7, 9]
    assert [entry.rank for entry in ranking] == [1, 2, 3]
    assert {entry.efficiency for entry in ranking} == {0.5}


def test_ties_are_exact_not_float_approximate():
    # 0.1 + 0.2 style float noise must not break ties between equal ratios.
    ranking = rankEmissionEfficiency([_subnet(2, "0.3", "3"), _subnet(1, "0.1", "1")])
    assert [entry.netuid for entry in ranking] == [1, 2]


def test_ranking_is_independent_of_input_order():
    subnets = [_subnet(netuid, netuid % 3, 10 + netuid) for netuid in range(8)]
    assert rankEmissionEfficiency(subnets) == rankEmissionEfficiency(list(reversed(subnets)))


def test_zero_stake_subnets_rank_last_with_undefined_efficiency():
    ranking = rankEmissionEfficiency(
        [_subnet(5, 10, 0), _subnet(2, 0, 0), _subnet(8, 0, 50), _subnet(3, 1, 10)]
    )
    assert [(entry.netuid, entry.efficiency) for entry in ranking] == [
        (3, 0.1),
        (8, 0.0),
        (2, None),
        (5, None),
    ]


def test_empty_input_returns_empty_ranking():
    assert rankEmissionEfficiency([]) == []
    assert rankEmissionEfficiency(iter(())) == []


def test_accepts_decimal_float_and_string_amounts():
    ranking = rankEmissionEfficiency(
        [_subnet(1, Decimal("1.5"), "3"), _subnet(2, 0.75, Decimal("1")), _subnet(3, " 2 ", 8.0)]
    )
    assert [(entry.netuid, entry.efficiency) for entry in ranking] == [
        (2, 0.75),
        (1, 0.5),
        (3, 0.25),
    ]


def test_efficiency_is_rounded():
    (entry,) = rankEmissionEfficiency([_subnet(0, 1, 3)])
    assert entry.efficiency == 0.333333333


def test_record_serializes_to_json():
    (entry,) = rankEmissionEfficiency([_subnet(12, 4, 8)])
    assert entry.to_dict() == {
        "rank": 1,
        "netuid": 12,
        "emission": 4.0,
        "stake": 8.0,
        "efficiency": 0.5,
    }
    assert json.loads(entry.to_json()) == entry.to_dict()


@pytest.mark.parametrize("subnets", ["abc", b"abc", {"netuid": 1}, 42, None])
def test_rejects_non_iterable_input(subnets):
    with pytest.raises(TypeError):
        rankEmissionEfficiency(subnets)


def test_rejects_non_mapping_record():
    with pytest.raises(TypeError):
        rankEmissionEfficiency([(1, 2, 3)])


@pytest.mark.parametrize("missing", ["netuid", "emission", "stake"])
def test_rejects_missing_field(missing):
    record = _subnet(1, 2, 3)
    del record[missing]
    with pytest.raises(ValueError):
        rankEmissionEfficiency([record])


@pytest.mark.parametrize("netuid", ["1", 1.0, True, None])
def test_rejects_badly_typed_netuid(netuid):
    with pytest.raises(TypeError):
        rankEmissionEfficiency([_subnet(netuid, 1, 1)])


def test_rejects_negative_netuid():
    with pytest.raises(ValueError):
        rankEmissionEfficiency([_subnet(-1, 1, 1)])


def test_rejects_duplicate_netuid():
    with pytest.raises(ValueError, match="duplicate"):
        rankEmissionEfficiency([_subnet(3, 1, 1), _subnet(3, 2, 2)])


@pytest.mark.parametrize("field", ["emission", "stake"])
@pytest.mark.parametrize("value", [True, None, [1]])
def test_rejects_badly_typed_amount(field, value):
    record = _subnet(1, 1, 1)
    record[field] = value
    with pytest.raises(TypeError):
        rankEmissionEfficiency([record])


@pytest.mark.parametrize("field", ["emission", "stake"])
@pytest.mark.parametrize(
    "value", [-1, "-0.5", "abc", float("nan"), float("inf"), Decimal("NaN"), Decimal("Infinity")]
)
def test_rejects_invalid_amount(field, value):
    record = _subnet(1, 1, 1)
    record[field] = value
    with pytest.raises(ValueError):
        rankEmissionEfficiency([record])
