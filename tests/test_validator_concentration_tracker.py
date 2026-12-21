from decimal import Decimal

import pytest

from subnet_upgrade_radar.validator_concentration_tracker import (
    ValidatorConcentration,
    track_validator_concentration,
)


def ep(n, subnets):
    return {"epoch": n, "subnets": subnets}


def test_even_distribution():
    (r,) = track_validator_concentration([ep(1, {1: {f"h{i}": 10 for i in range(10)}})], cap="0.5")
    assert isinstance(r, ValidatorConcentration)
    assert r.top1_share == Decimal("0.1")
    assert r.top5_share == Decimal("0.5")
    assert r.top10_share == Decimal(1)
    assert r.concentration_index == 0
    assert r.validators == 10
    assert r.total_stake == 100
    assert r.breach is False


def test_single_validator_is_fully_concentrated():
    (r,) = track_validator_concentration([ep(1, {1: {"a": 5}})], cap=Decimal("0.9"))
    assert r.top1_share == 1
    assert r.concentration_index == 1
    assert r.breach is True


def test_cap_is_exclusive_boundary():
    subnets = {1: {"a": 50, "b": 50}}
    (r,) = track_validator_concentration([ep(1, subnets)], cap="0.5")
    assert r.breach is False
    (r,) = track_validator_concentration([ep(1, subnets)], cap="0.49")
    assert r.breach is True


def test_index_for_skewed_subnet():
    (r,) = track_validator_concentration([ep(1, {1: {"a": 3, "b": 1}})], cap=1)
    # HHI = 0.625, n = 2 -> (0.625 - 0.5) / 0.5
    assert r.concentration_index == Decimal("0.25")
    assert r.top1_share == Decimal("0.75")


def test_sorted_across_epochs_and_netuids_with_flexible_inputs():
    epochs = [
        ep(2, {"3": {"a": {"stake": 1}}, 1: {"a": "1.5", "b": 1.5}}),
        ep(1, {2: {"a": 1}}),
    ]
    res = track_validator_concentration(epochs, cap=1)
    assert [(r.epoch, r.netuid) for r in res] == [(1, 2), (2, 1), (2, 3)]
    assert res[1].top1_share == Decimal("0.5")


def test_zero_stake_subnet_and_zero_stake_validators():
    res = track_validator_concentration(
        [ep(1, {1: {}, 2: {"a": 0, "b": 0}, 3: {"a": 4, "b": 0}})], cap="0.5"
    )
    assert res[0].validators == 0 and res[0].top1_share == 0 and not res[0].breach
    assert res[1].total_stake == 0 and not res[1].breach
    assert res[2].validators == 1 and res[2].breach


def test_more_than_ten_validators():
    stakes = {f"h{i}": 1 for i in range(20)}
    (r,) = track_validator_concentration([ep(1, {1: stakes})], cap=1)
    assert r.top10_share == Decimal("0.5")
    assert r.top5_share == Decimal("0.25")


def test_empty_input():
    assert track_validator_concentration([], cap=1) == []


@pytest.mark.parametrize("cap", [0, "0", -1, 1.5, "abc", True, None])
def test_invalid_cap(cap):
    with pytest.raises((ValueError, TypeError)):
        track_validator_concentration([], cap=cap)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        track_validator_concentration(["x"], cap=1)
    with pytest.raises(ValueError):
        track_validator_concentration([ep(1, {1: {"a": -1}})], cap=1)
    with pytest.raises(ValueError):
        track_validator_concentration([ep(1, {1: {"a": float("nan")}})], cap=1)
    with pytest.raises(TypeError):
        track_validator_concentration([ep(1, {1: [1]})], cap=1)
    with pytest.raises(ValueError):
        track_validator_concentration([ep(-1, {})], cap=1)
    with pytest.raises(ValueError):
        track_validator_concentration([ep(1, {1: {"a": 1}}), ep(1, {"1": {"a": 1}})], cap=1)
