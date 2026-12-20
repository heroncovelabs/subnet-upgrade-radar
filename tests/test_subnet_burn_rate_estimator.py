import json
from decimal import Decimal

import pytest

from subnet_upgrade_radar.subnet_burn_rate_estimator import (
    RATE_DECIMALS,
    BurnRateEstimate,
    estimateSubnetBurnRates,
)


def obs(netuid, epoch, burn, emission):
    return {"netuid": netuid, "epoch": epoch, "burn": burn, "emission": emission}


def test_single_subnet_pools_totals_across_epochs():
    result = estimateSubnetBurnRates(
        [obs(1, 10, 2, 10), obs(1, 11, 3, 10), obs(1, 12, 1, 20)]
    )
    assert result == [
        BurnRateEstimate(
            netuid=1,
            epoch_count=3,
            first_epoch=10,
            last_epoch=12,
            total_burn=6.0,
            total_emission=40.0,
            burn_rate=0.15,
            mean_burn_per_epoch=2.0,
        )
    ]


def test_rate_is_emission_weighted_not_mean_of_ratios():
    # Per-epoch ratios are 1.0 and 0.0 (mean 0.5); pooled rate is 1/101.
    [estimate] = estimateSubnetBurnRates([obs(3, 0, 1, 1), obs(3, 1, 0, 100)])
    assert estimate.burn_rate == round(1 / 101, RATE_DECIMALS)


def test_multiple_subnets_sorted_by_netuid():
    result = estimateSubnetBurnRates(
        [obs(7, 1, 1, 4), obs(2, 1, 1, 2), obs(7, 2, 1, 4), obs(0, 5, 0, 3)]
    )
    assert [e.netuid for e in result] == [0, 2, 7]
    assert [e.burn_rate for e in result] == [0.0, 0.5, 0.25]
    assert [e.epoch_count for e in result] == [1, 1, 2]


def test_result_independent_of_input_order():
    records = [obs(1, e, e + 1, 10) for e in range(5)] + [obs(4, 3, 2, 9), obs(4, 1, 1, 3)]
    assert estimateSubnetBurnRates(records) == estimateSubnetBurnRates(reversed(records))


def test_empty_input_returns_empty_list():
    assert estimateSubnetBurnRates([]) == []


def test_zero_emission_gives_undefined_rate():
    [estimate] = estimateSubnetBurnRates([obs(5, 0, 0, 0), obs(5, 1, 4, 0)])
    assert estimate.burn_rate is None
    assert estimate.total_burn == 4.0
    assert estimate.total_emission == 0.0
    assert estimate.mean_burn_per_epoch == 2.0


def test_burn_exceeding_emission_is_allowed():
    [estimate] = estimateSubnetBurnRates([obs(1, 0, 30, 10)])
    assert estimate.burn_rate == 3.0


def test_epochs_need_not_be_contiguous():
    [estimate] = estimateSubnetBurnRates([obs(1, 100, 1, 2), obs(1, 3, 1, 2)])
    assert (estimate.first_epoch, estimate.last_epoch, estimate.epoch_count) == (3, 100, 2)


def test_accepts_decimal_str_and_float_amounts_exactly():
    [estimate] = estimateSubnetBurnRates(
        [obs(1, 0, Decimal("0.1"), "1"), obs(1, 1, " 0.2 ", 1.0), obs(1, 2, 0.5, Decimal(1))]
    )
    assert estimate.total_burn == 0.8
    assert estimate.burn_rate == round(0.8 / 3, RATE_DECIMALS)


def test_rates_are_rounded():
    [estimate] = estimateSubnetBurnRates([obs(1, 0, 1, 3), obs(1, 1, 0, 0), obs(1, 2, 0, 0)])
    assert estimate.burn_rate == 0.333333333
    assert estimate.mean_burn_per_epoch == 0.333333333


def test_accepts_generator_and_does_not_mutate_input():
    records = [obs(1, 0, 1, 2)]
    snapshot = [dict(r) for r in records]
    estimateSubnetBurnRates(r for r in records)
    assert records == snapshot


def test_to_dict_and_to_json():
    [estimate] = estimateSubnetBurnRates([obs(2, 1, 1, 4)])
    assert estimate.to_dict() == {
        "netuid": 2,
        "epoch_count": 1,
        "first_epoch": 1,
        "last_epoch": 1,
        "total_burn": 1.0,
        "total_emission": 4.0,
        "burn_rate": 0.25,
        "mean_burn_per_epoch": 1.0,
    }
    assert json.loads(estimate.to_json()) == estimate.to_dict()


def test_estimate_is_frozen():
    [estimate] = estimateSubnetBurnRates([obs(2, 1, 1, 4)])
    with pytest.raises(AttributeError):
        estimate.burn_rate = 1.0


@pytest.mark.parametrize("observations", ["abc", b"abc", {"netuid": 1}, 42, None])
def test_rejects_non_iterable_input(observations):
    with pytest.raises(TypeError):
        estimateSubnetBurnRates(observations)


def test_rejects_non_mapping_observation():
    with pytest.raises(TypeError, match="mapping"):
        estimateSubnetBurnRates([(1, 0, 1, 2)])


def test_rejects_missing_keys():
    with pytest.raises(ValueError, match="burn, emission"):
        estimateSubnetBurnRates([{"netuid": 1, "epoch": 0}])


def test_rejects_duplicate_epoch_per_subnet():
    with pytest.raises(ValueError, match="duplicate"):
        estimateSubnetBurnRates([obs(1, 0, 1, 2), obs(1, 0, 1, 2)])


def test_same_epoch_on_different_subnets_is_fine():
    assert len(estimateSubnetBurnRates([obs(1, 0, 1, 2), obs(2, 0, 1, 2)])) == 2


@pytest.mark.parametrize("field", ["netuid", "epoch"])
@pytest.mark.parametrize(
    "value, error",
    [(True, TypeError), (1.0, TypeError), ("1", TypeError), (-1, ValueError)],
)
def test_rejects_bad_identifiers(field, value, error):
    record = obs(1, 0, 1, 2)
    record[field] = value
    with pytest.raises(error, match=field):
        estimateSubnetBurnRates([record])


@pytest.mark.parametrize("field", ["burn", "emission"])
@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        (None, TypeError),
        ([1], TypeError),
        (-1, ValueError),
        ("-0.5", ValueError),
        ("abc", ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (Decimal("NaN"), ValueError),
        ("Infinity", ValueError),
    ],
)
def test_rejects_bad_amounts(field, value, error):
    record = obs(1, 0, 1, 2)
    record[field] = value
    with pytest.raises(error, match=field):
        estimateSubnetBurnRates([record])
