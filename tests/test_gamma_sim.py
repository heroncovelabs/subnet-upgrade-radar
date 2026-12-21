from dataclasses import replace

import pytest

from subnet_upgrade_radar.gamma_sim import (
    AllocationSchedule,
    simulate_daily_emissions,
    validate_schedule,
)

SCHEDULE = AllocationSchedule(
    burn_bps=500,
    recycle_bps=500,
    owner_bps=1800,
    validator_bps=3600,
    miner_bps=3100,
    gamma_bps=500,
)


def test_splits_default_day_of_emissions_exactly():
    amounts = simulate_daily_emissions(SCHEDULE, 1_000_000_000)

    assert amounts == {
        "burn": 360_000_000_000,
        "recycle": 360_000_000_000,
        "owner": 1_296_000_000_000,
        "validator": 2_592_000_000_000,
        "miner": 2_232_000_000_000,
        "gamma": 360_000_000_000,
    }
    assert sum(amounts.values()) == 7200 * 1_000_000_000


def test_leftover_rao_goes_to_largest_remainders():
    # 7 rao: exact shares are .35, .35, 1.26, 2.52, 2.17, .35
    assert simulate_daily_emissions(SCHEDULE, 7, blocks_per_day=1) == {
        "burn": 1,
        "recycle": 0,
        "owner": 1,
        "validator": 3,
        "miner": 2,
        "gamma": 0,
    }


def test_large_values_stay_exact():
    alpha = 10**30 + 1
    amounts = simulate_daily_emissions(SCHEDULE, alpha, blocks_per_day=7)

    assert sum(amounts.values()) == alpha * 7
    assert all(type(value) is int for value in amounts.values())


def test_zero_emission_yields_zero_buckets():
    assert set(simulate_daily_emissions(SCHEDULE, 0).values()) == {0}


def test_accepts_schedule_summing_to_100_percent():
    assert validate_schedule(SCHEDULE) is None


@pytest.mark.parametrize("gamma_bps", [499, 501])
def test_rejects_shares_not_summing_to_100_percent(gamma_bps):
    bad = replace(SCHEDULE, gamma_bps=gamma_bps)

    with pytest.raises(ValueError, match="must sum to 10000"):
        validate_schedule(bad)
    with pytest.raises(ValueError, match="must sum to 10000"):
        simulate_daily_emissions(bad, 1)


@pytest.mark.parametrize(
    ("burn_bps", "message"),
    [(-1, "at least 0"), (500.0, "must be an integer"), (True, "must be an integer")],
)
def test_rejects_invalid_share_values(burn_bps, message):
    with pytest.raises(ValueError, match=message):
        validate_schedule(replace(SCHEDULE, burn_bps=burn_bps))


def test_rejects_non_schedule():
    with pytest.raises(ValueError, match="must be an AllocationSchedule"):
        validate_schedule({"burn_bps": 10_000})


@pytest.mark.parametrize(
    ("alpha", "blocks", "message"),
    [
        (-1, 7200, "alpha_per_block_rao must be at least 0"),
        (1.5, 7200, "alpha_per_block_rao must be an integer"),
        (1, 0, "blocks_per_day must be at least 1"),
        (1, 7200.0, "blocks_per_day must be an integer"),
    ],
)
def test_rejects_invalid_emission_inputs(alpha, blocks, message):
    with pytest.raises(ValueError, match=message):
        simulate_daily_emissions(SCHEDULE, alpha, blocks_per_day=blocks)
