import math

import pytest

from subnet_upgrade_radar.validator_diversity_index import (
    StakeShare,
    SubnetDiversity,
    compute_validator_diversity,
    format_diversity_table,
)


def shares(netuid, stakes):
    return [StakeShare(netuid, f"hk{i}", stake) for i, stake in enumerate(stakes)]


def test_even_split_is_fully_diverse():
    [result] = compute_validator_diversity(shares(1, [25, 25, 25, 25]))
    assert result == SubnetDiversity(
        rank=1,
        netuid=1,
        validator_count=4,
        total_stake=100.0,
        hhi=0.25,
        normalized_hhi=0.0,
        top_k_share=0.75,
        diversity_index=1.0,
    )


def test_single_validator_is_fully_concentrated():
    [result] = compute_validator_diversity(shares(7, [42]))
    assert result.hhi == 1.0
    assert result.normalized_hhi == 1.0
    assert result.diversity_index == 0.0
    assert result.top_k_share == 1.0


def test_uneven_split_metrics():
    [result] = compute_validator_diversity(shares(3, [60, 20, 10, 10]), top_k=1)
    assert result.hhi == pytest.approx(0.42)
    assert result.normalized_hhi == pytest.approx((0.42 - 0.25) / 0.75)
    assert result.diversity_index == pytest.approx(1 - (0.42 - 0.25) / 0.75)
    assert result.top_k_share == pytest.approx(0.6)


def test_zero_stake_validator_counts_towards_concentration():
    [result] = compute_validator_diversity(shares(2, [50, 50, 0]))
    assert result.validator_count == 3
    assert result.hhi == pytest.approx(0.5)
    assert result.normalized_hhi == pytest.approx(0.25)


def test_top_k_larger_than_validator_count_caps_at_one():
    [result] = compute_validator_diversity(shares(4, [3, 1]), top_k=10)
    assert result.top_k_share == 1.0


def test_ranking_most_diverse_first_with_deterministic_ties():
    data = (
        shares(9, [90, 10])
        + shares(5, [50, 50])
        + shares(2, [10, 10])
        + shares(8, [40, 30, 30])
    )
    results = compute_validator_diversity(data, top_k=1)
    assert [(r.rank, r.netuid) for r in results] == [(1, 2), (2, 5), (3, 8), (4, 9)]
    assert compute_validator_diversity(list(reversed(data)), top_k=1) == results


def test_ties_on_diversity_break_by_top_k_share():
    # Both subnets are perfectly even (diversity 1.0) but subnet 6 spreads
    # stake over more validators, so its top-1 share is lower.
    results = compute_validator_diversity(shares(1, [5, 5]) + shares(6, [1, 1, 1, 1]), top_k=1)
    assert [r.netuid for r in results] == [6, 1]


def test_zero_total_stake_subnet_is_omitted():
    results = compute_validator_diversity(shares(1, [0, 0]) + shares(2, [1, 2]))
    assert [r.netuid for r in results] == [2]
    assert results[0].rank == 1


def test_empty_input_returns_empty_list():
    assert compute_validator_diversity([]) == []


def test_accepts_generators_and_float_stakes():
    results = compute_validator_diversity(s for s in shares(1, [0.5, 1.5]))
    assert results[0].total_stake == 2.0
    assert results[0].hhi == pytest.approx(0.625)


@pytest.mark.parametrize(
    "bad, error",
    [
        (StakeShare(-1, "hk", 1), ValueError),
        (StakeShare(True, "hk", 1), ValueError),
        (StakeShare(1, "", 1), ValueError),
        (StakeShare(1, "hk", -1), ValueError),
        (StakeShare(1, "hk", math.nan), ValueError),
        (StakeShare(1, "hk", math.inf), ValueError),
        (StakeShare(1, "hk", "10"), TypeError),
        (StakeShare(1, "hk", True), TypeError),
        (("1", "hk", 1), TypeError),
    ],
)
def test_rejects_malformed_shares(bad, error):
    with pytest.raises(error):
        compute_validator_diversity([bad])


def test_rejects_duplicate_validator_on_same_subnet():
    with pytest.raises(ValueError, match="duplicate validator hk on subnet 1"):
        compute_validator_diversity([StakeShare(1, "hk", 1), StakeShare(1, "hk", 2)])


def test_same_hotkey_on_different_subnets_is_allowed():
    results = compute_validator_diversity([StakeShare(1, "hk", 1), StakeShare(2, "hk", 2)])
    assert sorted(r.netuid for r in results) == [1, 2]


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        compute_validator_diversity(shares(1, [1]), top_k=top_k)


def test_format_table_is_aligned_and_ranked():
    results = compute_validator_diversity(shares(12, [9000, 1000]) + shares(3, [25, 25, 25, 25]))
    assert format_diversity_table(results) == (
        "Rank  Netuid  Validators  Total stake  HHI     Norm HHI  Top-k share  Diversity\n"
        "----  ------  ----------  -----------  ------  --------  -----------  ---------\n"
        "   1       3           4       100.00  0.2500    0.0000       75.00%     1.0000\n"
        "   2      12           2    10,000.00  0.8200    0.6400      100.00%     0.3600\n"
    )


def test_format_table_empty():
    assert format_diversity_table([]) == "No subnets with stake to rank.\n"


def test_format_table_is_deterministic_regardless_of_input_order():
    results = compute_validator_diversity(shares(1, [1, 3]) + shares(2, [2, 2]))
    assert format_diversity_table(list(reversed(results))) == format_diversity_table(results)
