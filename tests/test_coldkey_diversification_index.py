import math
from decimal import Decimal

import pytest

from subnet_upgrade_radar.coldkey_diversification_index import (
    ColdkeyDiversificationReport,
    SubnetShare,
    computeColdkeyDiversification,
)


def test_single_subnet_is_fully_concentrated():
    report = computeColdkeyDiversification({7: 250})
    assert report == ColdkeyDiversificationReport(
        total_stake=250.0,
        subnet_count=1,
        hhi=1.0,
        effective_count=1.0,
        entropy=0.0,
        entropy_effective_count=1.0,
        evenness=0.0,
        diversification_index=0.0,
        shares=(SubnetShare(7, 250.0, 1.0),),
    )
    assert math.copysign(1.0, report.entropy) == 1.0


def test_equal_split_reaches_maximum_diversification():
    report = computeColdkeyDiversification({1: 10, 2: 10, 3: 10, 4: 10})
    assert report.subnet_count == 4
    assert report.hhi == 0.25
    assert report.effective_count == 4.0
    assert report.entropy == 2.0
    assert report.entropy_effective_count == 4.0
    assert report.evenness == 1.0
    assert report.diversification_index == 0.75
    assert [s.share for s in report.shares] == [0.25] * 4


def test_uneven_split_measures():
    report = computeColdkeyDiversification(
        [{"netuid": 1, "stake": 75}, {"netuid": 2, "stake": 25}]
    )
    assert report.total_stake == 100.0
    assert report.hhi == 0.625
    assert report.effective_count == 1.6
    expected_entropy = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert report.entropy == round(expected_entropy, 6)
    assert report.entropy_effective_count == round(2**expected_entropy, 6)
    assert report.evenness == round(expected_entropy, 6)
    assert report.diversification_index == 0.375
    assert report.shares == (SubnetShare(1, 75.0, 0.75), SubnetShare(2, 25.0, 0.25))


def test_entropy_count_lies_between_inverse_hhi_and_subnet_count():
    report = computeColdkeyDiversification({1: 50, 2: 30, 3: 15, 4: 5})
    assert report.effective_count <= report.entropy_effective_count <= report.subnet_count
    assert 0.0 < report.evenness < 1.0


def test_positions_on_same_subnet_are_summed():
    report = computeColdkeyDiversification(
        [
            {"netuid": 3, "stake": 10},
            {"netuid": 3, "stake": 30},
            {"netuid": 9, "stake": 40},
        ]
    )
    assert report.subnet_count == 2
    assert report.shares == (SubnetShare(3, 40.0, 0.5), SubnetShare(9, 40.0, 0.5))
    assert report.effective_count == 2.0
    assert report.entropy == 1.0


def test_shares_ordered_by_stake_then_netuid():
    report = computeColdkeyDiversification({5: 10, 2: 30, 8: 10, 1: 50})
    assert [s.netuid for s in report.shares] == [1, 2, 5, 8]


def test_report_is_independent_of_input_order():
    records = [
        {"netuid": 4, "stake": "1.5"},
        {"netuid": 0, "stake": 2},
        {"netuid": 11, "stake": Decimal("0.5")},
        {"netuid": 4, "stake": 0.25},
    ]
    assert computeColdkeyDiversification(records) == computeColdkeyDiversification(
        list(reversed(records))
    )


def test_accepts_decimal_string_and_float_stakes():
    report = computeColdkeyDiversification({1: Decimal("0.1"), 2: " 0.1 ", 3: 0.2})
    assert report.subnet_count == 3
    assert report.shares[0] == SubnetShare(3, 0.2, 0.5)
    assert report.hhi == 0.375


def test_zero_stake_subnets_are_ignored():
    report = computeColdkeyDiversification({1: 100, 2: 0, 3: "0"})
    assert report.subnet_count == 1
    assert report.shares == (SubnetShare(1, 100.0, 1.0),)
    assert report.diversification_index == 0.0


@pytest.mark.parametrize("holdings", [{}, [], {1: 0, 2: 0.0}, iter([])])
def test_empty_or_all_zero_holdings_yield_zero_report(holdings):
    report = computeColdkeyDiversification(holdings)
    assert report == ColdkeyDiversificationReport(
        total_stake=0.0,
        subnet_count=0,
        hhi=0.0,
        effective_count=0.0,
        entropy=0.0,
        entropy_effective_count=0.0,
        evenness=0.0,
        diversification_index=0.0,
        shares=(),
    )


def test_tiny_dust_position_keeps_measures_bounded():
    report = computeColdkeyDiversification({1: 10**12, 2: 1})
    assert report.subnet_count == 2
    assert report.hhi == 1.0
    assert 1.0 <= report.effective_count < 1.000001
    assert 0.0 <= report.entropy < 0.000001
    assert 0.0 <= report.evenness <= 1.0


@pytest.mark.parametrize("holdings", ["1:10", b"x", 42, None, [5]])
def test_rejects_unsupported_input_shapes(holdings):
    with pytest.raises(TypeError):
        computeColdkeyDiversification(holdings)


@pytest.mark.parametrize("stake", [True, None, [1], object()])
def test_rejects_badly_typed_stakes(stake):
    with pytest.raises(TypeError):
        computeColdkeyDiversification({1: stake})


@pytest.mark.parametrize(
    "stake", [-1, float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity"), "abc", "-0.5"]
)
def test_rejects_invalid_stake_values(stake):
    with pytest.raises(ValueError):
        computeColdkeyDiversification({1: stake})


@pytest.mark.parametrize("netuid", [-1, True, "1", 1.0, None])
def test_rejects_invalid_netuids(netuid):
    with pytest.raises(ValueError):
        computeColdkeyDiversification([{"netuid": netuid, "stake": 1}])


@pytest.mark.parametrize("record", [{"stake": 1}, {"netuid": 1}])
def test_rejects_positions_missing_fields(record):
    with pytest.raises(ValueError):
        computeColdkeyDiversification([record])


def test_report_is_frozen():
    report = computeColdkeyDiversification({1: 1})
    with pytest.raises(AttributeError):
        report.hhi = 0.5  # type: ignore[misc]
