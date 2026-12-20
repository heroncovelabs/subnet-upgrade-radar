from decimal import Decimal

import pytest

from subnet_upgrade_radar.coldkey_exposure_summarizer import (
    ColdkeyExposureSummary,
    SubnetExposure,
    summarizeColdkeyExposure,
)


def holding(coldkey, netuid, stake):
    return {"coldkey": coldkey, "netuid": netuid, "stake": stake}


def test_empty_holdings_return_empty_list():
    assert summarizeColdkeyExposure([]) == []


def test_single_subnet_coldkey_is_critical():
    [summary] = summarizeColdkeyExposure([holding("ck-a", 3, 100)])
    assert summary == ColdkeyExposureSummary(
        coldkey="ck-a",
        total_stake=100.0,
        subnet_count=1,
        top_netuid=3,
        top_share=1.0,
        hhi=1.0,
        tier="critical",
        exposures=(SubnetExposure(netuid=3, stake=100.0, share=1.0),),
    )


def test_shares_hhi_and_exposure_order():
    [summary] = summarizeColdkeyExposure(
        [holding("ck-a", 1, 20), holding("ck-a", 2, 50), holding("ck-a", 3, 30)]
    )
    assert summary.total_stake == 100.0
    assert summary.subnet_count == 3
    assert summary.top_netuid == 2
    assert summary.top_share == 0.5
    assert summary.hhi == 0.38
    assert summary.tier == "concentrated"
    assert summary.exposures == (
        SubnetExposure(2, 50.0, 0.5),
        SubnetExposure(3, 30.0, 0.3),
        SubnetExposure(1, 20.0, 0.2),
    )


def test_positions_on_same_subnet_are_combined():
    [summary] = summarizeColdkeyExposure(
        [holding("ck-a", 1, 10), holding("ck-a", 1, 30), holding("ck-a", 2, 40)]
    )
    assert summary.subnet_count == 2
    assert summary.exposures == (SubnetExposure(1, 40.0, 0.5), SubnetExposure(2, 40.0, 0.5))
    assert summary.top_netuid == 1


@pytest.mark.parametrize(
    ("stakes", "tier"),
    [
        ([1, 1, 1, 1, 1], "diversified"),
        ([1, 1, 1, 1], "moderate"),
        ([49, 25, 26], "moderate"),
        ([2, 1, 1], "concentrated"),
        ([1, 1], "concentrated"),
        ([79, 21], "concentrated"),
        ([80, 20], "critical"),
    ],
)
def test_tier_boundaries(stakes, tier):
    holdings = [holding("ck", netuid, stake) for netuid, stake in enumerate(stakes)]
    [summary] = summarizeColdkeyExposure(holdings)
    assert summary.tier == tier


def test_zero_stake_coldkey_has_no_tier():
    [summary] = summarizeColdkeyExposure([holding("ck", 2, 0), holding("ck", 1, 0)])
    assert summary == ColdkeyExposureSummary(
        coldkey="ck",
        total_stake=0.0,
        subnet_count=2,
        top_netuid=None,
        top_share=0.0,
        hhi=0.0,
        tier="none",
        exposures=(SubnetExposure(1, 0.0, 0.0), SubnetExposure(2, 0.0, 0.0)),
    )


def test_summaries_ordered_by_total_then_coldkey():
    summaries = summarizeColdkeyExposure(
        [
            holding("ck-b", 1, 10),
            holding("ck-c", 1, 50),
            holding("ck-a", 2, 10),
        ]
    )
    assert [s.coldkey for s in summaries] == ["ck-c", "ck-a", "ck-b"]


def test_result_is_independent_of_input_order():
    holdings = [
        holding("ck-a", 1, 1),
        holding("ck-a", 2, 2),
        holding("ck-b", 4, 3),
        holding("ck-a", 3, 3),
        holding("ck-b", 5, 3),
    ]
    assert summarizeColdkeyExposure(holdings) == summarizeColdkeyExposure(holdings[::-1])


def test_shares_are_rounded():
    [summary] = summarizeColdkeyExposure([holding("ck", n, 1) for n in range(3)])
    assert summary.top_share == 0.333333
    assert summary.hhi == 0.333333
    assert [e.netuid for e in summary.exposures] == [0, 1, 2]


def test_accepts_decimal_string_and_float_stakes():
    [summary] = summarizeColdkeyExposure(
        [holding("ck", 1, Decimal("0.1")), holding("ck", 2, " 0.2 "), holding("ck", 3, 0.7)]
    )
    assert summary.top_netuid == 3
    assert summary.exposures[1] == SubnetExposure(2, 0.2, 0.2)


def test_accepts_generator_input():
    summaries = summarizeColdkeyExposure(holding("ck", n, 1) for n in range(2))
    assert summaries[0].subnet_count == 2


def test_coldkey_whitespace_is_stripped():
    [summary] = summarizeColdkeyExposure([holding(" ck ", 1, 1), holding("ck", 2, 1)])
    assert summary.coldkey == "ck"
    assert summary.subnet_count == 2


@pytest.mark.parametrize("holdings", [None, 5, "ck", {"coldkey": "ck"}])
def test_rejects_non_iterable_holdings(holdings):
    with pytest.raises(TypeError):
        summarizeColdkeyExposure(holdings)


def test_rejects_non_mapping_record():
    with pytest.raises(TypeError):
        summarizeColdkeyExposure([("ck", 1, 1)])


@pytest.mark.parametrize("missing", ["coldkey", "netuid", "stake"])
def test_rejects_missing_field(missing):
    record = holding("ck", 1, 1)
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        summarizeColdkeyExposure([record])


@pytest.mark.parametrize("coldkey", ["", "   ", None, 7])
def test_rejects_invalid_coldkey(coldkey):
    with pytest.raises(ValueError):
        summarizeColdkeyExposure([holding(coldkey, 1, 1)])


@pytest.mark.parametrize("netuid", [-1, 1.0, True, "1", None])
def test_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError):
        summarizeColdkeyExposure([holding("ck", netuid, 1)])


@pytest.mark.parametrize("stake", [True, None, [1]])
def test_rejects_badly_typed_stake(stake):
    with pytest.raises(TypeError):
        summarizeColdkeyExposure([holding("ck", 1, stake)])


@pytest.mark.parametrize(
    "stake", [-1, float("nan"), float("inf"), Decimal("NaN"), "abc", "-0.5", "Infinity"]
)
def test_rejects_invalid_stake_value(stake):
    with pytest.raises(ValueError):
        summarizeColdkeyExposure([holding("ck", 1, stake)])
