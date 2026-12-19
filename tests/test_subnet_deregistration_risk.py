import math

import pytest

from subnet_upgrade_radar.subnet_deregistration_risk import (
    IMMUNITY_WATCH_BLOCKS,
    LOW_ACTIVE_UIDS,
    SubnetRiskAssessment,
    SubnetRiskSnapshot,
    assess_deregistration_risk,
)

BLOCK = 5_000_000


def snap(netuid, price, *, immunity_end=0, uids=256):
    return SubnetRiskSnapshot(
        netuid=netuid, immunity_end_block=immunity_end, ema_price=price, active_uids=uids
    )


def tiers(result):
    return {a.netuid: a.tier for a in result}


def test_ranks_exposed_subnets_by_ema_price():
    snaps = [snap(n, 0.1 * n) for n in range(1, 13)]
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    assert [a.netuid for a in result] == list(range(1, 13))
    assert [a.risk_rank for a in result] == list(range(1, 13))
    assert [a.price_rank for a in result] == list(range(1, 13))
    assert tiers(result) == {
        1: "critical",
        2: "elevated",
        3: "elevated",
        **{n: "watch" for n in range(4, 11)},
        11: "safe",
        12: "safe",
    }
    assert result[0] == SubnetRiskAssessment(
        netuid=1,
        tier="critical",
        risk_rank=1,
        price_rank=1,
        blocks_until_exposed=0,
        reasons=(
            "EMA price rank 1 of 12 exposed",
            "lowest EMA price: next pruning candidate",
        ),
    )


def test_immune_subnet_is_not_pruning_candidate_even_if_cheapest():
    snaps = [
        snap(7, 0.001, immunity_end=BLOCK + IMMUNITY_WATCH_BLOCKS + 1),
        snap(8, 0.5),
        snap(9, 0.9),
    ]
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    assert tiers(result) == {8: "critical", 9: "elevated", 7: "safe"}
    immune = result[-1]
    assert immune.netuid == 7
    assert immune.price_rank is None
    assert immune.blocks_until_exposed == IMMUNITY_WATCH_BLOCKS + 1
    assert immune.reasons == (f"immune for {IMMUNITY_WATCH_BLOCKS + 1} more blocks",)


def test_immunity_ending_soon_is_watched():
    soon = snap(4, 2.0, immunity_end=BLOCK + IMMUNITY_WATCH_BLOCKS)
    result = assess_deregistration_risk([soon], current_block=BLOCK)
    assert result[0].tier == "watch"
    assert result[0].blocks_until_exposed == IMMUNITY_WATCH_BLOCKS
    assert result[0].reasons == (f"immunity ends in {IMMUNITY_WATCH_BLOCKS} blocks",)


def test_immunity_end_block_equal_to_current_block_is_exposed():
    result = assess_deregistration_risk(
        [snap(3, 1.0, immunity_end=BLOCK)], current_block=BLOCK
    )
    assert result[0].tier == "critical"
    assert result[0].price_rank == 1
    assert result[0].blocks_until_exposed == 0


def test_low_active_uids_escalates_one_tier_but_not_to_critical():
    snaps = [snap(n, 0.1 * n) for n in range(1, 13)]
    snaps[2] = snap(3, 0.3, uids=LOW_ACTIVE_UIDS - 1)  # elevated stays elevated
    snaps[4] = snap(5, 0.5, uids=0)  # watch -> elevated
    snaps[11] = snap(12, 1.2, uids=1)  # safe -> watch
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    t = tiers(result)
    assert t[3] == "elevated"
    assert t[5] == "elevated"
    assert t[12] == "watch"
    assert t[11] == "safe"
    assert [a.tier for a in result].count("critical") == 1
    by_netuid = {a.netuid: a for a in result}
    assert by_netuid[5].reasons == ("EMA price rank 5 of 12 exposed", "only 0 active UIDs")


def test_active_uid_threshold_is_exclusive():
    snaps = [snap(n, 0.1 * n) for n in range(1, 12)]
    snaps[10] = snap(11, 1.1, uids=LOW_ACTIVE_UIDS)
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    assert tiers(result)[11] == "safe"


def test_output_ordered_by_tier_then_exposure():
    snaps = [snap(n, 0.1 * n) for n in range(1, 12)]
    snaps.append(snap(20, 0.01, immunity_end=BLOCK + 10))
    snaps.append(snap(21, 0.01, immunity_end=BLOCK + 5))
    snaps.append(snap(22, 0.01, immunity_end=BLOCK + 10**6))
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    order = [a.netuid for a in result]
    assert order == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 20, 11, 22]
    assert [a.risk_rank for a in result] == list(range(1, 15))


def test_price_ties_broken_by_active_uids_then_netuid():
    snaps = [snap(9, 1.0, uids=100), snap(4, 1.0, uids=200), snap(2, 1.0, uids=200)]
    result = assess_deregistration_risk(snaps, current_block=BLOCK)
    assert [(a.netuid, a.price_rank) for a in result] == [(9, 1), (2, 2), (4, 3)]


def test_deterministic_regardless_of_input_order():
    snaps = [snap(n, (n * 37 % 11) / 10, uids=n * 7 % 40) for n in range(15)]
    first = assess_deregistration_risk(snaps, current_block=BLOCK)
    second = assess_deregistration_risk(list(reversed(snaps)), current_block=BLOCK)
    assert first == second


def test_accepts_generator_and_integer_price():
    result = assess_deregistration_risk((s for s in [snap(1, 2)]), current_block=0)
    assert result[0].tier == "critical"


def test_empty_input_returns_empty_list():
    assert assess_deregistration_risk([], current_block=BLOCK) == []


def test_current_block_is_keyword_only():
    with pytest.raises(TypeError):
        assess_deregistration_risk([], BLOCK)


@pytest.mark.parametrize("block", [-1, True, 1.5, "100"])
def test_rejects_invalid_current_block(block):
    with pytest.raises((TypeError, ValueError)):
        assess_deregistration_risk([], current_block=block)


def test_rejects_duplicate_netuid():
    with pytest.raises(ValueError, match="duplicate netuid 1"):
        assess_deregistration_risk([snap(1, 1.0), snap(1, 2.0)], current_block=BLOCK)


def test_rejects_non_snapshot_items():
    with pytest.raises(TypeError):
        assess_deregistration_risk([{"netuid": 1}], current_block=BLOCK)


@pytest.mark.parametrize(
    "bad",
    [
        snap(-1, 1.0),
        snap(1, -0.1),
        snap(1, math.nan),
        snap(1, math.inf),
        snap(1, True),
        snap(1, "1.0"),
        snap(1, 1.0, uids=-5),
        snap(1, 1.0, uids=2.0),
        snap(1, 1.0, immunity_end=-1),
    ],
)
def test_rejects_invalid_snapshot_fields(bad):
    with pytest.raises((TypeError, ValueError)):
        assess_deregistration_risk([bad], current_block=BLOCK)


def test_snapshot_is_frozen():
    s = snap(1, 1.0)
    with pytest.raises(AttributeError):
        s.ema_price = 2.0
