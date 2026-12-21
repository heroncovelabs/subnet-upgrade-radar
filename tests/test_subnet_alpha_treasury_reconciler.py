"""Tests for the epoch-level subnet alpha treasury reconciler."""

import decimal
import json
import math
from dataclasses import FrozenInstanceError, fields
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.subnet_alpha_treasury_reconciler import (
    DEFAULT_OWNER_CUT,
    DEFAULT_SLOT_COUNT,
    EpochTreasuryReconciliation,
    RecycledAlphaSummary,
    SubnetTreasurySummary,
    reconcile_epoch,
    reconcile_treasury,
    summarize_recycled_alpha,
)


def rec(netuid=1, epoch=0, alpha_out=1000, **extra):
    return {"netuid": netuid, "epoch": epoch, "alpha_out": alpha_out, **extra}


# ---------------------------------------------------------------------------
# Defaults and public constants
# ---------------------------------------------------------------------------


def test_public_constants():
    assert DEFAULT_OWNER_CUT == Fraction(18, 100)
    assert isinstance(DEFAULT_OWNER_CUT, Fraction)
    assert DEFAULT_SLOT_COUNT == 5


def test_default_owner_cut_and_even_five_way_split():
    # One epoch of 1000 rao with the default 18% owner cut and 5 equal miners.
    result = reconcile_epoch(rec(alpha_out=1000))
    assert result == EpochTreasuryReconciliation(
        netuid=1,
        epoch=0,
        alpha_out=1000,
        alpha_in=0,
        burned=0,
        raw_owner_cut=180,
        owner_lock_accrual=90,
        gamma_split=90,
        dividends_pool=820,
        miner_payouts=(164, 164, 164, 164, 164),
        miner_total=820,
        miner_recycled=0,
        recycled_alpha=0,
        total_in=1000,
        total_out=1000,
        locked_alpha=90,
        circulating_alpha=1000,
    )


def test_default_owner_cut_uses_exact_integer_arithmetic_regardless_of_context():
    # 1000 * 18 / 100 == 180 exactly even after the caller lowers precision.
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        result = reconcile_epoch(rec(alpha_out=1000))
    assert result.raw_owner_cut == 180
    assert result.owner_lock_accrual == 90
    assert result.dividends_pool == 820
    assert result.miner_recycled == 0


def test_default_owner_cut_floors_to_zero_for_small_emission():
    result = reconcile_epoch(rec(alpha_out=5))
    assert result.raw_owner_cut == 0
    assert result.owner_lock_accrual == 0
    assert result.gamma_split == 0
    assert result.dividends_pool == 5
    assert result.miner_payouts == (1, 1, 1, 1, 1)
    assert result.miner_recycled == 0
    assert result.total_in == result.total_out == 5


def test_default_owner_cut_floors_the_cut_without_losing_alpha():
    # floor(7 * 0.18) == floor(1.26) == 1
    result = reconcile_epoch(rec(alpha_out=7))
    assert result.raw_owner_cut == 1
    assert result.owner_lock_accrual == 1
    assert result.gamma_split == 0
    assert result.dividends_pool == 6
    assert sum(result.miner_payouts) + result.miner_recycled == 6
    assert result.total_in == result.total_out == 7


def test_odd_owner_cut_floors_the_gamma_half():
    # 999 * 0.18 == 179.82 -> 179; Gamma split floor(179 * 0.5) == 89
    result = reconcile_epoch(rec(alpha_out=999))
    assert result.raw_owner_cut == 179
    assert result.gamma_split == 89
    assert result.owner_lock_accrual == 90
    assert result.gamma_split + result.owner_lock_accrual == result.raw_owner_cut
    assert result.dividends_pool == 999 - 179
    assert result.miner_payouts == (164, 164, 164, 164, 164)
    assert result.miner_recycled == 0
    assert result.circulating_alpha == 999


# ---------------------------------------------------------------------------
# Owner lock accrual and the Gamma split
# ---------------------------------------------------------------------------


def test_full_owner_cut_sends_everything_to_lock_and_gamma():
    result = reconcile_epoch(rec(alpha_out=100, owner_cut=1))
    assert result.raw_owner_cut == 100
    assert result.owner_lock_accrual == 50
    assert result.gamma_split == 50
    assert result.dividends_pool == 0
    assert result.miner_payouts == (0, 0, 0, 0, 0)
    assert result.recycled_alpha == 0


def test_small_owner_cut_below_one_half_rao_rounds_to_zero():
    # 5 * 0.05 == 0.25 -> 0 rao withheld
    result = reconcile_epoch(rec(alpha_out=5, owner_cut="0.05"))
    assert result.raw_owner_cut == 0
    assert result.owner_lock_accrual == 0
    assert result.gamma_split == 0
    assert result.dividends_pool == 5


def test_owner_cut_accepts_decimal_float_and_string_forms():
    expected = reconcile_epoch(rec(alpha_out=1000, owner_cut=0.25))
    assert reconcile_epoch(rec(alpha_out=1000, owner_cut=Decimal("0.25"))) == expected
    assert reconcile_epoch(rec(alpha_out=1000, owner_cut=" 0.250 ")) == expected
    assert expected.owner_lock_accrual == 125
    assert expected.owner_lock_accrual == 125
    assert expected.gamma_split == 125


def test_integer_owner_cut_is_accepted():
    result = reconcile_epoch(rec(alpha_out=1000, owner_cut=1))
    assert result.raw_owner_cut == 1000
    result = reconcile_epoch(rec(alpha_out=1000, owner_cut="1"))
    assert result.raw_owner_cut == 1000


def test_owner_share_alias_matches_owner_cut():
    assert reconcile_epoch(rec(alpha_out=1000, owner_share=0.25)) == reconcile_epoch(
        rec(alpha_out=1000, owner_cut=0.25)
    )


def test_owner_cut_key_takes_precedence_over_owner_share():
    result = reconcile_epoch(rec(alpha_out=1000, owner_cut=0.25, owner_share=0.5))
    assert result.raw_owner_cut == 250


# ---------------------------------------------------------------------------
# Validator dividends pool
# ---------------------------------------------------------------------------


def test_alpha_in_feeds_the_validator_dividends_pool():
    result = reconcile_epoch(rec(alpha_out=1000, alpha_in=400, owner_cut=0.2))
    assert result.raw_owner_cut == 200
    assert result.owner_lock_accrual == 100
    assert result.gamma_split == 100
    assert result.dividends_pool == 1200
    assert result.miner_total == 1200
    assert result.miner_recycled == 0
    assert result.total_in == 1400
    assert result.total_out == 1400


def test_alpha_in_is_not_subject_to_the_owner_cut():
    # The owner keeps 20% of alpha_out only; alpha_in goes fully to dividends.
    without_in = reconcile_epoch(rec(alpha_out=1000, owner_cut=0.2))
    with_in = reconcile_epoch(rec(alpha_out=1000, alpha_in=500, owner_cut=0.2))
    assert with_in.raw_owner_cut == without_in.raw_owner_cut
    assert with_in.owner_lock_accrual == without_in.owner_lock_accrual
    assert with_in.gamma_split == without_in.gamma_split
    assert with_in.dividends_pool == without_in.dividends_pool + 500


def test_alpha_recycled_alias_matches_alpha_in():
    assert reconcile_epoch(rec(alpha_out=1000, alpha_recycled=400)) == reconcile_epoch(
        rec(alpha_out=1000, alpha_in=400)
    )


def test_alpha_in_key_takes_precedence_over_alpha_recycled():
    result = reconcile_epoch(rec(alpha_out=1000, alpha_in=100, alpha_recycled=900, owner_cut=0.2))
    assert result.alpha_in == 100
    assert result.dividends_pool == 900


# ---------------------------------------------------------------------------
# Miner payouts and recycled alpha
# ---------------------------------------------------------------------------


def test_even_default_split_with_alpha_in():
    result = reconcile_epoch(rec(alpha_out=1000, alpha_in=400, owner_cut=0.2))
    assert result.dividends_pool == 1200
    assert result.miner_payouts == (240, 240, 240, 240, 240)
    assert result.miner_total == 1200
    assert result.miner_recycled == 0
    assert result.recycled_alpha == 0


def test_miner_payout_remainder_is_recycled():
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=1, owner_cut=0.2))
    # pool = 81; 81 // 5 == 16 each, remainder 1 recycled
    assert result.dividends_pool == 81
    assert result.miner_payouts == (16, 16, 16, 16, 16)
    assert result.miner_total == 80
    assert result.miner_recycled == 1
    assert result.recycled_alpha == 1
    assert result.total_in == result.total_out == 101
    assert result.circulating_alpha == 100


def test_weighted_payouts_round_each_slot_down():
    result = reconcile_epoch(
        rec(alpha_out=1000, alpha_in=400, owner_cut=0.2, weights=(1, 1, 2, 0))
    )
    assert result.dividends_pool == 1200
    assert result.miner_payouts == (300, 300, 600, 0)
    assert result.miner_total == 1200
    assert result.miner_recycled == 0
    assert result.recycled_alpha == 0


def test_weighted_payouts_recycle_the_rounding_remainder():
    # pool = 101, weights (1, 1, 1) -> 33 each, 2 recycled
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=21, owner_cut=0.2, weights=[1, 1, 1]))
    assert result.dividends_pool == 101
    assert result.miner_payouts == (33, 33, 33)
    assert result.miner_total == 99
    assert result.miner_recycled == 2
    assert result.recycled_alpha == 2
    assert result.total_out == result.total_in == 121
    assert result.circulating_alpha == 119


def test_miner_weights_alias_matches_weights():
    assert reconcile_epoch(rec(alpha_out=1000, miner_weights=(3, 1))) == reconcile_epoch(
        rec(alpha_out=1000, weights=(3, 1))
    )


def test_all_zero_weights_recycle_the_whole_pool_and_alpha_in():
    result = reconcile_epoch(rec(alpha_out=1000, alpha_in=400, owner_cut=0.2, weights=(0, 0, 0)))
    assert result.dividends_pool == 1200
    assert result.miner_payouts == (0, 0, 0)
    assert result.miner_total == 0
    assert result.miner_recycled == 1200
    assert result.recycled_alpha == 1200
    assert result.total_in == result.total_out == 1400
    # owner lock 100 and gamma 100 stay in their treasuries; alpha_out flows
    # 800 -> recycled and alpha_in 400 -> recycled, leaving 200 circulating.
    assert result.circulating_alpha == 200


def test_empty_weights_recycle_the_entire_pool():
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=21, owner_cut=0.2, weights=[]))
    assert result.miner_payouts == ()
    assert result.miner_total == 0
    assert result.miner_recycled == 101
    assert result.recycled_alpha == 101


def test_single_weight_slot_gets_the_whole_pool():
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=21, owner_cut=0.2, weights=[7]))
    assert result.miner_payouts == (101,)
    assert result.miner_recycled == 0


def test_explicit_burn_adds_to_recycled_alpha():
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=1, owner_cut=0.2, burned=30))
    assert result.burned == 30
    assert result.dividends_pool == 81
    assert result.miner_recycled == 1
    assert result.recycled_alpha == 31
    assert result.total_in == result.total_out == 101
    # circulating = total_in 101 - recycled_alpha 31 = 70: miners 80, owner lock
    # 10, gamma 10 add back to 100 alpha_out; alpha_in 1 was recycled with the
    # miner remainder 1, and 30 was burned.
    assert result.circulating_alpha == 70


def test_burn_is_not_limited_by_the_epoch_emission():
    result = reconcile_epoch(rec(alpha_out=10, burned=500))
    assert result.burned == 500
    assert result.recycled_alpha == 500 + result.miner_recycled
    # total_in 10 minus recycled 504 = -494: more is burned than the epoch holds.
    assert result.circulating_alpha == -494
    assert result.total_out == 10


def test_zero_alpha_epoch_is_completely_empty():
    result = reconcile_epoch(rec(alpha_out=0))
    assert result.raw_owner_cut == 0
    assert result.owner_lock_accrual == 0
    assert result.gamma_split == 0
    assert result.dividends_pool == 0
    assert result.miner_payouts == (0, 0, 0, 0, 0)
    assert result.recycled_alpha == 0
    assert result.total_in == result.total_out == 0
    assert result.locked_alpha == 0
    assert result.circulating_alpha == 0


# ---------------------------------------------------------------------------
# Conservation identities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alpha_out", "alpha_in", "burned", "owner_cut", "weights"),
    [
        (0, 0, 0, 0.1, None),
        (1, 0, 0, 0.18, None),
        (7, 3, 0, 0.18, None),
        (999, 123, 5, 0.18, (1, 2, 3, 4, 5, 6, 7)),
        (1000, 400, 0, 0.2, (1, 1, 2, 0)),
        (1000, 400, 0, 0.2, (0, 0)),
        (1000, 400, 0, 0.2, ()),
        (10**24 + 7, 10**18 + 3, 10**6, "0.3333", (3, 1, 4, 1, 5, 9, 2, 6)),
        (123_456_789, 98_765_431, 1_000_000, 0.5, (65535, 65535, 0)),
    ],
)
def test_every_rao_is_accounted_for(alpha_out, alpha_in, burned, owner_cut, weights):
    extras = {"alpha_in": alpha_in, "burned": burned, "owner_cut": owner_cut}
    if weights is not None:
        extras["weights"] = weights
    result = reconcile_epoch(rec(alpha_out=alpha_out, **extras))
    withheld = result.owner_lock_accrual + result.gamma_split
    assert withheld == result.raw_owner_cut
    assert result.raw_owner_cut <= alpha_out
    assert result.dividends_pool == alpha_out + alpha_in - result.raw_owner_cut
    assert result.miner_total == sum(result.miner_payouts)
    assert result.miner_total + result.miner_recycled == result.dividends_pool
    assert result.recycled_alpha == result.miner_recycled + result.burned
    assert result.total_in == alpha_out + alpha_in
    assert result.total_out == alpha_out + alpha_in
    assert result.total_in == result.total_out
    assert result.circulating_alpha == alpha_out + alpha_in - result.recycled_alpha


def test_exact_integer_arithmetic_for_huge_values():
    alpha_out = 10**30 + 12345
    result = reconcile_epoch(rec(alpha_out=alpha_out, owner_cut="0.3333333333"))
    assert result.raw_owner_cut == alpha_out * 3333333333 // 10**10
    assert isinstance(result.dividends_pool, int)
    assert result.dividends_pool == alpha_out - result.raw_owner_cut
    assert sum(result.miner_payouts) + result.miner_recycled == result.dividends_pool


def test_sums_never_exceed_the_pool_for_many_weight_profiles():
    for size in range(1, 12):
        weights = tuple(range(1, size + 1))
        for alpha_out in (0, 1, 2, 3, 17, 101, 9999):
            result = reconcile_epoch(rec(alpha_out=alpha_out, owner_cut=0.2, weights=weights))
            assert result.miner_total <= result.dividends_pool
            assert result.dividends_pool - result.miner_total < max(sum(weights), 1)


# ---------------------------------------------------------------------------
# Running owner lock and circulating alpha
# ---------------------------------------------------------------------------


def test_running_locked_alpha_accumulates_across_epochs():
    results = reconcile_treasury([rec(epoch=0, alpha_out=1000), rec(epoch=1, alpha_out=999)])
    assert [r.locked_alpha for r in results] == [90, 180]
    assert [r.owner_lock_accrual for r in results] == [90, 90]
    assert [r.circulating_alpha for r in results] == [1000, 999]


def test_reconcile_epoch_accepts_a_prior_locked_amount():
    result = reconcile_epoch(rec(alpha_out=1000), prior_locked_alpha=50)
    assert result.owner_lock_accrual == 90
    assert result.locked_alpha == 140


def test_circulating_alpha_excludes_recycled_alpha():
    result = reconcile_epoch(rec(alpha_out=100, alpha_in=1, owner_cut=0.2, burned=30))
    # owner lock 10 + gamma 10 + miner payouts 80 == 100 alpha_out stay
    # circulating; alpha_in 1 is recycled with the burn 30 and the miner
    # remainder 1, so 101 - 31 == 70.
    assert result.circulating_alpha == 70
    # of the 101 alpha entered, 30 burned and the miner remainder 1 recycled.
    assert result.circulating_alpha == result.total_in - result.burned - result.miner_recycled


# ---------------------------------------------------------------------------
# reconcile_treasury ordering and aggregation
# ---------------------------------------------------------------------------


def test_empty_records_yield_empty_results():
    assert reconcile_treasury([]) == []
    assert reconcile_treasury(iter(())) == []


def test_accepts_generators_without_mutating_input():
    records = [rec(epoch=0, alpha_out=7), rec(epoch=1, alpha_out=10, alpha_in=3)]
    snapshot = [dict(record) for record in records]
    first = list(reconcile_treasury(iter(records)))
    second = reconcile_treasury(r for r in records)
    assert first == second
    assert records == snapshot


def test_results_are_ordered_by_netuid_then_epoch():
    records = [
        rec(netuid=3, epoch=2, alpha_out=10),
        rec(netuid=1, epoch=5, alpha_out=10),
        rec(netuid=3, epoch=1, alpha_out=10),
        rec(netuid=0, epoch=4, alpha_out=10),
    ]
    forward = reconcile_treasury(records)
    backward = reconcile_treasury(list(reversed(records)))
    keys = [(r.netuid, r.epoch) for r in forward]
    assert keys == [(0, 4), (1, 5), (3, 1), (3, 2)]
    assert forward == backward


def test_running_lock_is_per_subnet():
    records = [
        rec(netuid=1, epoch=0, alpha_out=1000),
        rec(netuid=2, epoch=0, alpha_out=1000),
        rec(netuid=1, epoch=1, alpha_out=1000),
        rec(netuid=2, epoch=1, alpha_out=1000),
    ]
    results = reconcile_treasury(records)
    by_key = {(r.netuid, r.epoch): r for r in results}
    assert by_key[(1, 0)].locked_alpha == 90
    assert by_key[(1, 1)].locked_alpha == 180
    assert by_key[(2, 0)].locked_alpha == 90
    assert by_key[(2, 1)].locked_alpha == 180


def test_epochs_need_not_be_contiguous_for_the_running_lock():
    results = reconcile_treasury([rec(epoch=100, alpha_out=1000), rec(epoch=3, alpha_out=1000)])
    assert [(r.epoch, r.locked_alpha) for r in results] == [(3, 90), (100, 180)]


def test_duplicate_subnet_epoch_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_treasury([rec(netuid=1, epoch=5), rec(netuid=1, epoch=5)])


def test_duplicate_subnet_epoch_is_rejected_across_aliases():
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_treasury(
            [rec(netuid=1, epoch=5, alpha_in=1), rec(netuid=1, epoch=5, alpha_recycled=2)]
        )


def test_same_epoch_on_different_subnets_is_fine():
    results = reconcile_treasury([rec(netuid=1, epoch=5), rec(netuid=2, epoch=5)])
    assert len(results) == 2


def test_each_validation_problem_is_reported_together():
    with pytest.raises(ValueError) as excinfo:
        reconcile_treasury(
            [
                rec(alpha_out=1),
                rec(alpha_out=-1),
                {"netuid": 1, "epoch": 2},
                rec(alpha_out=1, owner_cut=2),
            ]
        )
    message = str(excinfo.value)
    assert "record 1" in message
    assert "record 2" in message
    assert "record 3" in message
    assert "record 0" not in message


def test_validation_happens_before_any_partial_output():
    with pytest.raises(ValueError):
        reconcile_treasury([rec(alpha_out=1), "not a record"])


@pytest.mark.parametrize("bad", ["records", b"bytes", {"netuid": 1}, 42, None])
def test_non_iterable_record_collections_rejected(bad):
    with pytest.raises(TypeError):
        reconcile_treasury(bad)


@pytest.mark.parametrize("bad_record", [None, 3, "record", ["netuid", 1, 0, 1]])
def test_non_mapping_records_rejected(bad_record):
    with pytest.raises(ValueError, match="record 1"):
        reconcile_treasury([rec(), bad_record])


# ---------------------------------------------------------------------------
# summarize_recycled_alpha
# ---------------------------------------------------------------------------


def test_summary_groups_totals_per_subnet():
    records = [
        rec(netuid=2, epoch=0, alpha_out=100, alpha_in=1, owner_cut=0.2, burned=5),
        rec(netuid=1, epoch=0, alpha_out=1000),
        rec(netuid=2, epoch=1, alpha_out=101, alpha_in=2, owner_cut=0.2, burned=7),
    ]
    summary = summarize_recycled_alpha(records)
    assert isinstance(summary, RecycledAlphaSummary)
    assert [r.netuid for r in summary.reconciliations] == [1, 2, 2]
    assert [s.netuid for s in summary.subnets] == [1, 2]

    first = summary.subnets[1]
    assert first == SubnetTreasurySummary(
        netuid=2,
        epoch_count=2,
        first_epoch=0,
        last_epoch=1,
        alpha_out=201,
        alpha_in=3,
        owner_lock_accrual=10 + 10,
        gamma_split=10 + 10,
        dividends_pool=81 + 83,
        miner_total=80 + 80,
        burned=12,
        recycled_alpha=6 + 10,
        circulating_alpha=95 + 93,
        locked_alpha=20,
    )
    assert summary.subnets[0].locked_alpha == 90
    assert summary.total_recycled_alpha == 16
    assert summary.total_owner_lock_accrual == 20 + 90
    assert summary.total_gamma_split == 20 + 90


def test_summary_empty_input():
    summary = summarize_recycled_alpha([])
    assert summary == RecycledAlphaSummary(reconciliations=(), subnets=())
    assert summary.total_recycled_alpha == 0
    assert summary.total_owner_lock_accrual == 0
    assert summary.total_gamma_split == 0


def test_summary_reconciles_consistently_with_reconcile_treasury():
    records = [rec(epoch=0, alpha_out=17), rec(epoch=1, alpha_out=5, alpha_in=2)]
    summary = summarize_recycled_alpha(records)
    assert summary.reconciliations == tuple(reconcile_treasury(records))


def test_summary_carries_locked_alpha_forward_across_random_order():
    records = [
        rec(netuid=1, epoch=2, alpha_out=999),
        rec(netuid=1, epoch=0, alpha_out=999),
        rec(netuid=1, epoch=1, alpha_out=999),
    ]
    summary = summarize_recycled_alpha(records)
    assert [r.locked_alpha for r in summary.reconciliations] == [90, 180, 270]
    assert summary.subnets[0].locked_alpha == 270


# ---------------------------------------------------------------------------
# Determinism, immutability, and output shape
# ---------------------------------------------------------------------------


def test_result_is_deterministic_across_repeated_calls():
    records = [rec(alpha_out=1000, alpha_in=400, owner_cut=0.2)]
    first = reconcile_treasury(records)
    second = reconcile_treasury(records)
    assert first == second
    assert [tuple(r.__dict__.values()) for r in first] == [
        tuple(r.__dict__.values()) for r in second
    ]


def test_results_are_frozen():
    result = reconcile_epoch(rec())
    with pytest.raises(FrozenInstanceError):
        result.owner_lock_accrual = 0  # type: ignore[misc]


def test_dataclass_fields():
    assert [f.name for f in fields(EpochTreasuryReconciliation)] == [
        "netuid",
        "epoch",
        "alpha_out",
        "alpha_in",
        "burned",
        "raw_owner_cut",
        "owner_lock_accrual",
        "gamma_split",
        "dividends_pool",
        "miner_payouts",
        "miner_total",
        "miner_recycled",
        "recycled_alpha",
        "total_in",
        "total_out",
        "locked_alpha",
        "circulating_alpha",
    ]
    assert [f.name for f in fields(SubnetTreasurySummary)] == [
        "netuid",
        "epoch_count",
        "first_epoch",
        "last_epoch",
        "alpha_out",
        "alpha_in",
        "owner_lock_accrual",
        "gamma_split",
        "dividends_pool",
        "miner_total",
        "burned",
        "recycled_alpha",
        "circulating_alpha",
        "locked_alpha",
    ]


def test_mapping_records_need_not_be_dicts():
    record = MappingProxyType(rec(alpha_out=1000))
    assert reconcile_treasury([record]) == [reconcile_epoch(record)]


def test_extra_context_keys_are_ignored():
    result = reconcile_epoch(
        rec(alpha_out=1000, block=42, hotkey="hk", source="public repo", note="Graded")
    )
    assert result == reconcile_epoch(rec(alpha_out=1000))


def test_result_is_json_serializable():
    result = reconcile_epoch(rec(alpha_out=1000, alpha_in=400, owner_cut=0.2))
    payload = json.loads(
        json.dumps({**result.__dict__, "miner_payouts": list(result.miner_payouts)})
    )
    assert payload["miner_payouts"] == [240, 240, 240, 240, 240]
    assert payload["dividends_pool"] == 1200
    assert payload["recycled_alpha"] == 0


# ---------------------------------------------------------------------------
# Invalid-input edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"netuid": 1, "epoch": 0},
        {"netuid": 1, "alpha_out": 1},
        {"epoch": 0, "alpha_out": 1},
        {"netuid": 1, "epoch": 0, "alpha_recycled": 1},
    ],
)
def test_missing_required_keys_rejected(record):
    with pytest.raises(ValueError, match="missing"):
        reconcile_epoch(record)


@pytest.mark.parametrize("field", ["netuid", "epoch", "alpha_out", "alpha_in", "burned"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (False, TypeError),
        (1.0, TypeError),
        ("1", TypeError),
        (None, TypeError),
        (Decimal("1"), TypeError),
        (-1, ValueError),
    ],
)
def test_bad_integer_fields_rejected(field, value, error):
    record = rec(alpha_out=100, alpha_in=1, burned=1)
    record[field] = value
    with pytest.raises(error, match=field):
        reconcile_epoch(record)


def test_zero_is_valid_for_every_integer_field():
    result = reconcile_epoch({"netuid": 0, "epoch": 0, "alpha_out": 0, "alpha_in": 0, "burned": 0})
    assert (result.netuid, result.epoch, result.alpha_out) == (0, 0, 0)


def test_bad_alpha_out_is_identified_in_the_message():
    with pytest.raises(ValueError, match="alpha_out"):
        reconcile_epoch(rec(alpha_out=-5))


@pytest.mark.parametrize(
    "owner_cut",
    [0, "0", "0.0", -0.1, "-1", "1.0001", 1.01, Decimal("2"), "NaN", "Infinity",
     math.nan, math.inf, -math.inf, Decimal("NaN"), Decimal("Infinity"), "abc", "", "  "],
)
def test_invalid_owner_cut_rejected(owner_cut):
    with pytest.raises(ValueError, match="owner_cut"):
        reconcile_epoch(rec(alpha_out=100, owner_cut=owner_cut))


@pytest.mark.parametrize("owner_cut", [None, True, False, [0.1], {"value": 0.1}, object()])
def test_non_numeric_owner_cut_rejected(owner_cut):
    with pytest.raises(TypeError, match="owner_cut"):
        reconcile_epoch(rec(alpha_out=100, owner_cut=owner_cut))


def test_owner_cut_boundary_values_are_accepted():
    assert reconcile_epoch(rec(alpha_out=100, owner_cut="0.000000001")).raw_owner_cut == 0
    assert reconcile_epoch(rec(alpha_out=100, owner_cut=1)).raw_owner_cut == 100
    assert reconcile_epoch(rec(alpha_out=100, owner_cut=Decimal("1.0"))).raw_owner_cut == 100


@pytest.mark.parametrize(
    "bad_weights",
    ["123", b"123", {"a": 1}, 5, 1.5, True, (1, "2"), (1, 2.0), (1, None), (1, True)],
)
def test_bad_weights_rejected(bad_weights):
    with pytest.raises((TypeError, ValueError)):
        reconcile_epoch(rec(alpha_out=100, weights=bad_weights))


def test_negative_weights_rejected():
    with pytest.raises(ValueError, match=r"weights\[1\]"):
        reconcile_epoch(rec(alpha_out=100, weights=[1, -1, 2]))


def test_none_weights_are_rejected():
    with pytest.raises(TypeError, match="weights"):
        reconcile_epoch(rec(alpha_out=100, weights=None))


def test_non_mapping_record_rejected_by_reconcile_epoch():
    with pytest.raises(TypeError, match="mapping"):
        reconcile_epoch([("netuid", 1)])  # type: ignore[arg-type]


def test_bad_prior_locked_alpha_rejected():
    with pytest.raises(TypeError):
        reconcile_epoch(rec(), prior_locked_alpha=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reconcile_epoch(rec(), prior_locked_alpha=-1)


def test_default_owner_cut_is_never_mutated_by_callers():
    before = DEFAULT_OWNER_CUT
    reconcile_epoch(rec(alpha_out=1000, owner_cut=0.5))
    assert DEFAULT_OWNER_CUT == before == Fraction(18, 100)
