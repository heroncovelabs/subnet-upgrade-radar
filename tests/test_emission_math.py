from decimal import Decimal
from fractions import Fraction

import pytest

from subnet_upgrade_radar.emission_math import (
    U16_MAX,
    U64_MAX,
    compute_daily_alpha,
    compute_epoch_slot_rao,
    detect_legacy_u16_bug,
    normalize_emission_weights,
)

U16_FIVE = [13107, 13107, 13107, 13107, 13107]  # 5 * 13107 == 65535
U64_SIX = [U64_MAX // 6] * 5 + [U64_MAX - 5 * (U64_MAX // 6)]


def test_normalize_u16_five_slot_vector_is_exact():
    shares = normalize_emission_weights(U16_FIVE)
    assert shares == (Fraction(1, 5),) * 5
    assert sum(shares) == 1


def test_normalize_u64_six_slot_vector_sums_to_exactly_one():
    shares = normalize_emission_weights(U64_SIX)
    assert len(shares) == 6
    assert all(isinstance(share, Fraction) for share in shares)
    assert sum(shares) == 1


def test_normalize_accepts_tuple_and_partial_allocation():
    shares = normalize_emission_weights((65535, 0, 0, 0, 0))
    assert shares == (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    partial = normalize_emission_weights([1, 2, 3, 4, 5])
    assert sum(partial) == Fraction(15, U16_MAX)


def test_normalize_all_zero_weights_yields_zero_shares():
    assert normalize_emission_weights([0] * 6) == (Fraction(0),) * 6


def test_u64_scale_boundary_just_above_u16_total():
    shares = normalize_emission_weights([U16_MAX, 1, 0, 0, 0])
    assert shares[0] == Fraction(U16_MAX, U64_MAX)


@pytest.mark.parametrize("weights", [[], [1] * 4, [1] * 7])
def test_wrong_slot_count_rejected(weights):
    with pytest.raises(ValueError, match="5 or 6 slots"):
        normalize_emission_weights(weights)


@pytest.mark.parametrize(
    "weights",
    [None, "12345", b"12345", 5, {"a": 1}, [1.0, 0, 0, 0, 0], [True, 0, 0, 0, 0], ["1", 0, 0, 0, 0]],
)
def test_malformed_weights_raise_type_error(weights):
    with pytest.raises(TypeError):
        normalize_emission_weights(weights)


def test_negative_and_overflowing_weights_rejected():
    with pytest.raises(ValueError, match=">= 0"):
        normalize_emission_weights([-1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="U64_MAX"):
        normalize_emission_weights([U64_MAX, 1, 0, 0, 0])
    with pytest.raises(ValueError, match="U64_MAX"):
        normalize_emission_weights([U64_MAX + 1, 0, 0, 0, 0])


def test_epoch_slot_rao_u16():
    assert compute_epoch_slot_rao(1_000_000_000, 360, U16_FIVE) == (72_000_000_000,) * 5


def test_epoch_slot_rao_u64_floors_without_exceeding_epoch_total():
    epoch_rao = 1_000_000_007 * 360
    slots = compute_epoch_slot_rao(1_000_000_007, 360, U64_SIX)
    assert all(isinstance(slot, int) for slot in slots)
    assert sum(slots) <= epoch_rao
    assert epoch_rao - sum(slots) < len(slots)
    assert slots[0] == epoch_rao * (U64_MAX // 6) // U64_MAX


def test_epoch_slot_rao_has_no_float_drift_for_huge_values():
    alpha_out = 10**30 + 1
    slots = compute_epoch_slot_rao(alpha_out, 1, [U64_MAX, 0, 0, 0, 0])
    assert slots == (alpha_out, 0, 0, 0, 0)
    assert float(alpha_out) * U64_MAX / U64_MAX != alpha_out


def test_epoch_slot_rao_zero_emission():
    assert compute_epoch_slot_rao(0, 360, U64_SIX) == (0,) * 6


@pytest.mark.parametrize(
    ("alpha_out_rao", "tempo", "error"),
    [
        (-1, 360, ValueError),
        (1, 0, ValueError),
        (1, -5, ValueError),
        (1.5, 360, TypeError),
        (1, "360", TypeError),
        (True, 360, TypeError),
        (None, 360, TypeError),
    ],
)
def test_epoch_slot_rao_rejects_bad_scalars(alpha_out_rao, tempo, error):
    with pytest.raises(error):
        compute_epoch_slot_rao(alpha_out_rao, tempo, U16_FIVE)


def test_daily_alpha_defaults_to_twenty_epochs():
    daily = compute_daily_alpha(1_000_000_000, 360, U16_FIVE)
    assert daily == (Decimal("1440"),) * 5
    assert all(isinstance(value, Decimal) for value in daily)


def test_daily_alpha_keeps_exact_rao_precision():
    daily = compute_daily_alpha(1, 1, [U16_MAX, 0, 0, 0, 0, 0], epochs_per_day=3)
    assert daily[0] == Decimal("0.000000003")
    assert f"{daily[0]:f}" == "0.000000003"
    huge = compute_daily_alpha(10**40 + 1, 1, [U16_MAX, 0, 0, 0, 0], epochs_per_day=1)
    assert f"{huge[0]:f}" == "10000000000000000000000000000000.000000001"


def test_daily_alpha_matches_epoch_rao_times_epochs():
    epoch = compute_epoch_slot_rao(123_456_789, 99, U64_SIX)
    daily = compute_daily_alpha(123_456_789, 99, U64_SIX, epochs_per_day=7)
    assert daily == tuple(Decimal(rao * 7) / Decimal(10**9) for rao in epoch)


def test_daily_alpha_zero_epochs_and_bad_epochs():
    assert compute_daily_alpha(1_000, 360, U16_FIVE, epochs_per_day=0) == (Decimal("0"),) * 5
    with pytest.raises(ValueError):
        compute_daily_alpha(1_000, 360, U16_FIVE, epochs_per_day=-1)
    with pytest.raises(TypeError):
        compute_daily_alpha(1_000, 360, U16_FIVE, epochs_per_day=20.0)


def test_detect_legacy_u16_bug():
    assert detect_legacy_u16_bug(U64_SIX) is True
    assert detect_legacy_u16_bug([U16_MAX, 1, 0, 0, 0]) is True
    assert detect_legacy_u16_bug(U16_FIVE) is False
    assert detect_legacy_u16_bug([0] * 5) is False
    # The bug it guards against: dividing u64 weights by 65535 overshoots 100%.
    assert sum(Fraction(weight, U16_MAX) for weight in U64_SIX) > 1


def test_detect_legacy_u16_bug_rejects_malformed_input():
    with pytest.raises(ValueError):
        detect_legacy_u16_bug([1, 2, 3])
    with pytest.raises(TypeError):
        detect_legacy_u16_bug("not weights")


def test_outputs_are_deterministic():
    runs = [
        (
            normalize_emission_weights(U64_SIX),
            compute_epoch_slot_rao(987_654_321, 360, U64_SIX),
            compute_daily_alpha(987_654_321, 360, U64_SIX),
            detect_legacy_u16_bug(U64_SIX),
        )
        for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]


def test_inputs_are_not_mutated():
    weights = list(U64_SIX)
    compute_daily_alpha(1_000, 360, weights)
    assert weights == U64_SIX
