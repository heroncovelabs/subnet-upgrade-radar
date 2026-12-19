from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.emission_delta_detector import (
    DEFAULT_THRESHOLD,
    PERCENT_DECIMALS,
    PERCENT_QUANTUM,
    EmissionDelta,
    detect_emission_deltas,
)


def netuids(deltas):
    return [delta.netuid for delta in deltas]


def test_default_threshold_and_constants():
    assert DEFAULT_THRESHOLD == Decimal("0.05")
    assert PERCENT_DECIMALS == 2
    assert PERCENT_QUANTUM == Decimal("0.01")


def test_happy_path_reports_absolute_and_percent_deltas():
    before = {0: Decimal("1000"), 1: Decimal("200"), 2: Decimal("50")}
    after = {0: Decimal("1000"), 1: Decimal("250"), 2: Decimal("40")}

    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.05"))

    # Only netuids whose relative change is at least 5% are reported.
    assert deltas == [
        EmissionDelta(
            netuid=1,
            before=Decimal("200"),
            after=Decimal("250"),
            abs_delta=Decimal("50"),
            percent_delta=Decimal("25.00"),
            material=True,
        ),
        EmissionDelta(
            netuid=2,
            before=Decimal("50"),
            after=Decimal("40"),
            abs_delta=Decimal("-10"),
            percent_delta=Decimal("-20.00"),
            material=True,
        ),
    ]


def test_output_types_are_decimal():
    deltas = detect_emission_deltas({1: 100}, {1: 150}, threshold=Decimal("0.1"))
    assert len(deltas) == 1
    delta = deltas[0]
    assert isinstance(delta, EmissionDelta)
    assert isinstance(delta.before, Decimal)
    assert isinstance(delta.after, Decimal)
    assert isinstance(delta.abs_delta, Decimal)
    assert isinstance(delta.percent_delta, Decimal)
    assert delta.material is True


def test_default_threshold_is_five_percent():
    # 5.00% upward change is material, 4.99% is not.
    assert netuids(detect_emission_deltas({1: 10000}, {1: 10500})) == [1]
    assert detect_emission_deltas({1: 10000}, {1: 10499}) == []
    # 5.00% downward change is material too.
    assert netuids(detect_emission_deltas({1: 10000}, {1: 9500})) == [1]
    assert detect_emission_deltas({1: 10000}, {1: 9501}) == []


def test_threshold_is_inclusive_and_exact():
    # Exact boundary: 7 of 100 is 7%, which equals a 7% threshold exactly.
    deltas = detect_emission_deltas({3: 100}, {3: 107}, threshold=Decimal("0.07"))
    assert netuids(deltas) == [3]
    assert deltas[0].percent_delta == Decimal("7.00")
    # One rao more of prior emission puts the exact ratio just below 7%.
    assert detect_emission_deltas({3: Decimal("100.000000001")}, {3: 107}, threshold=Decimal("0.07")) == []


def test_threshold_accepts_decimal_int_float_and_str():
    before = {1: 100}
    after = {1: 110}
    for threshold in (Decimal("0.10"), "0.10", 0.10):
        assert netuids(detect_emission_deltas(before, after, threshold=threshold)) == [1]
    assert netuids(detect_emission_deltas(before, after, threshold=0)) == [1]
    assert netuids(detect_emission_deltas(before, after, threshold=Decimal("0.1"))) == [1]
    assert netuids(detect_emission_deltas({1: 100}, {1: 200}, threshold=1)) == [1]
    assert detect_emission_deltas({1: 100}, {1: 199}, threshold=1) == []
    assert detect_emission_deltas(before, after, threshold="0.1000001") == []
    assert detect_emission_deltas(before, after, threshold=Decimal("0.11")) == []


def test_threshold_zero_flags_every_netuid_present_in_either_epoch():
    before = {1: 100, 2: 100}
    after = {1: 100, 2: Decimal("100.000001")}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0"))
    assert netuids(deltas) == [2, 1]
    material = {delta.netuid: delta.material for delta in deltas}
    assert material == {1: True, 2: True}
    # A netuid absent from both epochs is never part of the comparison.
    assert detect_emission_deltas({}, {}, threshold=Decimal("0")) == []


def test_small_changes_are_filtered_out():
    before = {i: Decimal("1000000") for i in range(256)}
    after = {i: Decimal("1000000") for i in range(256)}
    after[42] = Decimal("1200000")
    deltas = detect_emission_deltas(before, after)
    assert deltas == [
        EmissionDelta(
            netuid=42,
            before=Decimal("1000000"),
            after=Decimal("1200000"),
            abs_delta=Decimal("200000"),
            percent_delta=Decimal("20.00"),
            material=True,
        )
    ]


def test_new_subnet_is_reported_with_undefined_percent():
    deltas = detect_emission_deltas({1: 100}, {1: 100, 2: 25}, threshold=Decimal("0.05"))
    assert netuids(deltas) == [2]
    delta = deltas[0]
    assert (delta.before, delta.after, delta.abs_delta) == (Decimal(0), Decimal(25), Decimal(25))
    assert delta.percent_delta is None
    assert delta.material is True


def test_dissolved_subnet_is_reported_as_full_drop():
    deltas = detect_emission_deltas({1: 100, 2: 25}, {1: 100}, threshold=Decimal("0.05"))
    assert netuids(deltas) == [2]
    delta = deltas[0]
    assert (delta.before, delta.after, delta.abs_delta) == (Decimal(25), Decimal(0), Decimal(-25))
    assert delta.percent_delta == Decimal("-100.00")


def test_new_subnet_with_zero_emission_is_not_material():
    assert detect_emission_deltas({1: 100}, {1: 100, 2: 0}) == []
    assert detect_emission_deltas({1: 100}, {1: 100, "2": "0.0"}) == []


def test_zero_emission_in_both_epochs_is_not_reported():
    assert detect_emission_deltas({1: 0}, {1: 0}) == []


def test_sign_of_delta_and_percent():
    deltas = detect_emission_deltas({1: 100, 2: 100}, {1: 50, 2: 150}, threshold=Decimal("0.01"))
    by_netuid = {delta.netuid: delta for delta in deltas}
    assert by_netuid[1].abs_delta == Decimal("-50")
    assert by_netuid[1].percent_delta == Decimal("-50.00")
    assert by_netuid[2].abs_delta == Decimal("50")
    assert by_netuid[2].percent_delta == Decimal("50.00")
    # Equal magnitudes tie on percent and delta; the lower netuid comes first.
    assert netuids(deltas) == [1, 2]


def test_percent_rounding_is_half_even_to_two_decimals():
    # 1/8 = 12.5% exactly, no rounding needed.
    assert detect_emission_deltas({1: 8}, {1: 9}, threshold=0)[0].percent_delta == Decimal("12.50")
    # 1/400 = 0.25% -> 0.25
    assert detect_emission_deltas({1: 400}, {1: 401}, threshold=0)[0].percent_delta == Decimal("0.25")
    # Rounding ties: 0.125%% style ratios are built from exact fractions.
    # 1/800 = 0.125% -> 0.12 (half-to-even), 3/800 = 0.375% -> 0.38.
    assert detect_emission_deltas({1: 800}, {1: 801}, threshold=0)[0].percent_delta == Decimal("0.12")
    assert detect_emission_deltas({1: 800}, {1: 803}, threshold=0)[0].percent_delta == Decimal("0.38")
    # 1/3 = 33.333...% -> 33.33, 2/3 = 66.666...% -> 66.67.
    assert detect_emission_deltas({1: 3}, {1: 4}, threshold=0)[0].percent_delta == Decimal("33.33")
    assert detect_emission_deltas({1: 3}, {1: 5}, threshold=0)[0].percent_delta == Decimal("66.67")
    # Negative ties round the same way.
    assert detect_emission_deltas({1: 800}, {1: 799}, threshold=0)[0].percent_delta == Decimal("-0.12")
    assert detect_emission_deltas({1: 800}, {1: 797}, threshold=0)[0].percent_delta == Decimal("-0.38")


def test_abs_delta_is_exact_while_percent_is_rounded():
    delta = detect_emission_deltas(
        {1: Decimal("3.000000001")}, {1: Decimal("3.000000002")}, threshold=0
    )[0]
    assert delta.abs_delta == Decimal("0.000000001")
    assert delta.percent_delta == Decimal("0.00")
    # The exact ratio is tiny but non-zero: well below a 1% threshold.
    assert detect_emission_deltas(
        {1: Decimal("3.000000001")}, {1: Decimal("3.000000002")}, threshold=Decimal("0.01")
    ) == []


def test_large_decimal_values_keep_full_precision():
    base = Decimal("123456789012345678901234567890.123456789")
    with localcontext() as ctx:
        ctx.prec = 80
        top = base + Decimal(1000000000000000000)
    before = {1: base}
    after = {1: top}
    delta = detect_emission_deltas(before, after, threshold=Decimal("0"))[0]
    assert delta.abs_delta == Decimal(1000000000000000000)
    assert delta.before == base
    assert delta.after == top
    assert delta.percent_delta is not None


def test_percent_change_is_independent_of_caller_decimal_context():
    before = {1: Decimal("3")}
    after = {1: Decimal("4")}
    with localcontext() as ctx:
        ctx.prec = 3
        deltas = detect_emission_deltas(before, after, threshold=Decimal("0.05"))
        # Subtraction and percent computation must not be rounded to 3 digits.
        assert deltas[0].abs_delta == Decimal("1")
        assert deltas[0].percent_delta == Decimal("33.33")
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[InvalidOperation] = False
        deltas = detect_emission_deltas({1: 10**40}, {1: 10**40 + 10**39}, threshold=Decimal("0.1"))
        assert deltas[0].abs_delta == 10**39
        assert deltas[0].percent_delta == Decimal("10.00")


def test_delta_never_produces_negative_zero():
    deltas = detect_emission_deltas({1: Decimal("1.0")}, {1: Decimal("1.00")}, threshold=0)
    delta = deltas[0]
    assert delta.abs_delta == 0
    assert delta.percent_delta == 0
    assert delta.abs_delta.is_signed() is False
    assert delta.percent_delta.is_signed() is False


def test_rank_list_orders_biggest_percent_movers_first():
    before = {1: 100, 2: 100, 3: 100, 4: 100}
    after = {1: 110, 2: 150, 3: 90, 4: 100}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.05"))
    # +50%, +10%, -10%; the two 10% movers tie on percent and absolute delta,
    # so the lower netuid comes first.
    assert netuids(deltas) == [2, 1, 3]
    assert [d.percent_delta for d in deltas] == [Decimal("50.00"), Decimal("10.00"), Decimal("-10.00")]


def test_rank_list_orders_new_subnet_first_then_by_absolute_delta():
    before = {1: 1000}
    after = {1: 10000, 2: 5, 3: 50}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.05"))
    # Netuids 2 and 3 are new (unbounded relative increase) and ranked among
    # themselves by absolute emission; netuid 1's 900% gain follows them.
    assert netuids(deltas) == [3, 2, 1]


def test_rank_list_orders_ties_by_absolute_delta_then_netuid():
    # Same percent (+100%) but different absolute deltas.
    before = {5: 10, 6: 100}
    after = {5: 20, 6: 200}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.5"))
    assert netuids(deltas) == [6, 5]
    # Same percent and same absolute delta: lower netuid first.
    before = {9: 100, 4: 100}
    after = {9: 150, 4: 150}
    assert netuids(detect_emission_deltas(before, after, threshold=Decimal("0.1"))) == [4, 9]


def test_rank_list_orders_dissolutions_and_negative_movers_by_magnitude():
    before = {1: 100, 2: 100, 3: 100}
    after = {1: 99, 2: 0, 3: 101}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.005"))
    # Full dissolution (-100%) first; the +1% and -1% movers tie on percent
    # and absolute delta magnitude, so the lower netuid comes first.
    assert netuids(deltas) == [2, 1, 3]
    assert deltas[0].percent_delta == Decimal("-100.00")


def test_rank_list_is_deterministic_for_unsorted_inputs():
    before = {3: 100, 1: 100, 2: 100}
    after = {2: 150, 3: 150, 1: 110}
    first = detect_emission_deltas(before, after, threshold=Decimal("0.05"))
    for permutation in (
        ({1: 100, 2: 100, 3: 100}, {1: 110, 2: 150, 3: 150}),
        ({2: 100, 3: 100, 1: 100}, {3: 150, 1: 110, 2: 150}),
    ):
        assert detect_emission_deltas(*permutation, threshold=Decimal("0.05")) == first
    # 2 and 3 tie at +50% and +50 absolute, so netuid order decides; 1 is +10%.
    assert netuids(first) == [2, 3, 1]


def test_rank_all_includes_every_netuid_with_material_first():
    before = {1: 100, 2: 100, 3: 100}
    after = {1: 101, 2: 150, 3: 100}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.10"), rank_all=True)
    assert netuids(deltas) == [2, 1, 3]
    assert [(d.netuid, d.material) for d in deltas] == [(2, True), (1, False), (3, False)]


def test_rank_all_places_unchanged_zero_subnets_last():
    before = {1: 0, 2: 100}
    after = {1: 0, 2: 200, 3: 0}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.1"), rank_all=True)
    assert netuids(deltas) == [2, 1, 3]
    assert [d.material for d in deltas] == [True, False, False]


def test_rank_all_new_subnet_ranks_before_existing_movers():
    before = {1: 100}
    after = {1: 1000, 2: 1}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.1"), rank_all=True)
    # The new subnet (unbounded relative increase) ranks ahead of the 900% mover.
    assert netuids(deltas) == [2, 1]
    # A new subnet outranks an existing subnet even when both are material.
    assert netuids(detect_emission_deltas({1: 1}, {1: 100, 2: 5}, threshold=Decimal("0.1"))) == [2, 1]


def test_digit_string_keys_and_value_types_are_accepted():
    before = {"1": "100", 2: Decimal("200"), 3: 300}
    after = {"1": Decimal("150"), "2": 210, "3": "400"}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.1"))
    # netuid 1 +50%, netuid 3 +33.33% (netuid 2 +5% is below threshold).
    assert netuids(deltas) == [1, 3]
    assert deltas[0] == EmissionDelta(
        netuid=1,
        before=Decimal("100"),
        after=Decimal("150"),
        abs_delta=Decimal("50"),
        percent_delta=Decimal("50.00"),
        material=True,
    )
    assert all(isinstance(d.netuid, int) for d in deltas)


def test_duplicate_netuid_across_key_spellings_is_rejected():
    with pytest.raises(ValueError, match="duplicate netuid"):
        detect_emission_deltas({1: 100, "1": 100}, {1: 100})
    with pytest.raises(ValueError, match="duplicate netuid"):
        detect_emission_deltas({1: 100}, {1: 100, " 1 ": 100})


def test_netuid_zero_is_tracked_like_any_subnet():
    deltas = detect_emission_deltas({0: 100}, {0: 50}, threshold=Decimal("0.1"))
    assert deltas == [
        EmissionDelta(0, Decimal(100), Decimal(50), Decimal(-50), Decimal("-50.00"), True)
    ]


def test_pct_threshold_compares_rounded_percent():
    before = {1: 10000, 2: 10000}
    after = {1: 10500, 2: 10499}
    # 5.00% (rounded 5.00) passes a 5.00 pct threshold; 4.99% does not. The
    # default 5% fraction threshold is replaced by threshold=1 so only the pct
    # rule is exercised.
    deltas = detect_emission_deltas(before, after, threshold=1, pct_threshold=Decimal("5.00"))
    assert netuids(deltas) == [1]
    assert deltas[0].percent_delta == Decimal("5.00")
    # Both netuids reach 4.99% rounded, so both are flagged at 4.99.
    assert netuids(
        detect_emission_deltas(before, after, threshold=1, pct_threshold=Decimal("4.99"))
    ) == [1, 2]
    # Just above 4.99% only netuid 1 (at 5.00%) is flagged.
    assert netuids(
        detect_emission_deltas(before, after, threshold=1, pct_threshold=Decimal("4.995"))
    ) == [1]


def test_pct_threshold_compares_rounded_percent_with_exact_fraction_threshold():
    # 500.001/10000 = 5.00001% rounds to 5.00%. Only the pct rule alone (the
    # default 5% fraction threshold is replaced by threshold=1 here) compares
    # against the displayed 5.00 and rejects a 5.01% threshold.
    before = {1: Decimal("10000")}
    after = {1: Decimal("10500.001")}
    assert detect_emission_deltas(
        before, after, threshold=Decimal(1), pct_threshold=Decimal("5.01")
    ) == []
    assert detect_emission_deltas(
        before, after, threshold=Decimal(1), pct_threshold=Decimal("5.00")
    )[0].percent_delta == Decimal("5.00")
    # The exact fraction threshold sees the excess above 5% that the rounded
    # percent hides and flags it alongside the pct rule.
    assert detect_emission_deltas(
        before, after, threshold=Decimal("0.05000001"), pct_threshold=Decimal("5.01")
    ) != []
    assert detect_emission_deltas(
        before, after, threshold=Decimal("0.0500002"), pct_threshold=Decimal("5.01")
    ) == []


def test_zero_threshold_reports_steady_and_all_subnets():
    deltas = detect_emission_deltas({1: 100, 2: 0}, {1: 100, 2: 0}, threshold=0)
    assert netuids(deltas) == [1, 2]
    assert all(d.material for d in deltas)
    assert [d.percent_delta for d in deltas] == [Decimal("0.00"), None]


def test_pct_threshold_uses_displayed_value_not_exact_value():
    # 0.125% rounds half-to-even to 0.12; the pct rule compares that display
    # value, so it fails a 0.13% threshold while the exact fraction rule passes.
    assert detect_emission_deltas(
        {1: 800}, {1: 801}, threshold=1, pct_threshold=Decimal("0.13")
    ) == []
    assert detect_emission_deltas(
        {1: 800}, {1: 801}, threshold=1, pct_threshold=Decimal("0.12")
    )[0].percent_delta == Decimal("0.12")
    assert netuids(detect_emission_deltas(
        {1: 800}, {1: 801}, threshold=Decimal("0.00125")
    )) == [1]
    assert detect_emission_deltas(
        {1: 800}, {1: 801}, threshold=Decimal("0.0012501")
    ) == []


def test_pct_threshold_and_fraction_threshold_are_combined():
    before = {1: 100, 2: 100, 3: 100}
    after = {1: 130, 2: 110, 3: 100}
    # 30% and 10% changes: a 15% fraction threshold flags 1, a 10% percent
    # threshold (with the fraction rule disabled) flags 1 and 2, and together
    # they flag the union.
    assert netuids(detect_emission_deltas(before, after, threshold=Decimal("0.15"))) == [1]
    assert netuids(detect_emission_deltas(
        before, after, threshold=Decimal(1), pct_threshold=Decimal("10")
    )) == [1, 2]
    assert netuids(detect_emission_deltas(
        before, after, threshold=Decimal("0.15"), pct_threshold=Decimal("10")
    )) == [1, 2]


def test_pct_threshold_handles_new_and_dissolved_subnets():
    before = {1: 100, 2: 50}
    after = {1: 100, 3: 5}
    deltas = detect_emission_deltas(before, after, pct_threshold=Decimal("50"))
    assert netuids(deltas) == [2, 3]
    by_netuid = {d.netuid: d for d in deltas}
    assert by_netuid[2].percent_delta == Decimal("-100.00")
    assert by_netuid[3].percent_delta is None
    # A new zero-emission subnet is not flagged even under a zero percent threshold.
    assert detect_emission_deltas({}, {1: 0}, threshold=1, pct_threshold=Decimal("0")) == []
    # An existing subnet whose emission held steady has 0.00% and is flagged
    # only by a zero percent threshold.
    assert detect_emission_deltas({1: 100}, {1: 100}, threshold=1, pct_threshold=Decimal("0")) != []
    assert detect_emission_deltas({1: 100}, {1: 100}, threshold=1, pct_threshold=Decimal("0.01")) == []


def test_pct_threshold_ranking_uses_rounded_percent():
    # 33.33% and 33.335% both round differently; 0.5% thresholds etc.
    before = {1: 3, 2: 3}
    after = {1: 4, 2: 4}
    deltas = detect_emission_deltas(before, after, pct_threshold=Decimal("1"))
    assert [d.percent_delta for d in deltas] == [Decimal("33.33"), Decimal("33.33")]
    # Ties on rounded percent fall back to absolute delta, then netuid.
    before = {1: 3, 2: 30}
    after = {1: 4, 2: 40}
    assert netuids(detect_emission_deltas(before, after, pct_threshold=Decimal("1"))) == [2, 1]


def test_option_aliases_are_accepted():
    before = {1: 100, 2: 100}
    after = {1: 150, 2: 101}
    assert netuids(detect_emission_deltas(before, after, materiality_threshold=Decimal("0.1"))) == [1]
    assert netuids(
        detect_emission_deltas(before, after, percent_threshold=Decimal("10"))
    ) == [1]
    assert netuids(
        detect_emission_deltas(before, after, threshold=Decimal("0.1"), include_all_in_rank=True)
    ) == [1, 2]


def test_conflicting_option_aliases_are_rejected():
    with pytest.raises(TypeError, match="conflicting"):
        detect_emission_deltas({1: 1}, {1: 2}, threshold=Decimal("0.1"), materiality_threshold=1)
    with pytest.raises(TypeError, match="conflicting"):
        detect_emission_deltas({1: 1}, {1: 2}, pct_threshold=10, percent_threshold=10)
    with pytest.raises(TypeError, match="conflicting"):
        detect_emission_deltas({1: 1}, {1: 2}, rank_all=True, include_all_in_rank=False)


def test_unknown_options_are_rejected():
    with pytest.raises(TypeError, match="unexpected keyword"):
        detect_emission_deltas({1: 1}, {1: 2}, limit=5)


@pytest.mark.parametrize("option", [-0.01, -1, Decimal("-0.1"), "NaN", "Infinity", "-Infinity", "abc"])
def test_invalid_thresholds_are_rejected(option):
    with pytest.raises(ValueError):
        detect_emission_deltas({1: 1}, {1: 2}, threshold=option)
    with pytest.raises(ValueError):
        detect_emission_deltas({1: 1}, {1: 2}, pct_threshold=option)


@pytest.mark.parametrize("option", [True, False, None, [], {}, object()])
def test_badly_typed_thresholds_raise_type_error(option):
    with pytest.raises(TypeError):
        detect_emission_deltas({1: 1}, {1: 2}, threshold=option)
    with pytest.raises(TypeError):
        detect_emission_deltas({1: 1}, {1: 2}, pct_threshold=option)


def test_rank_all_must_be_bool():
    for option in (1, 0, "yes", None):
        with pytest.raises(TypeError, match="rank_all"):
            detect_emission_deltas({1: 1}, {1: 2}, rank_all=option)


@pytest.mark.parametrize("bad", [None, [], [("1", 1)], "abc", 5, 1.5, {1}])
def test_vectors_must_be_mappings(bad):
    with pytest.raises(TypeError, match="mapping"):
        detect_emission_deltas(bad, {1: 1})
    with pytest.raises(TypeError, match="mapping"):
        detect_emission_deltas({1: 1}, bad)


@pytest.mark.parametrize(
    "bad_vector",
    [
        {1: 1.5},
        {1: 1.0},
        {1: True},
        {1: None},
        {1: [1]},
        {1: Fraction(1, 2)},
        {1: object()},
    ],
)
def test_badly_typed_emissions_raise_type_error(bad_vector):
    with pytest.raises(TypeError):
        detect_emission_deltas(bad_vector, {1: 1})
    with pytest.raises(TypeError):
        detect_emission_deltas({1: 1}, bad_vector)


@pytest.mark.parametrize(
    "bad_value",
    [-1, Decimal("-0.0001"), "NaN", "Infinity", "-Infinity", "nan", "inf", "1e999999999999999999", "-1.5"],
)
def test_invalid_emissions_raise_value_error(bad_value):
    with pytest.raises(ValueError):
        detect_emission_deltas({1: bad_value}, {1: 1})
    with pytest.raises(ValueError):
        detect_emission_deltas({1: 1}, {1: bad_value})


@pytest.mark.parametrize(
    "bad_key",
    [-1, "-1", "abc", "", "  ", "1.0", "1e2", "²", True, False, None, 1.0, (1,), b"1"],
)
def test_invalid_netuid_keys_are_rejected(bad_key):
    with pytest.raises((TypeError, ValueError)):
        detect_emission_deltas({bad_key: 1}, {1: 1})
    with pytest.raises((TypeError, ValueError)):
        detect_emission_deltas({1: 1}, {bad_key: 1})


def test_bool_netuid_key_raises_type_error():
    with pytest.raises(TypeError, match="bool"):
        detect_emission_deltas({True: 1}, {})


def test_negative_netuid_raises_value_error():
    with pytest.raises(ValueError, match="netuid"):
        detect_emission_deltas({-1: 1}, {})


def test_whitespace_padded_digit_string_keys_are_normalized():
    deltas = detect_emission_deltas({" 7 ": 100}, {"7": 200}, threshold=Decimal("0.5"))
    assert netuids(deltas) == [7]
    assert deltas[0].percent_delta == Decimal("100.00")


def test_empty_vectors_yield_no_deltas():
    assert detect_emission_deltas({}, {}) == []
    assert detect_emission_deltas({}, {}, threshold=Decimal("0"), rank_all=True) == []


def test_one_sided_vectors_report_registrations_and_dissolutions():
    assert netuids(detect_emission_deltas({}, {1: 10, 2: 20})) == [2, 1]
    assert netuids(detect_emission_deltas({1: 10, 2: 20}, {})) == [2, 1]
    assert detect_emission_deltas({}, {1: 0}) == []
    assert detect_emission_deltas({1: 0}, {}) == []


def test_inputs_are_not_mutated():
    before = {1: Decimal("100"), "2": "200"}
    after = {1: Decimal("150"), 2: Decimal("150")}
    before_copy = dict(before)
    after_copy = dict(after)
    detect_emission_deltas(before, after, threshold=Decimal("0.1"))
    assert before == before_copy
    assert after == after_copy


def test_read_only_mappings_are_accepted():
    # The contract is Mapping, not dict specifically.
    deltas = detect_emission_deltas(
        MappingProxyType({1: 100}), MappingProxyType({1: 125}), threshold=Decimal("0.1")
    )
    assert netuids(deltas) == [1]


def test_large_vector_performance_and_determinism():
    before = {i: Decimal(i * 100 + 1) for i in range(1024)}
    after = {i: Decimal(i * 100 + 1) for i in range(1024)}
    for i in range(0, 1024, 64):
        after[i] = after[i] * Decimal("1.5")
    first = detect_emission_deltas(before, after, threshold=Decimal("0.1"))
    second = detect_emission_deltas(before, after, threshold=Decimal("0.1"))
    assert first == second
    assert set(netuids(first)) == set(range(0, 1024, 64))
    assert len(first) == 16
    # Every moved netuid has the same +50%; ties fall back to the absolute
    # delta magnitude (larger subnet first), then netuid (none are equal here).
    assert netuids(first) == sorted(range(0, 1024, 64), key=lambda i: (-(i * 100 + 1), i))
    assert [d.netuid for d in first] == [960, 896, 832, 768, 704, 640, 576, 512,
                                         448, 384, 320, 256, 192, 128, 64, 0]


def test_results_are_immutable_value_objects():
    delta = detect_emission_deltas({1: 100}, {1: 200}, threshold=Decimal("0.5"))[0]
    with pytest.raises(AttributeError):
        delta.abs_delta = Decimal(0)
    with pytest.raises(AttributeError):
        delta.percent_delta = Decimal(0)


def test_returned_percent_quantum_matches_constant():
    delta = detect_emission_deltas({1: 7}, {1: 8}, threshold=0)[0]
    assert delta.percent_delta.as_tuple().exponent == -PERCENT_DECIMALS


def test_decimal_context_precision_does_not_affect_comparison():
    # 100 rao on a 10**30 base is ~1e-28 relative; a 5-digit context would
    # round both the subtraction and the products to garbage if leaked in.
    before = {1: Decimal("1000000000000000000000000000001")}
    after = {1: Decimal("1000000000000000000000000000101")}
    with localcontext() as ctx:
        ctx.prec = 5
        tiny = detect_emission_deltas(before, after, threshold=Decimal("1e-29"))
        assert [d.abs_delta for d in tiny] == [Decimal(100)]
        assert tiny[0].percent_delta == Decimal("0.00")
        assert detect_emission_deltas(before, after, threshold=Decimal("1e-27")) == []


def test_equal_percent_different_direction_tie_breaks_on_delta():
    # -50% on a large subnet versus +50% on a small one: the larger absolute
    # change is ranked first.
    before = {1: 100, 2: 1000}
    after = {1: 150, 2: 500}
    deltas = detect_emission_deltas(before, after, threshold=Decimal("0.1"))
    assert netuids(deltas) == [2, 1]
    assert deltas[0].percent_delta == Decimal("-50.00")
