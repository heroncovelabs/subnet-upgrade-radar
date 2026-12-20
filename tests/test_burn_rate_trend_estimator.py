from collections import namedtuple
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from subnet_upgrade_radar.burn_rate_trend_estimator import (
    DEFAULT_RISE_THRESHOLD,
    DIRECTIONS,
    DIRECTION_DOWN,
    DIRECTION_FLAT,
    DIRECTION_UP,
    PERCENT_DECIMALS,
    PERCENT_QUANTUM,
    RATE_DECIMALS,
    RATE_QUANTUM,
    BurnRateSample,
    BurnRateTrend,
    BurnRateTrendSeries,
    estimate_burn_rate_trend,
    estimate_burn_rate_trends,
    estimateBurnRateTrend,
)

Point = namedtuple("Point", "block burn_rate")


def sample(block, rate, netuid=0):
    return BurnRateSample(block=block, burn_rate=rate, netuid=netuid)


def series(spec, netuid=0):
    """Build BurnRateSample records from ``[(block, rate), ...]`` pairs."""
    return [sample(block, rate, netuid) for block, rate in spec]


# --------------------------------------------------------------------------
# Constants and exported surface
# --------------------------------------------------------------------------


def test_public_constants():
    assert DIRECTIONS == ("up", "flat", "down")
    assert (DIRECTION_UP, DIRECTION_FLAT, DIRECTION_DOWN) == DIRECTIONS
    assert DEFAULT_RISE_THRESHOLD == Decimal(0)
    assert RATE_DECIMALS == 6
    assert RATE_QUANTUM == Decimal("0.000001")
    assert PERCENT_DECIMALS == 4
    assert PERCENT_QUANTUM == Decimal("0.0001")


def test_camel_case_alias_is_the_same_function():
    assert estimateBurnRateTrend is estimate_burn_rate_trend
    trend = estimateBurnRateTrend(series([(0, 1), (1, 3)]))
    assert isinstance(trend, BurnRateTrend)
    assert trend == estimate_burn_rate_trend(series([(0, 1), (1, 3)]))


# --------------------------------------------------------------------------
# BurnRateSample
# --------------------------------------------------------------------------


def test_sample_coerces_burn_rate_to_decimal():
    s = BurnRateSample(block=10, burn_rate="1.5")
    assert s.burn_rate == Decimal("1.5")
    assert isinstance(s.burn_rate, Decimal)
    assert s.netuid == 0
    assert s == BurnRateSample(block=10, burn_rate=Decimal("1.5"), netuid=0)
    assert hash(s) == hash(BurnRateSample(10, "1.5"))


def test_sample_accepts_int_and_decimal_rates():
    assert BurnRateSample(0, 3).burn_rate == Decimal(3)
    assert BurnRateSample(0, Decimal("2.25")).burn_rate == Decimal("2.25")
    assert BurnRateSample(0, "0").burn_rate == Decimal(0)


def test_sample_is_frozen():
    s = sample(1, 1)
    with pytest.raises(Exception):
        s.block = 2  # type: ignore[misc]
    with pytest.raises(Exception):
        s.burn_rate = 5  # type: ignore[misc]


@pytest.mark.parametrize("bad", [1.5, True, False, None, [], {}])
def test_sample_rejects_inexact_or_mistyped_burn_rate(bad):
    with pytest.raises(TypeError):
        BurnRateSample(1, bad)


@pytest.mark.parametrize("bad", ["-1", "NaN", "Infinity", "-Infinity", "abc", "", "1e1000000"])
def test_sample_rejects_invalid_burn_rate_values(bad):
    with pytest.raises(ValueError):
        BurnRateSample(1, bad)


def test_sample_rejects_negative_and_mistyped_block():
    with pytest.raises(ValueError):
        BurnRateSample(-1, 1)
    for bad in (1.0, "1", True, None):
        with pytest.raises(TypeError):
            BurnRateSample(bad, 1)


def test_sample_rejects_bad_netuid():
    with pytest.raises(ValueError):
        BurnRateSample(1, 1, netuid=-1)
    for bad in ("1", 1.0, True, None):
        with pytest.raises(TypeError):
            BurnRateSample(1, 1, netuid=bad)


# --------------------------------------------------------------------------
# Trend estimation: happy paths
# --------------------------------------------------------------------------


def test_perfect_linear_rise():
    trend = estimate_burn_rate_trend(series([(0, 1), (1, 2), (2, 3)]))
    assert trend.direction == DIRECTION_UP
    assert trend.slope == Decimal("1.000000")
    assert trend.intercept == Decimal("1.000000")
    assert trend.predicted_change == Decimal("2.000000")
    assert trend.mean_burn_rate == Decimal("2.000000")
    assert trend.relative_slope_pct == Decimal("50.0000")
    assert trend.sample_count == 3
    assert trend.first_block == 0
    assert trend.last_block == 2
    assert trend.rise_threshold == DEFAULT_RISE_THRESHOLD
    assert trend.is_degenerate is False
    assert trend.delta == trend.predicted_change


def test_perfect_linear_fall_from_non_zero_intercept():
    trend = estimate_burn_rate_trend(series([(10, 5), (11, 4), (12, 3)]))
    assert trend.direction == DIRECTION_DOWN
    assert trend.slope == Decimal("-1.000000")
    assert trend.intercept == Decimal("15.000000")
    assert trend.predicted_change == Decimal("-2.000000")
    assert trend.mean_burn_rate == Decimal("4.000000")
    assert trend.relative_slope_pct == Decimal("-25.0000")


def test_constant_series_is_flat():
    trend = estimate_burn_rate_trend(series([(0, 7), (1, 7), (2, 7)]))
    assert trend.direction == DIRECTION_FLAT
    assert trend.slope == Decimal("0.000000")
    assert trend.intercept == Decimal("7.000000")
    assert trend.predicted_change == Decimal("0.000000")
    assert trend.relative_slope_pct == Decimal("0.0000")
    assert trend.slope is not None


def test_two_point_series_is_the_line_through_them():
    trend = estimate_burn_rate_trend(series([(0, 1), (4, 3)]))
    assert trend.direction == DIRECTION_UP
    assert trend.slope == Decimal("0.500000")
    assert trend.intercept == Decimal("1.000000")
    assert trend.predicted_change == Decimal("2.000000")
    assert trend.mean_burn_rate == Decimal("2.000000")
    assert trend.relative_slope_pct == Decimal("25.0000")
    assert trend.sample_count == 2
    assert (trend.first_block, trend.last_block) == (0, 4)


def test_least_squares_with_noise_uses_every_sample():
    # Points near y = 1 + 2x with residuals +1, -1, 0 at x = 0, 1, 2:
    # the least-squares fit has slope 2.5 and intercept 1.5.
    trend = estimate_burn_rate_trend(series([(0, 2), (1, 3), (2, 7)]))
    assert trend.direction == DIRECTION_UP
    assert trend.slope == Decimal("2.500000")
    assert trend.intercept == Decimal("1.500000")
    assert trend.predicted_change == Decimal("5.000000")
    assert trend.mean_burn_rate == Decimal("4.000000")
    # A noisy series whose least-squares fit differs from the endpoint line.
    noisy = estimate_burn_rate_trend(series([(0, 2), (1, 2), (2, 6)]))
    assert noisy.slope == Decimal("2.000000")
    assert noisy.intercept == Decimal("1.333333")
    assert noisy.mean_burn_rate == Decimal("3.333333")


def test_fractional_slope_and_intercept_are_quantized_half_even():
    # Blocks 0, 1, 2 with rates 1, 2, 2: slope = 1/2, intercept = 7/6.
    trend = estimate_burn_rate_trend(series([(0, "1"), (1, "2"), (2, "2")]))
    assert trend.slope == Decimal("0.500000")
    assert trend.intercept == Decimal("1.166667")
    assert trend.mean_burn_rate == Decimal("1.666667")


def test_relative_slope_percentage_is_quantized_to_four_places():
    # Slope 1, mean 3 -> 100/3 = 33.3333...
    trend = estimate_burn_rate_trend(series([(0, 1), (2, 3), (4, 5)]))
    assert trend.slope == Decimal("1.000000")
    assert trend.relative_slope_pct == Decimal("33.3333")


def test_repeating_decimal_rounds_half_even():
    # Blocks 0, 3 with rates 0, 1: slope 1/3, mean 1/2 -> 66.6666... -> 66.6667
    trend = estimate_burn_rate_trend(series([(0, 0), (3, 1)]))
    assert trend.slope == Decimal("0.333333")
    assert trend.relative_slope_pct == Decimal("66.6667")


def test_zero_mean_rate_has_no_relative_slope():
    # All rates zero: slope is exactly zero, relative percent is undefined.
    trend = estimate_burn_rate_trend(series([(0, 0), (1, 0)]))
    assert trend.direction == DIRECTION_FLAT
    assert trend.slope == Decimal("0.000000")
    assert trend.mean_burn_rate == Decimal("0.000000")
    assert trend.relative_slope_pct is None


def test_series_starting_at_zero_rate_reports_relative_slope():
    # Rates 0, 1 at blocks 0, 1: mean is 0.5, slope 1 -> 200% of the mean.
    trend = estimate_burn_rate_trend(series([(0, 0), (1, 1)]))
    assert trend.direction == DIRECTION_UP
    assert trend.mean_burn_rate == Decimal("0.500000")
    assert trend.relative_slope_pct == Decimal("200.0000")


def test_unsorted_and_duplicate_blocks_give_same_fit():
    ordered = estimate_burn_rate_trend(series([(0, 1), (1, 2), (2, 3), (3, 4)]))
    shuffled = estimate_burn_rate_trend(series([(3, 4), (0, 1), (2, 3), (1, 2)]))
    assert shuffled == ordered
    assert (shuffled.first_block, shuffled.last_block) == (0, 3)
    # Duplicate the first sample: the fitted line is unchanged (both points lie
    # on it), and the block span is unchanged.
    doubled = estimate_burn_rate_trend(series([(0, 1), (0, 1), (1, 2), (2, 3), (3, 4)]))
    assert doubled.slope == ordered.slope
    assert doubled.intercept == ordered.intercept
    assert doubled.sample_count == 5
    assert doubled.mean_burn_rate != ordered.mean_burn_rate


def test_non_zero_first_block_keeps_global_intercept():
    trend = estimate_burn_rate_trend(series([(100, 11), (102, 13), (104, 15)]))
    assert trend.slope == Decimal("1.000000")
    assert trend.intercept == Decimal("-89.000000")
    assert trend.predicted_change == Decimal("4.000000")
    assert (trend.first_block, trend.last_block) == (100, 104)


# --------------------------------------------------------------------------
# Input forms
# --------------------------------------------------------------------------


def test_accepts_mapping_samples():
    data = [
        {"block": 0, "burn_rate": 1},
        {"block": 2, "burn_rate": "3"},
    ]
    trend = estimate_burn_rate_trend(data)
    assert trend.slope == Decimal("1.000000")
    assert trend.intercept == Decimal("1.000000")
    assert trend.sample_count == 2
    # input is not mutated
    assert data == [{"block": 0, "burn_rate": 1}, {"block": 2, "burn_rate": "3"}]


def test_mapping_samples_keep_netuid_and_ignore_extra_keys():
    data = [
        {"netuid": 7, "block": 0, "burn_rate": 1, "note": "x"},
        {"netuid": 7, "block": 1, "burn_rate": 2},
    ]
    trend = estimate_burn_rate_trend(data)
    assert trend.netuid == 7
    # Without a netuid key the series is unlabelled (netuid 0).
    plain = estimate_burn_rate_trend([{"block": 0, "burn_rate": 1}, {"block": 1, "burn_rate": 2}])
    assert plain.netuid == 0
    assert plain.slope == Decimal("1.000000")


def test_accepts_pairs_and_lists_and_namedtuples_and_generators():
    pairs = [(0, 1), [1, 2], Point(2, 3)]
    trend = estimate_burn_rate_trend(pairs)
    assert trend.slope == Decimal("1.000000")
    assert trend.intercept == Decimal("1.000000")
    assert trend.netuid == 0
    gen = estimate_burn_rate_trend((block, rate + 1) for block, rate in [(0, 0), (1, 1)])
    assert gen.slope == Decimal("1.000000")
    assert gen.intercept == Decimal("1.000000")


def test_accepts_series_object_and_mixed_samples():
    mixed = [sample(0, 1), {"block": 1, "burn_rate": 2}, (2, 3)]
    trend = estimate_burn_rate_trend(mixed)
    assert trend.slope == Decimal("1.000000")
    assert trend.sample_count == 3


def test_sample_sequence_can_be_any_iterable_without_mutation():
    original = [sample(0, 1), sample(1, 2)]
    snapshot = list(original)
    trend = estimate_burn_rate_trend(original)
    assert original == snapshot
    assert trend.slope == Decimal("1.000000")


# --------------------------------------------------------------------------
# Degenerate series
# --------------------------------------------------------------------------


def test_empty_series_is_degenerate():
    trend = estimate_burn_rate_trend([])
    assert trend == BurnRateTrend(
        netuid=0,
        direction=DIRECTION_FLAT,
        slope=None,
        intercept=None,
        predicted_change=None,
        mean_burn_rate=None,
        relative_slope_pct=None,
        sample_count=0,
        first_block=None,
        last_block=None,
        rise_threshold=Decimal(0),
    )
    assert trend.is_degenerate is True
    assert trend.delta is None


def test_empty_generator_is_degenerate():
    trend = estimate_burn_rate_trend(x for x in [])
    assert trend.sample_count == 0
    assert trend.slope is None


def test_single_sample_is_degenerate():
    trend = estimate_burn_rate_trend(series([(5, 2)]))
    assert trend.direction == DIRECTION_FLAT
    assert trend.slope is None
    assert trend.intercept is None
    assert trend.predicted_change is None
    assert trend.relative_slope_pct is None
    assert trend.mean_burn_rate == Decimal("2.000000")
    assert trend.sample_count == 1
    assert (trend.first_block, trend.last_block) == (5, 5)


def test_samples_all_at_one_block_are_degenerate():
    trend = estimate_burn_rate_trend(series([(5, 1), (5, 4)]))
    assert trend.direction == DIRECTION_FLAT
    assert trend.slope is None
    assert trend.intercept is None
    assert trend.predicted_change is None
    assert trend.relative_slope_pct is None
    assert trend.mean_burn_rate == Decimal("2.500000")
    assert trend.sample_count == 2
    assert (trend.first_block, trend.last_block) == (5, 5)


def test_degenerate_series_respects_threshold_option_on_record():
    trend = estimate_burn_rate_trend([], rise_threshold="0.5")
    assert trend.rise_threshold == Decimal("0.5")
    assert trend.direction == DIRECTION_FLAT


# --------------------------------------------------------------------------
# Direction classification and thresholds
# --------------------------------------------------------------------------


def test_default_threshold_counts_any_non_zero_slope():
    rise = estimate_burn_rate_trend(series([(0, 1), (1000, 1)]))
    # slope 0 exactly -> flat
    assert rise.slope == Decimal("0.000000")
    assert rise.direction == DIRECTION_FLAT
    tiny = estimate_burn_rate_trend(series([(0, 0), (1_000_000, 1)]))
    assert tiny.direction == DIRECTION_UP
    assert tiny.slope == Decimal("0.000001")


def test_rise_threshold_is_inclusive():
    # Slope is exactly 2 per block.
    data = series([(0, 0), (1, 2), (2, 4)])
    at = estimate_burn_rate_trend(data, rise_threshold=2)
    assert at.direction == DIRECTION_FLAT
    assert at.rise_threshold == Decimal(2)
    below = estimate_burn_rate_trend(data, rise_threshold="1.999999")
    assert below.direction == DIRECTION_UP
    above = estimate_burn_rate_trend(data, rise_threshold=3)
    assert above.direction == DIRECTION_FLAT


def test_rise_threshold_detects_down_trend_symmetrically():
    data = series([(0, 4), (1, 2), (2, 0)])
    assert estimate_burn_rate_trend(data, rise_threshold=2).direction == DIRECTION_FLAT
    assert estimate_burn_rate_trend(data, rise_threshold="1.99").direction == DIRECTION_DOWN
    assert estimate_burn_rate_trend(data, rise_threshold=0).direction == DIRECTION_DOWN


def test_rise_threshold_compares_exact_slope_not_rounded_value():
    # Slope is 1/3 per block (0.3333...) and rounds to 0.333333.  The exact
    # slope is above a threshold of 0.333333 and below one of 0.333334.
    data = series([(0, 0), (3, 1)])
    assert estimate_burn_rate_trend(data, rise_threshold="0.333333").direction == DIRECTION_UP
    assert estimate_burn_rate_trend(data, rise_threshold="0.333334").direction == DIRECTION_FLAT
    # A slope that rounds up to 0.000002 (0.0000015) is still below a
    # threshold of 0.000002 once compared exactly.
    tiny = estimate_burn_rate_trend([(0, 0), (2, "0.000003")], rise_threshold="0.000002")
    assert tiny.slope == Decimal("0.000002")
    assert tiny.direction == DIRECTION_FLAT


def test_rise_threshold_accepts_float_str_decimal_int():
    data = series([(0, 0), (1, 1)])
    assert estimate_burn_rate_trend(data, rise_threshold=0.5).direction == DIRECTION_UP
    assert estimate_burn_rate_trend(data, rise_threshold="1").direction == DIRECTION_FLAT
    assert estimate_burn_rate_trend(data, rise_threshold=Decimal("0.1")).direction == DIRECTION_UP
    assert estimate_burn_rate_trend(data, rise_threshold=1.0).rise_threshold == Decimal(1)


def test_rise_threshold_aliases():
    data = series([(0, 0), (1, 1)])
    for alias in ("min_slope", "slope_threshold"):
        trend = estimate_burn_rate_trend(data, **{alias: 1})
        assert trend.direction == DIRECTION_FLAT
        assert trend.rise_threshold == Decimal(1)


def test_conflicting_absolute_threshold_aliases_rejected():
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), rise_threshold=1, min_slope=1)
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), min_slope=1, slope_threshold=1)


def test_relative_threshold_classifies_against_mean():
    # Slope 2 per block, mean 5 -> 40% of the mean per block.
    data = series([(0, 3), (1, 5), (2, 7)])
    exact = estimate_burn_rate_trend(data, rise_pct_threshold=40)
    assert exact.direction == DIRECTION_FLAT
    assert exact.rise_threshold == Decimal(0)
    assert exact.relative_slope_pct == Decimal("40.0000")
    assert estimate_burn_rate_trend(data, rise_pct_threshold="39.99").direction == DIRECTION_UP
    assert estimate_burn_rate_trend(data, rise_pct_threshold=41).direction == DIRECTION_FLAT
    # Same rule with a comfortable margin on both sides.
    assert estimate_burn_rate_trend(data, rise_pct_threshold=10).direction == DIRECTION_UP
    assert estimate_burn_rate_trend(data, rise_pct_threshold=60).direction == DIRECTION_FLAT


def test_relative_threshold_applies_to_falling_series():
    # Slope -1 per block, mean 4 -> magnitude 25% of the mean per block.
    data = series([(0, 5), (1, 4), (2, 3)])
    exact = estimate_burn_rate_trend(data, rise_pct_threshold=25)
    assert exact.direction == DIRECTION_FLAT
    assert exact.relative_slope_pct == Decimal("-25.0000")
    assert estimate_burn_rate_trend(data, rise_pct_threshold="24.99").direction == DIRECTION_DOWN
    assert estimate_burn_rate_trend(data, rise_pct_threshold=10).direction == DIRECTION_DOWN
    assert estimate_burn_rate_trend(data, rise_pct_threshold=40).direction == DIRECTION_FLAT


def test_relative_threshold_aliases():
    data = series([(0, 3), (1, 5), (2, 7)])
    for alias in ("pct_threshold", "percent_threshold"):
        assert estimate_burn_rate_trend(data, **{alias: 10}).direction == DIRECTION_UP
        assert estimate_burn_rate_trend(data, **{alias: 60}).direction == DIRECTION_FLAT


def test_relative_threshold_with_zero_mean_uses_absolute_rule():
    # Burn rates are non-negative, so a zero mean implies an all-zero series
    # and a zero slope: the trend is flat and has no relative slope.
    data = series([(0, 0), (1, 0)])
    trend = estimate_burn_rate_trend(data, rise_pct_threshold=5)
    assert trend.direction == DIRECTION_FLAT
    assert trend.slope == Decimal("0.000000")
    assert trend.relative_slope_pct is None


def test_absolute_and_relative_threshold_together_rejected():
    data = series([(0, 0), (1, 1)])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(data, rise_threshold=0, rise_pct_threshold=5)
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(data, rise_threshold=0, pct_threshold=5)


def test_unknown_option_is_rejected():
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), bogus=True)  # type: ignore[call-arg]


@pytest.mark.parametrize("bad", [-1, "-0.1", "NaN", "Infinity", "abc", float("nan"), float("inf")])
def test_invalid_threshold_values_rejected(bad):
    with pytest.raises(ValueError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), rise_threshold=bad)
    with pytest.raises(ValueError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), rise_pct_threshold=bad)


@pytest.mark.parametrize("bad", [True, None, [], {}])
def test_mistyped_threshold_values_rejected(bad):
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), rise_threshold=bad)
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(series([(0, 0), (1, 1)]), rise_pct_threshold=bad)


# --------------------------------------------------------------------------
# Validation errors
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["abc", 5, None, {"block": 1, "burn_rate": 1}, b"\x00"])
def test_series_must_be_iterable_of_samples(bad):
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(bad)


def test_sample_items_must_be_well_typed():
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([42])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend(["x"])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([(0, 1.5)])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([(0.5, 1)])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([(True, 1)])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([(0, True)])


def test_sample_pairs_must_have_length_two():
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([(0, 1, 2)])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([(0,)])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([[]])


def test_negative_values_rejected():
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([(0, -1)])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([(-1, 1)])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([{"block": 0, "burn_rate": "-0.01"}])


def test_malformed_mapping_samples_rejected():
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([{"block": 0}])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([{"burn_rate": 1}])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([{}])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([{"block": 0, "burn_rate": 1.5}])
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([{"netuid": "1", "block": 0, "burn_rate": 1}])
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([{"netuid": -1, "block": 0, "burn_rate": 1}])


def test_non_finite_or_out_of_range_rates_rejected():
    for bad in ("NaN", "Infinity", "-Infinity", "1e1000000"):
        with pytest.raises(ValueError):
            estimate_burn_rate_trend([(0, bad)])
    with pytest.raises(ValueError):
        BurnRateSample(0, Decimal("NaN"))


def test_negative_or_bad_netuid_rejected():
    with pytest.raises(ValueError):
        BurnRateSample(0, 1, netuid=-2)
    with pytest.raises(TypeError):
        BurnRateSample(0, 1, netuid="0")


# --------------------------------------------------------------------------
# Multi-subnet estimation
# --------------------------------------------------------------------------


def test_trends_are_grouped_and_sorted_by_netuid():
    data = [
        sample(0, 1, netuid=5),
        sample(0, 10, netuid=2),
        sample(1, 3, netuid=5),
        sample(1, 9, netuid=2),
    ]
    trends = estimate_burn_rate_trends(data)
    assert [t.netuid for t in trends] == [2, 5]
    assert trends[0].direction == DIRECTION_DOWN
    assert trends[0].slope == Decimal("-1.000000")
    assert trends[1].direction == DIRECTION_UP
    assert trends[1].slope == Decimal("2.000000")
    assert all(t.sample_count == 2 for t in trends)


def test_samples_without_netuid_group_under_zero():
    data = [(0, 1), (1, 2), {"block": 0, "burn_rate": 5}]
    trends = estimate_burn_rate_trends(data)
    assert len(trends) == 1
    assert trends[0].netuid == 0
    assert trends[0].sample_count == 3


def test_empty_trends_input_returns_empty_list():
    assert estimate_burn_rate_trends([]) == []
    assert estimate_burn_rate_trends(x for x in []) == []


def test_single_sample_subnets_are_degenerate_in_trends():
    data = [sample(0, 1, netuid=3), sample(0, 2, netuid=1)]
    trends = estimate_burn_rate_trends(data)
    assert [t.netuid for t in trends] == [1, 3]
    assert all(t.is_degenerate for t in trends)


def test_trends_threshold_options_apply_to_every_subnet():
    data = [
        sample(0, 1, netuid=1),
        sample(1, 3, netuid=1),
        sample(0, 10, netuid=2),
        sample(1, 9, netuid=2),
    ]
    flat = estimate_burn_rate_trends(data, rise_threshold=2)
    assert [t.direction for t in flat] == [DIRECTION_FLAT, DIRECTION_FLAT]
    # Subnet 1 rises with slope 2, subnet 2 falls with slope -1.
    up = estimate_burn_rate_trends(data, rise_threshold="1.5")
    assert [t.direction for t in up] == [DIRECTION_UP, DIRECTION_FLAT]
    both = estimate_burn_rate_trends(data, rise_threshold="0.5")
    assert [t.direction for t in both] == [DIRECTION_UP, DIRECTION_DOWN]


def test_trends_rejects_conflicting_options_and_bad_samples():
    with pytest.raises(TypeError):
        estimate_burn_rate_trends([(0, 1), (1, 2)], rise_threshold=1, pct_threshold=1)
    with pytest.raises(TypeError):
        estimate_burn_rate_trends([(0, 1), (1, 2)], bogus=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        estimate_burn_rate_trends(5)
    with pytest.raises(ValueError):
        estimate_burn_rate_trends([(0, -1)])


# --------------------------------------------------------------------------
# BurnRateTrendSeries
# --------------------------------------------------------------------------


def test_series_coerces_samples_and_keeps_order():
    ts = BurnRateTrendSeries([(0, "1"), {"block": 2, "burn_rate": 3}, sample(4, 5, netuid=9)])
    assert len(ts) == 3
    assert ts[0] == BurnRateSample(0, Decimal("1"))
    assert ts[1] == BurnRateSample(2, Decimal("3"))
    assert ts[2] == sample(4, 5, netuid=9)
    assert list(ts) == list(ts.samples)
    assert ts.samples == (ts[0], ts[1], ts[2])
    # negative index and slicing
    assert ts[-1] == sample(4, 5, netuid=9)
    assert ts[1:] == (ts[1], ts[2])


def test_series_is_immutable_and_hashable():
    ts = BurnRateTrendSeries([(0, 1)])
    with pytest.raises(AttributeError):
        ts.samples = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del ts.samples
    assert hash(ts) == hash(BurnRateTrendSeries([(0, 1)]))
    assert ts == BurnRateTrendSeries([(0, 1)])
    assert ts == [sample(0, 1)]
    assert ts != BurnRateTrendSeries([(0, 2)])
    assert ts != "not a series"
    assert len(BurnRateTrendSeries()) == 0
    assert BurnRateTrendSeries().samples == ()


def test_series_repr_mentions_samples():
    ts = BurnRateTrendSeries([(0, 1)])
    assert repr(ts).startswith("BurnRateTrendSeries(samples=")


def test_series_is_accepted_by_estimators():
    ts = BurnRateTrendSeries([(0, 1), (1, 2), (2, 3)])
    trend = estimate_burn_rate_trend(ts)
    assert trend.slope == Decimal("1.000000")
    assert trend.sample_count == 3
    trends = estimate_burn_rate_trends(ts)
    assert len(trends) == 1
    assert trends[0].slope == Decimal("1.000000")


def test_series_can_wrap_another_series():
    inner = BurnRateTrendSeries([(0, 1), (1, 2)])
    outer = BurnRateTrendSeries(inner)
    assert outer == inner
    assert outer is not inner


def test_series_rejects_bad_inputs():
    with pytest.raises(TypeError):
        BurnRateTrendSeries(5)
    with pytest.raises(TypeError):
        BurnRateTrendSeries("abc")
    with pytest.raises(TypeError):
        BurnRateTrendSeries({"block": 0, "burn_rate": 1})
    with pytest.raises(TypeError):
        BurnRateTrendSeries([(0, 1.5)])
    with pytest.raises(ValueError):
        BurnRateTrendSeries([(-1, 1)])


# --------------------------------------------------------------------------
# Edge cases: blocks, scale, mixed inputs
# --------------------------------------------------------------------------


def test_very_large_block_numbers_do_not_lose_precision():
    base = 10**15
    trend = estimate_burn_rate_trend(
        [(base, 1), (base + 2, 2), (base + 4, 3), (base + 6, 4)]
    )
    assert trend.slope == Decimal("0.500000")
    assert trend.intercept == Decimal("-499999999999999.000000")
    assert trend.predicted_change == Decimal("3.000000")
    assert (trend.first_block, trend.last_block) == (base, base + 6)


def test_unsorted_single_block_samples_with_same_block_but_different_netuids():
    data = [sample(10, 1, netuid=2), sample(10, 5, netuid=1), sample(10, 9, netuid=3)]
    trends = estimate_burn_rate_trends(data)
    assert [t.netuid for t in trends] == [1, 2, 3]
    assert all(t.is_degenerate for t in trends)
    assert [t.mean_burn_rate for t in trends] == [
        Decimal("5.000000"),
        Decimal("1.000000"),
        Decimal("9.000000"),
    ]


def test_interleaved_subnets_are_fitted_independently():
    data = [
        sample(0, 10, 1),
        sample(0, 1, 2),
        sample(1, 11, 1),
        sample(2, 2, 2),
        sample(2, 13, 1),
        sample(6, 17, 1),
        sample(4, 3, 2),
    ]
    # The same samples, but each subnet given on its own, in block order.
    netuid_1 = [
        sample(0, 10, 1),
        sample(1, 11, 1),
        sample(2, 13, 1),
        sample(6, 17, 1),
    ]
    netuid_2 = [sample(0, 1, 2), sample(2, 2, 2), sample(4, 3, 2)]
    trends = estimate_burn_rate_trends(data)
    assert [t.netuid for t in trends] == [1, 2]
    assert trends[0] == estimate_burn_rate_trend(netuid_1)
    assert trends[1] == estimate_burn_rate_trend(netuid_2)
    # Sanity-check the fits by hand: netuid 2 is y = 1 + x / 2 exactly.
    assert trends[1].slope == Decimal("0.500000")
    assert trends[1].intercept == Decimal("1.000000")
    assert trends[0].direction == DIRECTION_UP
    assert trends[0].sample_count == 4
    assert trends[0].first_block == 0
    assert trends[0].last_block == 6
    assert trends[1].sample_count == 3


def test_multi_subnet_merges_mixed_sample_forms():
    data = [
        sample(0, 1, netuid=4),
        {"netuid": 4, "block": 1, "burn_rate": 3},
        {"block": 0, "burn_rate": 7},
    ]
    trends = estimate_burn_rate_trends(data)
    assert [t.netuid for t in trends] == [0, 4]
    # Netuid 4 has slope 2; netuid 0 is a single degenerate sample.
    assert trends[1].slope == Decimal("2.000000")
    assert trends[0].is_degenerate
    assert trends[0].sample_count == 1


def test_negative_slope_with_large_magnitude():
    trend = estimate_burn_rate_trend(series([(0, 1000), (1, 0)]))
    assert trend.direction == DIRECTION_DOWN
    assert trend.slope == Decimal("-1000.000000")
    assert trend.intercept == Decimal("1000.000000")
    assert trend.relative_slope_pct == Decimal("-200.0000")


def test_fractional_rates_with_many_decimals():
    trend = estimate_burn_rate_trend(
        series([(0, "0.000001"), (1, "0.000003"), (2, "0.000005")])
    )
    assert trend.direction == DIRECTION_UP
    assert trend.slope == Decimal("0.000002")
    assert trend.intercept == Decimal("0.000001")
    assert trend.mean_burn_rate == Decimal("0.000003")


def test_decimal_with_exponent_notation_is_accepted():
    trend = estimate_burn_rate_trend([(0, "1e-3"), (1, "2E-3")])
    assert trend.slope == Decimal("0.001000")
    assert trend.intercept == Decimal("0.001000")


def test_trends_accepts_series_object_with_netuids():
    ts = BurnRateTrendSeries(
        [sample(0, 1, 1), sample(1, 3, 1), sample(0, 5, 2), sample(1, 4, 2)]
    )
    trends = estimate_burn_rate_trends(ts)
    assert [t.netuid for t in trends] == [1, 2]
    assert [t.direction for t in trends] == [DIRECTION_UP, DIRECTION_DOWN]


def test_rise_threshold_zero_explicitly_is_same_as_default():
    data = series([(0, 1), (1, 2)])
    assert estimate_burn_rate_trend(data, rise_threshold=0) == estimate_burn_rate_trend(data)
    assert estimate_burn_rate_trend(data, rise_threshold=Decimal(0)).rise_threshold == Decimal(0)


def test_rise_threshold_alias_without_main_argument_does_not_conflict():
    data = series([(0, 1), (1, 2)])
    trend = estimate_burn_rate_trend(data, min_slope=5)
    assert trend.direction == DIRECTION_FLAT
    assert trend.rise_threshold == Decimal(5)
    trend = estimate_burn_rate_trends(data, min_slope=5)[0]
    assert trend.direction == DIRECTION_FLAT


def test_relative_threshold_default_record_threshold_is_zero():
    data = series([(0, 3), (1, 5), (2, 7)])
    trend = estimate_burn_rate_trend(data, rise_pct_threshold=10)
    assert trend.rise_threshold == DEFAULT_RISE_THRESHOLD
    assert trend.direction == DIRECTION_UP


def test_samples_are_not_mutated_by_estimation():
    samples = [sample(2, 7), sample(0, 3), sample(1, 5)]
    before = list(samples)
    estimate_burn_rate_trend(samples)
    estimate_burn_rate_trends(samples)
    assert samples == before


def test_namedtuple_with_wrong_fields_falls_back_to_pair_form():
    # A 2-field namedtuple without block/burn_rate names is read as a pair.
    Other = namedtuple("Other", "x y")
    trend = estimate_burn_rate_trend([Other(0, 1), Other(1, 2)])
    assert trend.slope == Decimal("1.000000")
    # A namedtuple with the required field names is read by name.
    Extra = namedtuple("Extra", "block burn_rate note")
    decoded = estimate_burn_rate_trend([Extra(0, 1, "a"), Extra(1, 2, "b")])
    assert decoded.slope == Decimal("1.000000")
    # A namedtuple with the required names but a non-numeric burn_rate field
    # is rejected by the named lookup (the note field is ignored).
    Bad = namedtuple("Bad", "block burn_rate")
    with pytest.raises(TypeError):
        estimate_burn_rate_trend([Bad(0, 1.5)])
    # A namedtuple with too many fields is never read as a pair.
    with pytest.raises(ValueError):
        estimate_burn_rate_trend([namedtuple("Three", "a b c")(0, 1, 2)])


# --------------------------------------------------------------------------
# Determinism, context independence, quantization
# --------------------------------------------------------------------------


def test_results_do_not_depend_on_caller_decimal_context():
    data = series([(0, "1"), (1, "2"), (2, "2"), (3, "5")])
    expected = estimate_burn_rate_trend(data)
    with localcontext() as ctx:
        ctx.prec = 4
        ctx.Emax = 9
        ctx.Emin = -9
        actual = estimate_burn_rate_trend(data)
    assert actual == expected
    # Blocks 0..3, rates 1, 2, 2, 5: slope 1.2, mean 2.5 -> 48%.
    assert actual.slope == Decimal("1.200000")
    assert actual.mean_burn_rate == Decimal("2.500000")
    assert actual.relative_slope_pct == Decimal("48.0000")


def test_results_are_repeatable_and_order_independent():
    data = series([(0, 2), (1, 1), (2, 4), (3, 3), (4, 6)])
    first = estimate_burn_rate_trend(data)
    second = estimate_burn_rate_trend(data)
    assert first == second
    reversed_trend = estimate_burn_rate_trend(list(reversed(data)))
    assert reversed_trend == first


def test_reported_values_are_quantized_to_their_quantum():
    trend = estimate_burn_rate_trend(series([(0, "0.1"), (1, "0.2"), (2, "0.4")]))
    for value in (trend.slope, trend.intercept, trend.predicted_change, trend.mean_burn_rate):
        assert value.as_tuple().exponent == RATE_QUANTUM.as_tuple().exponent
    assert trend.relative_slope_pct.as_tuple().exponent == PERCENT_QUANTUM.as_tuple().exponent
    assert trend.rise_threshold.as_tuple().exponent == 0


def test_half_even_rounding_through_public_api():
    # Mean of [0, 0, 0, 0, 0, 0, 0, 1] is 1/8 = 0.125 -> 0.125000 exact.
    # Construct an exact midpoint at the sixth decimal: mean = 1/2000000.
    # Two samples with rates 0 and 1/1000000 -> mean 1/2000000 = 0.0000005,
    # which is exactly halfway between 0.000000 and 0.000001 -> rounds to even 0.
    half_even_down = estimate_burn_rate_trend([(0, 0), (1, "0.000001")])
    assert half_even_down.mean_burn_rate == Decimal("0.000000")
    # Mean 3/2000000 = 0.0000015 -> rounds to even 0.000002.
    half_even_up = estimate_burn_rate_trend([(0, "0.000001"), (1, "0.000002")])
    assert half_even_up.mean_burn_rate == Decimal("0.000002")


def test_exact_small_slope_rounds_to_zero_but_is_not_flat():
    # Two samples 2_000_000 blocks apart with rates 0 and 1: slope 1/2e6
    # = 0.0000005 -> quantized slope 0.000000 (half-even), yet exact slope is
    # positive so the trend is classified as up.
    trend = estimate_burn_rate_trend([(0, 0), (2_000_000, 1)])
    assert trend.slope == Decimal("0.000000")
    assert trend.direction == DIRECTION_UP
    assert trend.predicted_change == Decimal("1.000000")


def test_large_values_remain_exact():
    base = 10**25
    trend = estimate_burn_rate_trend(
        [(0, base), (1, base + 3), (2, base + 6)]
    )
    assert trend.slope == Decimal("3.000000")
    assert trend.intercept == Decimal(base)
    assert trend.mean_burn_rate == Decimal(base + 3)
    assert trend.direction == DIRECTION_UP


def test_pure_fraction_fit_matches_fraction_reference():
    # Cross-check slope against an explicit Fraction computation.
    spec = [(3, "1.5"), (7, "2.25"), (12, "2.5"), (20, "4.75")]
    points = [(Fraction(Decimal(rate)), block) for block, rate in spec]
    n = len(points)
    mean_x = Fraction(sum(b for _, b in points), n)
    mean_y = sum((r for r, _ in points), Fraction(0)) / n
    slope = sum(((b - mean_x) * (r - mean_y) for r, b in points), Fraction(0)) / sum(
        ((b - mean_x) ** 2 for _, b in points), Fraction(0)
    )
    trend = estimate_burn_rate_trend(series(spec))
    # Both round to six places; recompute with the module's quantizer.
    from subnet_upgrade_radar.burn_rate_trend_estimator import _quantize

    assert trend.slope == _quantize(slope, RATE_QUANTUM)
    assert trend.direction == (DIRECTION_UP if slope > 0 else DIRECTION_DOWN)
    assert trend.intercept == _quantize(mean_y - slope * mean_x, RATE_QUANTUM)
    assert trend.predicted_change == _quantize(slope * (20 - 3), RATE_QUANTUM)
