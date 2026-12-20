"""Tests for the per-subnet block-interval tempo jitter anomaly tracker."""

import math
import random
import statistics
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.tempo_jitter_anomaly_tracker import (
    DEFAULT_BLOCK_TIME_S,
    DEFAULT_EPSILON,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_TEMPO,
    DEFAULT_WINDOW,
    DEFAULT_Z_THRESHOLD,
    MAD_SCALE,
    OUTCOME_ANOMALY,
    OUTCOME_NORMAL,
    OUTCOME_SEVERE,
    OUTCOME_WARMUP,
    OUTCOMES,
    TempoJitterAnomaly,
    track_tempo_jitter,
    trackTempoJitter,
)

# Most tests work in seconds with the expected interval pinned to 12 s so the
# 360-block default tempo does not turn every 12 s gap into a large negative
# jitter.
E = {"expected_interval_s": 12.0}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def rows_from_intervals(netuid, intervals, *, start_block=0, start_time=0.0):
    """Build connected block rows from a list of intervals (seconds)."""
    rows = [{"netuid": netuid, "block": start_block, "timestamp": start_time}]
    block, when = start_block, start_time
    for gap in intervals:
        block += 1
        when += gap
        rows.append({"netuid": netuid, "block": block, "timestamp": when})
    return rows


def constant_then_outlier(netuid=1, base=12.0, count=10, outlier=120.0):
    """``count`` steady intervals followed by one outlier interval."""
    return rows_from_intervals(netuid, [base] * count + [outlier])


def outcomes(records):
    return [record.outcome for record in records]


def anomalies(records):
    return [r.sequence for r in records if r.is_anomaly]


def seqs(records, netuid=None):
    return [r.sequence for r in records if netuid is None or r.netuid == netuid]


# --------------------------------------------------------------------------
# Exported surface and constants
# --------------------------------------------------------------------------


def test_public_constants():
    assert DEFAULT_BLOCK_TIME_S == 12.0
    assert DEFAULT_TEMPO == 360
    assert DEFAULT_WINDOW == 30
    assert DEFAULT_MIN_SAMPLES == 3
    assert DEFAULT_Z_THRESHOLD == 2.5
    assert DEFAULT_EPSILON == 1e-9
    assert MAD_SCALE == pytest.approx(1.4826)
    assert OUTCOMES == ("warmup", "normal", "anomaly", "severe")
    assert (OUTCOME_WARMUP, OUTCOME_NORMAL, OUTCOME_ANOMALY, OUTCOME_SEVERE) == OUTCOMES


def test_snake_case_alias_is_the_same_function():
    assert track_tempo_jitter is trackTempoJitter
    data = constant_then_outlier()
    assert track_tempo_jitter(data, E) == trackTempoJitter(data, E)


def test_record_is_frozen_and_hashable():
    record = trackTempoJitter(constant_then_outlier(), E)[-1]
    assert isinstance(record, TempoJitterAnomaly)
    assert hash(record) == hash(record)
    with pytest.raises(FrozenInstanceError):
        record.outcome = "normal"  # type: ignore[misc]


def test_record_is_anomaly_property():
    records = trackTempoJitter(constant_then_outlier(), severe_threshold=50)
    assert [r.is_anomaly for r in records] == [False] * 10 + [True]
    assert records[-1].outcome == OUTCOME_SEVERE
    assert trackTempoJitter(rows_from_intervals(1, [12.0] * 5), E)[-1].is_anomaly is False


# --------------------------------------------------------------------------
# Happy paths
# --------------------------------------------------------------------------


def test_empty_input_returns_empty_list():
    assert trackTempoJitter([]) == []
    assert trackTempoJitter(iter(())) == []


def test_single_observation_has_no_interval():
    assert trackTempoJitter([{"netuid": 1, "block": 0, "timestamp": 0}]) == []


def test_steady_subnet_is_all_normal_after_warmup():
    records = trackTempoJitter(rows_from_intervals(7, [12.0] * 8), E)
    assert len(records) == 8
    assert outcomes(records) == [OUTCOME_WARMUP] * 3 + [OUTCOME_NORMAL] * 5
    for position, record in enumerate(records):
        assert record.netuid == 7
        assert record.sequence == position
        assert record.block == position + 1
        assert record.previous_block == position
        assert record.interval_s == 12.0
        assert record.expected_interval_s == 12.0
        assert record.jitter_s == 0.0
        assert record.jitter_pct == 0.0
        assert record.absolute_deviation_s == 0.0
        assert record.window_size == position
        assert record.z_score in (None, 0.0)
        assert record.z_threshold == DEFAULT_Z_THRESHOLD
        assert record.severe_threshold is None


def test_warmup_records_have_no_z_score_or_baseline():
    records = trackTempoJitter(
        rows_from_intervals(1, [12.0] * 6 + [36.0]),
        expected_interval_s=12.0,
    )
    assert outcomes(records) == [OUTCOME_WARMUP] * 3 + [OUTCOME_NORMAL] * 3 + [OUTCOME_ANOMALY]
    for position in range(3):
        warm = records[position]
        assert warm.outcome == OUTCOME_WARMUP
        assert warm.z_score is None
        assert warm.baseline_mean_s is None
        assert warm.baseline_std_s is None
        assert warm.window_size == position
    normal = records[3]
    assert normal.outcome == OUTCOME_NORMAL
    assert normal.z_score == 0.0
    assert normal.baseline_mean_s == 12.0
    assert normal.baseline_std_s == 0.0
    assert normal.window_size == 3
    anomaly = records[-1]
    assert anomaly.outcome == OUTCOME_ANOMALY
    assert anomaly.z_score == pytest.approx(24.0 / DEFAULT_EPSILON)
    assert anomaly.window_size == 6
    # Adding a severe tier turns the same outlier into a severe record.
    severe = trackTempoJitter(
        rows_from_intervals(1, [12.0] * 6 + [36.0]),
        expected_interval_s=12.0,
        severe_threshold=3.0,
    )
    assert severe[-1].outcome == OUTCOME_SEVERE
    assert [r.outcome for r in severe[:-1]] == [r.outcome for r in records[:-1]]


def test_full_record_fields_for_one_anomaly():
    # The five intervals are 10, 12, 12, 12 and 74 seconds.
    data = [
        {"netuid": 1, "block": 1, "timestamp": 0},
        {"netuid": 1, "block": 2, "timestamp": 10},
        {"netuid": 1, "block": 3, "timestamp": 22},
        {"netuid": 1, "block": 4, "timestamp": 34},
        {"netuid": 1, "block": 5, "timestamp": 46},
        {"netuid": 1, "block": 6, "timestamp": 120},
    ]
    records = trackTempoJitter(data, E)
    assert len(records) == 5
    record = records[-1]
    baseline = [10.0, 12.0, 12.0, 12.0]
    assert record == TempoJitterAnomaly(
        netuid=1,
        block=6,
        previous_block=5,
        sequence=4,
        timestamp="1970-01-01T00:02:00Z",
        previous_timestamp="1970-01-01T00:00:46Z",
        interval_s=74.0,
        expected_interval_s=12.0,
        jitter_s=62.0,
        jitter_pct=100.0 * 62.0 / 12.0,
        window_size=4,
        baseline_mean_s=11.5,
        baseline_std_s=1.0,
        z_score=62.5,
        outcome=OUTCOME_ANOMALY,
        z_threshold=DEFAULT_Z_THRESHOLD,
        severe_threshold=None,
        absolute_deviation_s=62.0,
        expected_tempo=None,
    )
    assert record.baseline_mean_s == statistics.fmean(baseline)
    assert record.baseline_std_s == statistics.stdev(baseline)
    assert record.z_score == (74.0 - statistics.fmean(baseline)) / statistics.stdev(baseline)


def test_expected_interval_uses_tempo_and_block_time():
    data = rows_from_intervals(1, [72.0, 72.0, 72.0, 72.0, 72.0, 500.0])
    records = trackTempoJitter(data, tempo=1, block_time_s=72)
    assert [r.expected_interval_s for r in records] == [72.0] * 6
    assert records[-1].interval_s == 500.0
    assert records[-1].jitter_s == 428.0
    assert records[-1].jitter_pct == pytest.approx(100.0 * 428.0 / 72.0)
    assert records[-1].outcome == OUTCOME_ANOMALY
    assert records[-1].expected_tempo == 1
    assert records[-1].z_threshold == DEFAULT_Z_THRESHOLD


def test_tempo_times_block_time_defines_expected_interval():
    # A 2-block tempo at 6 s per block expects a 12 s interval.
    data = rows_from_intervals(1, [12.0] * 5 + [36.0])
    by_tempo = trackTempoJitter(data, tempo=2, block_time_s=6.0)
    by_interval = trackTempoJitter(data, expected_interval_s=12.0)
    assert by_tempo[-1].expected_interval_s == by_interval[-1].expected_interval_s == 12.0
    assert by_tempo[-1].expected_tempo == 2
    assert by_interval[-1].expected_tempo is None
    assert by_tempo[-1].z_score == pytest.approx(by_interval[-1].z_score)
    # Zero tempo is rejected; tempo must be at least one block.
    with pytest.raises(ValueError, match="tempo must be >= 1"):
        trackTempoJitter(data, tempo=0)


def test_expected_interval_option_sets_expected_directly():
    data = rows_from_intervals(1, [72.0] * 5 + [500.0])
    records = trackTempoJitter(data, expected_interval_s=72)
    assert records[-1].expected_interval_s == 72.0
    assert records[-1].expected_tempo is None
    assert records[-1].outcome == OUTCOME_ANOMALY
    assert all(r.expected_tempo is None for r in records)


def test_outlier_is_flagged_after_a_steady_history():
    records = trackTempoJitter(constant_then_outlier(base=12.0, count=10, outlier=120.0), E)
    assert outcomes(records)[:10] == [OUTCOME_WARMUP] * 3 + [OUTCOME_NORMAL] * 7
    outlier = records[-1]
    assert outlier.outcome == OUTCOME_ANOMALY
    assert outlier.window_size == 10
    assert outlier.baseline_mean_s == 12.0
    assert outlier.baseline_std_s == 0.0
    # Constant baseline: the zero dispersion falls back to epsilon.
    assert outlier.z_score == pytest.approx(108.0 / DEFAULT_EPSILON)


def test_slow_spike_and_fast_dip_are_both_flagged():
    intervals = [60.0, 61.0, 59.0, 60.0, 180.0, 60.0, 60.0, 60.0, 1.0]
    records = trackTempoJitter(
        rows_from_intervals(1, intervals),
        tempo=1,
        block_time_s=60,
        z_threshold=2.0,
    )
    flagged = {r.sequence: r for r in records if r.is_anomaly}
    # The 180 s spike is flagged on its own.  The 1 s dip is scored against a
    # history still holding the spike and lands below the threshold.
    assert set(flagged) == {4}
    assert flagged[4].interval_s == 180.0
    assert flagged[4].z_score > 2.0
    assert records[8].interval_s == 1.0
    assert records[8].z_score < 0
    assert records[8].jitter_s == -59.0
    # With the spike aged out of a short window the dip is flagged instead.
    short = trackTempoJitter(
        rows_from_intervals(1, [60.0] * 4 + [1.0]),
        tempo=1,
        block_time_s=60,
        window=3,
    )
    assert set(anomalies(short)) == {4}
    assert short[-1].z_score < 0
    assert short[-1].outcome == OUTCOME_ANOMALY


def test_negative_jitter_reported_for_fast_blocks():
    records = trackTempoJitter(
        rows_from_intervals(1, [12.0] * 5 + [6.0]), z_threshold=2, **E
    )
    last = records[-1]
    assert last.jitter_s == -6.0
    assert last.jitter_pct == -50.0
    assert last.absolute_deviation_s == 6.0
    assert last.outcome == OUTCOME_ANOMALY
    assert last.z_score < 0


def test_z_score_formula_matches_mean_and_sample_standard_deviation():
    intervals = [10.0, 11.0, 12.0, 13.0, 14.0, 40.0]
    records = trackTempoJitter(
        rows_from_intervals(1, intervals), expected_interval_s=12.0, window=3
    )
    last = records[-1]
    window = intervals[2:5]  # the three intervals before the outlier
    expected = (40.0 - statistics.fmean(window)) / statistics.stdev(window)
    assert last.window_size == 3
    assert last.baseline_mean_s == pytest.approx(statistics.fmean(window))
    assert last.baseline_std_s == pytest.approx(statistics.stdev(window))
    assert last.z_score == pytest.approx(expected)
    # statistics.stdev uses the n - 1 denominator, so the z-score is
    # (40 - 13) / 1.0 rather than (40 - 13) / sqrt(2/3) = 19.80.
    population = math.sqrt(sum((v - 13.0) ** 2 for v in window) / 3)
    assert last.baseline_std_s != pytest.approx(population)
    assert last.baseline_std_s == 1.0
    assert last.z_score == 27.0


def test_z_threshold_is_inclusive():
    base = [12.0] * 5 + [18.0]
    records = trackTempoJitter(rows_from_intervals(1, base), expected_interval_s=12.0)
    z = records[-1].z_score
    assert z == pytest.approx(6.0 / DEFAULT_EPSILON)
    at_threshold = trackTempoJitter(
        rows_from_intervals(1, base), expected_interval_s=12.0, z_threshold=z
    )
    assert at_threshold[-1].outcome == OUTCOME_ANOMALY
    just_above = trackTempoJitter(
        rows_from_intervals(1, base), expected_interval_s=12.0, z_threshold=z * (1 + 1e-12)
    )
    assert just_above[-1].outcome == OUTCOME_NORMAL


def test_severe_threshold_is_inclusive_and_must_not_be_below_z_threshold():
    data = rows_from_intervals(1, [12.0] * 5 + [18.0])
    # A tiny 2 s deviation against a constant baseline gives z = 2e9.
    probe = trackTempoJitter(data, expected_interval_s=12.0, severe_threshold=1e12)
    z = probe[-1].z_score
    assert z == pytest.approx(6.0 / DEFAULT_EPSILON)
    assert probe[-1].outcome == OUTCOME_ANOMALY
    at_severe = trackTempoJitter(
        data, expected_interval_s=12.0, z_threshold=1.0, severe_threshold=z
    )
    assert at_severe[-1].outcome == OUTCOME_SEVERE
    assert at_severe[-1].severe_threshold == z
    above_severe = trackTempoJitter(
        data, expected_interval_s=12.0, z_threshold=1.0, severe_threshold=z * (1 + 1e-12)
    )
    assert above_severe[-1].outcome == OUTCOME_ANOMALY
    with pytest.raises(ValueError, match="severe_threshold must be >= z_threshold"):
        trackTempoJitter(data, expected_interval_s=12.0, z_threshold=3.0, severe_threshold=2.0)
    # Equal thresholds are fine: every anomaly is then severe.
    equal = trackTempoJitter(
        rows_from_intervals(1, [12.0] * 4 + [30.0]),
        expected_interval_s=12.0,
        z_threshold=z,
        severe_threshold=z,
    )
    assert equal[-1].outcome == OUTCOME_SEVERE
    # Without an explicit z_threshold the default 2.5 still applies.
    with pytest.raises(ValueError, match="severe_threshold must be >= z_threshold"):
        trackTempoJitter(data, expected_interval_s=12.0, severe_threshold=2.0)


def test_severe_none_disables_the_severe_tier():
    data = rows_from_intervals(1, [12.0] * 5 + [500.0])
    records = trackTempoJitter(data, expected_interval_s=12.0, severe_threshold=None)
    assert records[-1].outcome == OUTCOME_ANOMALY
    assert records[-1].severe_threshold is None


def test_normally_distributed_intervals_detect_injected_shift():
    rng = random.Random(1234)
    intervals = [rng.gauss(12.0, 0.5) for _ in range(200)]
    intervals.insert(121, 15.0)  # +6 sigma
    data = rows_from_intervals(1, intervals)
    records = trackTempoJitter(data, window=30, **E)
    flagged = [r.sequence for r in records if r.is_anomaly]
    # The seeded draw is Gaussian with sigma 0.5 s; at a 12 s expectation the
    # injected 15 s point scores well over 5, and a handful of ordinary points
    # in the tail cross the default 2.5 threshold.
    assert 121 in flagged
    assert records[121].z_score > 5.0
    assert len(flagged) < 10
    assert flagged == [r.sequence for r in records if r.is_anomaly]
    for record in records:
        assert (record.z_score is None) == (record.outcome == OUTCOME_WARMUP)
        if record.outcome == OUTCOME_NORMAL:
            assert abs(record.z_score) < record.z_threshold
    # At a stricter threshold only the injected point remains.
    strict = trackTempoJitter(data, window=30, z_threshold=5.0, **E)
    assert anomalies(strict) == [121]
    # With ``min_samples=1`` every interval is scored and the threshold is
    # still crossable only when the history has some spread -- a constant
    # history uses epsilon and flags any deviation.
    scored = trackTempoJitter(data, window=30, min_samples=1, **E)
    assert scored[0].outcome == OUTCOME_WARMUP
    assert 121 in anomalies(scored)


# --------------------------------------------------------------------------
# Per-subnet grouping and ordering
# --------------------------------------------------------------------------


def test_two_subnets_are_tracked_independently():
    steady = rows_from_intervals(1, [12.0] * 8)
    spike = rows_from_intervals(2, [12.0] * 6 + [60.0, 12.0])
    records = trackTempoJitter(steady + spike, E)
    subnet_1 = [r for r in records if r.netuid == 1]
    subnet_2 = [r for r in records if r.netuid == 2]
    assert seqs(subnet_1) == list(range(8))
    assert seqs(subnet_2) == list(range(8))
    assert anomalies(subnet_1) == []
    assert anomalies(subnet_2) == [6]
    assert subnet_2[6].window_size == 6
    assert subnet_2[6].baseline_mean_s == 12.0
    assert subnet_2[6].interval_s == 60.0


def test_one_subnet_outlier_does_not_shift_other_subnet_baseline():
    noisy = rows_from_intervals(1, [12.0, 12.0, 12.0, 1000.0, 12.0, 12.0, 12.0])
    quiet = rows_from_intervals(2, [12.0] * 7)
    records = trackTempoJitter(quiet + noisy, E)
    quiet_records = [r for r in records if r.netuid == 2]
    assert all(r.baseline_mean_s in (None, 12.0) for r in quiet_records)
    assert all(r.baseline_std_s in (None, 0.0) for r in quiet_records)
    assert anomalies(quiet_records) == []
    assert anomalies([r for r in records if r.netuid == 1]) == [3]


def test_records_ordered_by_netuid_then_sequence():
    data = (
        rows_from_intervals(5, [12.0] * 3)
        + rows_from_intervals(1, [12.0] * 4)
        + rows_from_intervals(3, [12.0] * 2)
    )
    random.Random(7).shuffle(data)
    records = trackTempoJitter(data, E)
    keys = [(r.netuid, r.sequence, r.block) for r in records]
    assert keys == sorted(keys)
    assert [r.netuid for r in records] == [1, 1, 1, 1, 3, 3, 5, 5, 5]
    assert seqs(records, 1) == [0, 1, 2, 3]
    assert seqs(records, 3) == [0, 1]
    assert seqs(records, 5) == [0, 1, 2]


def test_result_is_independent_of_input_order():
    data = []
    for netuid, gaps in ((1, [12.0, 13.0, 11.5, 12.0, 40.0, 12.0, 12.2]),
                         (4, [12.0, 12.0, 12.0, 12.0, 300.0])):
        data += rows_from_intervals(netuid, gaps)
    expected = trackTempoJitter(data, window=5, **E)
    rng = random.Random(99)
    for _ in range(5):
        shuffled = data[:]
        rng.shuffle(shuffled)
        assert trackTempoJitter(shuffled, window=5, **E) == expected
    assert trackTempoJitter(list(reversed(data)), window=5, **E) == expected


def test_interleaved_subnet_rows_are_regrouped():
    # Each subnet has its own tempo (12 s, 18 s, 24 s, ...), so the same
    # observed gap is normal on one subnet and anomalous on another.
    gaps = {netuid: 12.0 * (netuid + 1) for netuid in range(4)}
    per_subnet = [rows_from_intervals(netuid, [gaps[netuid]] * 8) for netuid in range(4)]
    interleaved = [row for group in zip(*per_subnet) for row in group]
    expected = trackTempoJitter([row for group in per_subnet for row in group], E)
    records = trackTempoJitter(interleaved, E)
    assert records == expected
    assert len(records) == 4 * 8
    for netuid in range(4):
        own = [r for r in records if r.netuid == netuid]
        assert [r.sequence for r in own] == list(range(8))
        assert own[3].baseline_mean_s == pytest.approx(gaps[netuid])
        assert own[3].jitter_s == pytest.approx(gaps[netuid] - 12.0)
        # A steady subnet is normal whatever its own tempo, even when another
        # subnet's intervals are much larger.
        assert own[3].outcome == OUTCOME_NORMAL
        assert not any(r.is_anomaly for r in own)


def test_netuid_digit_strings_and_int_spellings_are_equivalent():
    # Blocks 0..3 are written with a digit-string netuid, blocks 4..6 with an
    # int netuid; both spellings name subnet 3 and form one timeline.
    first = rows_from_intervals("3", [12.0] * 3)
    assert [row["block"] for row in first] == [0, 1, 2, 3]
    second = rows_from_intervals(3, [12.0] * 2, start_block=4, start_time=48.0)
    assert [row["block"] for row in second] == [4, 5, 6]
    records = trackTempoJitter(first + second, E)
    assert {r.netuid for r in records} == {3}
    assert len(records) == 6
    assert seqs(records) == list(range(6))
    assert records == trackTempoJitter(rows_from_intervals(3, [12.0] * 6), E)
    padded = trackTempoJitter(rows_from_intervals(" 3 ", [12.0] * 4), E)
    assert [r.netuid for r in padded] == [3, 3, 3, 3]
    # A digit string and an int that name the same subnet share its blocks,
    # so overlapping block numbers are duplicates.
    clash = rows_from_intervals("3", [12.0] * 3) + rows_from_intervals(3, [12.0] * 3)
    with pytest.raises(ValueError, match="subnet 3: duplicate block numbers"):
        trackTempoJitter(clash, E)


def test_rows_without_block_numbers_are_ordered_by_timestamp():
    data = [
        {"netuid": 2, "timestamp": 12.0},
        {"netuid": 2, "timestamp": 0.0},
        {"netuid": 2, "timestamp": 60.0},
        {"netuid": 2, "timestamp": 36.0},
        {"netuid": 2, "timestamp": 24.0},
    ]
    records = trackTempoJitter(data, E)
    # Sorted timestamps 0, 12, 24, 36, 60 give gaps 12, 12, 12 and 24.
    assert [r.interval_s for r in records] == [12.0, 12.0, 12.0, 24.0]
    assert [r.timestamp for r in records] == [
        "1970-01-01T00:00:12Z",
        "1970-01-01T00:00:24Z",
        "1970-01-01T00:00:36Z",
        "1970-01-01T00:01:00Z",
    ]
    assert all(r.block is None and r.previous_block is None for r in records)
    assert outcomes(records) == [OUTCOME_WARMUP] * 3 + [OUTCOME_ANOMALY]
    assert records[-1].baseline_std_s == 0.0
    assert records[-1].jitter_s == 12.0
    assert records[-1].z_score == pytest.approx(12.0 / DEFAULT_EPSILON)


def test_block_numbers_define_the_order_not_input_order():
    data = [
        {"netuid": 1, "block": 3, "timestamp": 24.0},
        {"netuid": 1, "block": 1, "timestamp": 0.0},
        {"netuid": 1, "block": 2, "timestamp": 12.0},
        {"netuid": 1, "block": 5, "timestamp": 60.0},
        {"netuid": 1, "block": 4, "timestamp": 36.0},
    ]
    records = trackTempoJitter(data, E)
    assert [r.block for r in records] == [2, 3, 4, 5]
    assert [r.previous_block for r in records] == [1, 2, 3, 4]


def test_explicit_interval_is_used_instead_of_timestamp_gap():
    data = [
        {"netuid": 1, "block": 0, "timestamp": 0.0},
        {"netuid": 1, "block": 1, "timestamp": 999.0, "interval": 12.0},
        {"netuid": 1, "block": 2, "timestamp": 1998.0, "interval": 12.0},
        {"netuid": 1, "block": 3, "timestamp": 5000.0, "interval": 12.0},
        {"netuid": 1, "block": 4, "timestamp": 5000.5, "interval": 13.0},
    ]
    records = trackTempoJitter(data, E)
    assert [r.interval_s for r in records] == [12.0, 12.0, 12.0, 13.0]
    assert outcomes(records) == [OUTCOME_WARMUP] * 3 + [OUTCOME_ANOMALY]
    assert records[3].baseline_mean_s == 12.0
    assert records[3].baseline_std_s == 0.0
    assert records[3].z_score == pytest.approx(1.0 / DEFAULT_EPSILON)
    assert records[3].timestamp == "1970-01-01T01:23:20.500000Z"
    # The large timestamp gaps were ignored in favour of the explicit values.
    assert records[0].timestamp == "1970-01-01T00:16:39Z"


def test_timestamp_strings_are_accepted_and_normalized_to_utc():
    data = [
        {"netuid": 1, "block": 0, "timestamp": "2026-01-01T00:00:00Z"},
        {"netuid": 1, "block": 1, "timestamp": "2026-01-01T00:00:12Z"},
        {"netuid": 1, "block": 2, "timestamp": "2026-01-01T02:00:24+02:00"},
        {"netuid": 1, "block": 3, "timestamp": "2026-01-01T00:00:36"},
    ]
    records = trackTempoJitter(data, E)
    assert [r.interval_s for r in records] == [12.0, 12.0, 12.0]
    assert records[-1].timestamp == "2026-01-01T00:00:36Z"
    assert records[-1].previous_timestamp == "2026-01-01T00:00:24Z"


def test_mixed_numeric_and_iso_timestamps_compare_equal():
    numeric = rows_from_intervals(1, [12.0] * 4)
    assert numeric[2]["timestamp"] == 24.0
    iso = [
        {"netuid": 1, "block": i, "timestamp": f"1970-01-01T00:{i * 12 // 60:02d}:{i * 12 % 60:02d}Z"}
        for i in range(5)
    ]
    assert trackTempoJitter(iso, E) == trackTempoJitter(numeric, E)
    assert trackTempoJitter(iso, E)[-1].timestamp == "1970-01-01T00:00:48Z"


def test_timestamps_parse_float_noise_to_clean_iso_strings():
    data = rows_from_intervals(1, [12.0, 12.0, 12.0, 12.1])
    records = trackTempoJitter(data, E)
    assert records[-1].timestamp == "1970-01-01T00:00:48.100000Z"
    assert records[-1].previous_timestamp == "1970-01-01T00:00:36Z"
    noisy = [{"netuid": 1, "block": i, "timestamp": i * 0.1} for i in range(4)]
    assert trackTempoJitter(noisy, E)[-1].timestamp == "1970-01-01T00:00:00.300000Z"


def test_pair_observations_are_accepted():
    data = [(0.0, 1), (12.0, 1), (24.0, 1), (36.0, 1)]
    records = trackTempoJitter(data, E)
    assert [r.interval_s for r in records] == [12.0, 12.0, 12.0]
    assert all(r.block is None for r in records)
    assert seqs(records) == [0, 1, 2]


def test_object_observations_are_accepted():
    class Row:
        def __init__(self, netuid, block, timestamp):
            self.netuid = netuid
            self.block = block
            self.timestamp = timestamp

    data = [Row(2, i, i * 12.0) for i in range(5)]
    records = trackTempoJitter(data, E)
    assert [r.block for r in records] == [1, 2, 3, 4]
    assert outcomes(records) == [OUTCOME_WARMUP] * 3 + [OUTCOME_NORMAL]


def test_datetime_timestamps_are_rejected_as_badly_typed():
    with pytest.raises(TypeError, match="timestamp must be a number or ISO-8601 string"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc)},
                {"netuid": 1, "block": 1, "timestamp": 12.0},
            ]
        )


def test_alternative_field_names_are_accepted():
    data = [
        {"subnet_id": 1, "block_number": 0, "block_time": 0.0},
        {"subnet_id": 1, "block_number": 1, "block_time": 12.0},
        {"subnet_id": 1, "block_number": 2, "block_time": 24.0},
    ]
    records = trackTempoJitter(data, E)
    assert [r.interval_s for r in records] == [12.0, 12.0]
    assert [r.block for r in records] == [1, 2]


def test_generator_input_is_accepted():
    gen = (row for row in rows_from_intervals(1, [12.0] * 5))
    records = trackTempoJitter(gen, E)
    assert len(records) == 5


# --------------------------------------------------------------------------
# Rolling window and minimum samples
# --------------------------------------------------------------------------


def test_window_limits_the_baseline_to_the_preceding_intervals():
    data = rows_from_intervals(1, [12.0] * 5 + [12.5, 12.0, 12.0, 60.0])
    records = trackTempoJitter(data, window=2, min_samples=2, **E)
    assert [r.window_size for r in records] == [0, 1, 2, 2, 2, 2, 2, 2, 2]
    last = records[-1]
    # Only the two intervals before the spike form the baseline.
    assert last.baseline_mean_s == 12.0
    assert last.baseline_std_s == 0.0
    assert last.z_score == pytest.approx(48.0 / DEFAULT_EPSILON)
    assert last.outcome == OUTCOME_ANOMALY


def test_window_zero_uses_all_previous_intervals():
    data = rows_from_intervals(1, [12.0] * 6 + [24.0])
    records = trackTempoJitter(data, window=0, min_samples=1, **E)
    assert [r.window_size for r in records] == [0, 1, 2, 3, 4, 5, 6]
    assert records[1].z_score == 0.0
    assert records[-1].baseline_mean_s == 12.0
    assert records[-1].z_score == pytest.approx(12.0 / DEFAULT_EPSILON)


def test_window_alias_names():
    data = rows_from_intervals(1, [12.0] * 8)
    assert trackTempoJitter(data, window=3, **E) == trackTempoJitter(data, window_size=3, **E)
    assert trackTempoJitter(data, window=3, **E) == trackTempoJitter(data, lookback=3, **E)
    assert [r.window_size for r in trackTempoJitter(data, lookback=3, **E)] == [
        0, 1, 2, 3, 3, 3, 3, 3
    ]


def test_min_samples_controls_warmup():
    data = rows_from_intervals(1, [12.0] * 7)
    default = trackTempoJitter(data, E)
    assert outcomes(default)[:4] == [OUTCOME_WARMUP] * 3 + [OUTCOME_NORMAL]
    one = trackTempoJitter(data, min_samples=1, **E)
    assert one[0].outcome == OUTCOME_WARMUP
    assert all(r.outcome == OUTCOME_NORMAL for r in one[1:])
    plenty = trackTempoJitter(data, min_samples=100, **E)
    assert all(r.outcome == OUTCOME_WARMUP for r in plenty)
    assert all(r.z_score is None for r in plenty)
    assert trackTempoJitter(data, min_periods=1, **E) == one


def test_window_smaller_than_min_samples_never_scores():
    data = rows_from_intervals(1, [12.0] * 10 + [1000.0])
    records = trackTempoJitter(data, window=2, min_samples=3, **E)
    assert all(r.outcome == OUTCOME_WARMUP for r in records)
    assert all(r.z_score is None for r in records)
    assert all(r.window_size <= 2 for r in records)


def test_earlier_outlier_ages_out_of_the_window():
    data = rows_from_intervals(1, [12.0] * 4 + [1000.0] + [12.0] * 4 + [12.4])
    records = trackTempoJitter(data, window=3, min_samples=3, z_threshold=2.0, **E)
    assert records[4].outcome == OUTCOME_ANOMALY
    # The 1000 s interval is at index 4; by the last record the window covers
    # only the three 12 s intervals that follow it.
    last = records[-1]
    assert last.sequence == 9
    assert last.window_size == 3
    assert last.baseline_mean_s == 12.0
    assert last.baseline_std_s == 0.0
    assert last.z_score == pytest.approx(0.4 / DEFAULT_EPSILON)
    assert last.outcome == OUTCOME_ANOMALY


# --------------------------------------------------------------------------
# Robust mode
# --------------------------------------------------------------------------


def test_robust_mode_uses_median_and_scaled_mad():
    intervals = [10.0, 11.0, 12.0, 12.0, 12.0, 12.0, 13.0, 14.0, 60.0]
    records = trackTempoJitter(
        rows_from_intervals(1, intervals), window=8, robust=True, min_samples=3, **E
    )
    last = records[-1]
    baseline = intervals[:8]
    center = statistics.median(baseline)
    mad = statistics.median([abs(v - center) for v in baseline])
    expected = (60.0 - center) / (MAD_SCALE * mad)
    assert center == 12.0
    assert mad == 0.5
    assert last.z_score == pytest.approx(expected)
    assert last.outcome == OUTCOME_ANOMALY
    # The non-robust statistics of the same window are still reported.
    assert last.baseline_mean_s == pytest.approx(statistics.fmean(baseline))
    assert last.baseline_std_s == pytest.approx(statistics.stdev(baseline))


def test_robust_mode_with_zero_mad_falls_back_to_epsilon():
    records = trackTempoJitter(
        rows_from_intervals(1, [12.0] * 5 + [13.0]),
        expected_interval_s=12.0,
        robust=True,
    )
    last = records[-1]
    assert last.baseline_mean_s == 12.0
    assert last.baseline_std_s == 0.0
    assert last.z_score == pytest.approx(1.0 / DEFAULT_EPSILON)
    assert last.outcome == OUTCOME_ANOMALY


def test_robust_mode_is_not_pulled_by_a_prior_outlier_in_the_window():
    intervals = [12.0, 12.0, 12.0, 12.0, 12.0, 500.0, 12.0, 12.0, 12.0, 13.0]
    data = rows_from_intervals(1, intervals)
    robust = trackTempoJitter(data, expected_interval_s=12.0, robust=True, window=6)
    plain = trackTempoJitter(data, expected_interval_s=12.0, window=6)
    assert robust[5].outcome == OUTCOME_ANOMALY
    assert plain[5].outcome == OUTCOME_ANOMALY
    # The 12 s records after the spike: the plain baseline is dragged by the
    # 500 s outlier; the robust center ignores it.  Both still see a perfectly
    # steady 12 s interval after it as a large low z-score, because the
    # history holds only 12 s values except for the spike.
    for index in (6, 7, 8):
        assert plain[index].baseline_mean_s == pytest.approx((5 * 12.0 + 500.0) / 6)
        assert plain[index].baseline_std_s > 150.0
        assert plain[index].z_score == pytest.approx(
            (12.0 - (5 * 12.0 + 500.0) / 6) / statistics.stdev([12.0] * 5 + [500.0])
        )
        assert plain[index].outcome == OUTCOME_NORMAL
        assert robust[index].z_score == 0.0
        assert robust[index].outcome == OUTCOME_NORMAL
    # The last interval is 13 s: plain scores (13 - 93.33) / 199.2 = -0.403,
    # robust scores (13 - 12) / epsilon.
    assert plain[-1].z_score == pytest.approx((13.0 - (5 * 12.0 + 500.0) / 6)
                                              / statistics.stdev([12.0] * 5 + [500.0]))
    assert robust[-1].z_score == pytest.approx(1.0 / DEFAULT_EPSILON)
    assert robust[-1].outcome == OUTCOME_ANOMALY
    assert plain[-1].outcome == OUTCOME_NORMAL


def test_robust_vs_plain_differ_on_a_skewed_window():
    intervals = [11.0, 12.0, 12.0, 12.0, 12.0, 13.0, 40.0]
    data = rows_from_intervals(1, intervals)
    robust = trackTempoJitter(data, expected_interval_s=12.0, robust=True, window=6)
    plain = trackTempoJitter(data, expected_interval_s=12.0, window=6)
    # First skew: a 13 s interval after five 12 s and one 11 s.
    assert robust[5].baseline_mean_s == plain[5].baseline_mean_s == 11.8
    assert robust[5].baseline_std_s == plain[5].baseline_std_s
    # Robust center is 12.0 and the MAD is 0, so scale falls back to epsilon;
    # plain uses the mean 11.8 and stdev.
    assert robust[5].z_score == pytest.approx((13.0 - 12.0) / DEFAULT_EPSILON)
    assert plain[5].z_score == pytest.approx(
        (13.0 - statistics.fmean(intervals[:5])) / statistics.stdev(intervals[:5])
    )
    assert robust[5].outcome == OUTCOME_ANOMALY
    assert plain[5].outcome == OUTCOME_ANOMALY
    # Second skew: the 40 s outlier after a window whose median is 12 and
    # whose MAD is 0 (five of the six values are 12), so the robust scale is
    # the epsilon floor while the plain score uses the mean and stdev.
    assert robust[-1].window_size == 6
    assert robust[-1].baseline_mean_s == plain[-1].baseline_mean_s == 12.0
    window = intervals[:6]
    assert window == [11.0, 12.0, 12.0, 12.0, 12.0, 13.0]
    assert statistics.fmean(window) == 12.0
    assert robust[-1].baseline_std_s == plain[-1].baseline_std_s == pytest.approx(
        statistics.stdev(window)
    )
    assert robust[-1].baseline_std_s == pytest.approx(0.6324555320336759)
    assert robust[-1].z_score == pytest.approx(28.0 / DEFAULT_EPSILON)
    assert plain[-1].z_score == pytest.approx((40.0 - 12.0) / statistics.stdev(window))
    assert robust[-1].z_score != pytest.approx(plain[-1].z_score)
    # Give the window a real MAD (two of six values off-centre) to check the
    # 1.4826 scale: median 12, MAD 0.5, z = 28 / (1.4826 * 0.5).
    spread = [11.0, 11.0, 12.0, 12.0, 13.0, 13.0, 40.0]
    skewed = trackTempoJitter(
        rows_from_intervals(1, spread), expected_interval_s=12.0, robust=True, window=6
    )
    center = statistics.median(spread[:6])
    mad = statistics.median([abs(v - center) for v in spread[:6]])
    assert center == 12.0
    assert mad == 0.5 or mad == 1.0
    assert skewed[-1].z_score == pytest.approx((40.0 - center) / (MAD_SCALE * mad))


def test_robust_alias_use_median():
    data = rows_from_intervals(1, [10.0, 11.0, 12.0, 12.0, 60.0])
    assert trackTempoJitter(data, robust=True, **E) == trackTempoJitter(
        data, use_median=True, **E
    )


def test_constant_baseline_is_scored_against_epsilon():
    records = trackTempoJitter(rows_from_intervals(1, [12.0, 12.0, 12.0, 12.0]), E)
    assert records[-1].z_score == 0.0
    assert records[-1].outcome == OUTCOME_NORMAL
    tiny = trackTempoJitter(
        rows_from_intervals(1, [12.0, 12.0, 12.0, 12.001]),
        expected_interval_s=12.0,
    )
    assert tiny[-1].z_score == pytest.approx(0.001 / DEFAULT_EPSILON)
    assert tiny[-1].outcome == OUTCOME_ANOMALY


def test_epsilon_option_is_used_as_zero_dispersion_scale():
    data = rows_from_intervals(1, [12.0, 12.0, 12.0, 18.0])
    records = trackTempoJitter(data, expected_interval_s=12.0, epsilon=2.0)
    assert records[-1].baseline_std_s == 0.0
    assert records[-1].z_score == pytest.approx(3.0)
    assert records[-1].outcome == OUTCOME_ANOMALY
    assert trackTempoJitter(data, expected_interval_s=12.0, epsilon=2.0) == trackTempoJitter(
        data, expected_interval_s=12.0, min_scale_s=2.0
    )


def test_single_sample_history_has_no_sample_spread():
    # min_samples=1 reports a z-score from a single interval; its "stdev" is
    # reported as 0.0 and the dispersion falls back to epsilon.
    records = trackTempoJitter(
        rows_from_intervals(1, [12.0, 12.0]), min_samples=1, **E
    )
    last = records[-1]
    assert last.window_size == 1
    assert last.baseline_mean_s == 12.0
    assert last.baseline_std_s == 0.0
    assert last.z_score == 0.0
    assert last.outcome == OUTCOME_NORMAL


# --------------------------------------------------------------------------
# anomalous-only filtering
# --------------------------------------------------------------------------


def test_anomalies_only_returns_only_flagged_records():
    data = constant_then_outlier(count=10, outlier=144.0)
    filtered = trackTempoJitter(data, anomalies_only=True, severe_threshold=3, **E)
    assert len(filtered) == 1
    assert filtered[0].sequence == 10
    assert filtered[0].outcome == OUTCOME_SEVERE


def test_include_normal_false_is_the_inverse_of_anomalies_only():
    data = constant_then_outlier(count=10, outlier=144.0)
    assert trackTempoJitter(data, include_normal=False, **E) == trackTempoJitter(
        data, anomalies_only=True, **E
    )
    assert trackTempoJitter(data, include_normal=True, **E) == trackTempoJitter(data, E)


def test_anomalies_only_on_steady_data_returns_empty_list():
    data = rows_from_intervals(1, [12.0] * 10)
    assert trackTempoJitter(data, anomalies_only=True, **E) == []


def test_anomalies_only_does_not_change_scores_of_later_records():
    data = rows_from_intervals(1, [12.0] * 5 + [100.0, 12.0, 12.0, 12.0, 100.0])
    full = trackTempoJitter(data, E)
    filtered = trackTempoJitter(data, anomalies_only=True, **E)
    assert filtered == [r for r in full if r.is_anomaly]
    assert [r.sequence for r in filtered] == [5, 9]
    by_sequence = {r.sequence: r for r in full}
    assert by_sequence[5].z_score == pytest.approx(88.0 / DEFAULT_EPSILON)
    # The 100 s outlier is still inside the baseline for interval 9, so that
    # record's z-score is computed from the same history in both calls.
    assert by_sequence[9].window_size == 9
    history = [12.0] * 5 + [100.0] + [12.0] * 3
    assert by_sequence[9].baseline_mean_s == pytest.approx(statistics.fmean(history))
    assert by_sequence[9].baseline_std_s == pytest.approx(statistics.stdev(history))
    assert by_sequence[9].z_score == pytest.approx(
        (100.0 - statistics.fmean(history)) / statistics.stdev(history)
    )


def test_both_filter_flags_conflict():
    data = constant_then_outlier()
    with pytest.raises(TypeError, match="conflicting arguments: anomalies_only, include_normal"):
        trackTempoJitter(data, anomalies_only=True, include_normal=True)
    with pytest.raises(TypeError, match="conflicting arguments: anomalies_only, include_normal"):
        trackTempoJitter(data, anomalies_only=False, include_normal=False)
    # A keyword argument wins over the same option in the mapping, so the
    # mapping alone can never conflict with a keyword.
    assert trackTempoJitter(data, {"anomalies_only": True}, anomalies_only=False) == (
        trackTempoJitter(data)
    )


# --------------------------------------------------------------------------
# Options passing
# --------------------------------------------------------------------------


def test_options_mapping_and_keywords_are_equivalent():
    data = rows_from_intervals(1, [12.0] * 5 + [40.0])
    by_kwargs = trackTempoJitter(data, tempo=2, block_time_s=6.0, window=4, min_samples=2)
    by_mapping = trackTempoJitter(
        data,
        {"tempo": 2, "block_time_s": 6.0, "window": 4, "min_samples": 2},
    )
    assert by_mapping == by_kwargs
    assert by_mapping[-1].expected_interval_s == 12.0


def test_keyword_wins_over_the_options_mapping():
    data = rows_from_intervals(1, [12.0] * 5 + [40.0])
    records = trackTempoJitter(data, {"tempo": 100}, tempo=1)
    assert records[-1].expected_interval_s == 12.0
    assert records[-1].expected_tempo == 1


def test_options_mapping_may_be_read_only():
    data = rows_from_intervals(1, [12.0] * 5)
    options = MappingProxyType({"window": 4, "min_samples": 2, "expected_interval_s": 12.0})
    assert trackTempoJitter(data, options)[-1].window_size == 4


def test_options_none_is_the_default():
    data = rows_from_intervals(1, [12.0] * 5)
    assert trackTempoJitter(data, None) == trackTempoJitter(data)


def test_option_aliases():
    data = rows_from_intervals(1, [12.0] * 6 + [40.0])
    assert trackTempoJitter(data, epoch_tempo=1) == trackTempoJitter(data, tempo=1)
    assert trackTempoJitter(data, tempo=1, block_time=12) == trackTempoJitter(
        data, tempo=1, block_time_s=12
    )
    assert trackTempoJitter(data, expected_block_time_s=12) == trackTempoJitter(
        data, expected_interval_s=12
    )
    assert trackTempoJitter(data, threshold=1.5, **E) == trackTempoJitter(
        data, z_threshold=1.5, **E
    )
    assert trackTempoJitter(data, z_threshold=2.5, severe_z_threshold=2.5, **E) == (
        trackTempoJitter(data, z_threshold=2.5, severe_threshold=2.5, **E)
    )


def test_conflicting_aliases_are_rejected():
    data = rows_from_intervals(1, [12.0] * 5)
    cases = [
        ({"tempo": 1, "epoch_tempo": 1}, "conflicting arguments: tempo, epoch_tempo"),
        ({"block_time_s": 12, "block_time": 12, "tempo": 1}, "block_time_s, block_time"),
        (
            {"expected_interval_s": 12, "expected_block_time_s": 12},
            "expected_interval_s, expected_block_time_s",
        ),
        ({"window": 3, "lookback": 3}, "window, lookback"),
        ({"min_samples": 2, "min_periods": 2}, "min_samples, min_periods"),
        ({"z_threshold": 2.0, "threshold": 2.0}, "z_threshold, threshold"),
        ({"severe_threshold": 4.0, "severe_z_threshold": 4.0}, "severe_threshold, severe_z_threshold"),
        ({"epsilon": 1.0, "min_scale_s": 1.0}, "epsilon, min_scale_s"),
        ({"robust": True, "use_median": False}, "robust, use_median"),
    ]
    for kwargs, pattern in cases:
        with pytest.raises(TypeError, match=pattern):
            trackTempoJitter(data, **kwargs)


def test_tempo_and_expected_interval_conflict():
    data = rows_from_intervals(1, [12.0] * 5)
    with pytest.raises(TypeError, match="conflicting arguments: tempo, expected_interval_s"):
        trackTempoJitter(data, tempo=1, expected_interval_s=12)
    with pytest.raises(TypeError, match="conflicting arguments: tempo, expected_interval_s"):
        trackTempoJitter(data, {"tempo": 1, "expected_block_time_s": 12})


def test_unknown_option_is_rejected():
    data = rows_from_intervals(1, [12.0] * 5)
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\): silly"):
        trackTempoJitter(data, silly=1)
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\): a, z"):
        trackTempoJitter(data, {"z": 1, "a": 2})
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\): y"):
        trackTempoJitter(data, {"y": 1}, y=2)


def test_non_mapping_options_are_rejected():
    with pytest.raises(TypeError, match="options must be a mapping"):
        trackTempoJitter(rows_from_intervals(1, [12.0]), options=[("window", 3)])
    with pytest.raises(TypeError, match="option names must be strings"):
        trackTempoJitter(rows_from_intervals(1, [12.0]), options={3: 1})


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "3", None])
def test_invalid_tempo_is_rejected(value):
    data = rows_from_intervals(1, [12.0])
    with pytest.raises((TypeError, ValueError)):
        trackTempoJitter(data, tempo=value)


@pytest.mark.parametrize(
    "name,value",
    [
        ("block_time_s", 0),
        ("block_time_s", -5.0),
        ("block_time_s", float("nan")),
        ("block_time_s", float("inf")),
        ("block_time_s", True),
        ("block_time_s", "12"),
        ("expected_interval_s", 0),
        ("expected_interval_s", -1.0),
        ("expected_interval_s", float("nan")),
        ("expected_interval_s", float("inf")),
        ("expected_interval_s", True),
        ("expected_interval_s", "12"),
        ("window", -1),
        ("window", 1.5),
        ("window", True),
        ("window", 3.0),
        ("min_samples", 0),
        ("min_samples", -2),
        ("min_samples", True),
        ("min_samples", 2.0),
        ("z_threshold", 0),
        ("z_threshold", -1.0),
        ("z_threshold", float("nan")),
        ("z_threshold", float("inf")),
        ("z_threshold", True),
        ("severe_threshold", 0),
        ("severe_threshold", -1.0),
        ("severe_threshold", float("nan")),
        ("severe_threshold", True),
        ("epsilon", 0),
        ("epsilon", -1.0),
        ("epsilon", float("inf")),
        ("epsilon", float("nan")),
        ("epsilon", True),
        ("robust", 1),
        ("robust", "yes"),
        ("use_median", None),
        ("anomalies_only", 1),
        ("anomalies_only", None),
        ("include_normal", None),
        ("include_normal", 0),
    ],
)
def test_badly_typed_or_out_of_range_option_is_rejected(name, value):
    data = rows_from_intervals(1, [12.0])
    with pytest.raises((TypeError, ValueError)):
        trackTempoJitter(data, **{name: value})


def test_boolean_flags_must_be_real_bools():
    data = rows_from_intervals(1, [12.0])
    with pytest.raises(TypeError, match="robust must be a bool, got int"):
        trackTempoJitter(data, robust=1)
    with pytest.raises(TypeError, match="anomalies_only must be a bool, got int"):
        trackTempoJitter(data, anomalies_only=1)
    with pytest.raises(TypeError, match="include_normal must be a bool, got str"):
        trackTempoJitter(data, include_normal="no")


def test_numeric_option_errors_name_the_option():
    data = rows_from_intervals(1, [12.0])
    with pytest.raises(TypeError, match="z_threshold must be a number, got str"):
        trackTempoJitter(data, z_threshold="2")
    with pytest.raises(ValueError, match="z_threshold must be finite"):
        trackTempoJitter(data, z_threshold=float("nan"))
    with pytest.raises(TypeError, match="window must be an int, got float"):
        trackTempoJitter(data, window=3.0)
    with pytest.raises(ValueError, match="window must be >= 0"):
        trackTempoJitter(data, window=-1)
    with pytest.raises(ValueError, match="min_samples must be >= 1"):
        trackTempoJitter(data, min_samples=0)
    with pytest.raises(ValueError, match="epsilon must be > 0"):
        trackTempoJitter(data, epsilon=0.0)


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, 5, "rows", b"rows", {"netuid": 1}])
def test_non_iterable_block_times_rejected(value):
    with pytest.raises(TypeError, match="block_times must be an iterable"):
        trackTempoJitter(value)


@pytest.mark.parametrize("item", [None, 5, "row", 3.5, [1, 2, 3], (1, 2, 3)])
def test_malformed_observation_rejected(item):
    with pytest.raises(TypeError, match="observation 0"):
        trackTempoJitter([item])


def test_missing_required_fields():
    with pytest.raises(ValueError, match="observation 1: missing required field 'netuid'"):
        trackTempoJitter([{"netuid": 1, "timestamp": 0}, {"timestamp": 12}])
    with pytest.raises(ValueError, match="subnet 1: missing required field 'timestamp'"):
        trackTempoJitter([{"netuid": 1, "block": 0}, {"netuid": 1, "block": 1}])


@pytest.mark.parametrize(
    "raw,error,pattern",
    [
        (-1, ValueError, "netuid must be >= 0"),
        (True, TypeError, "netuid must be an int or digit string, got bool"),
        ("abc", ValueError, "is not a digit string"),
        ("", ValueError, "is not a digit string"),
        (-3.0, TypeError, "netuid must be an int or digit string"),
        (None, TypeError, "netuid must be an int or digit string"),
    ],
)
def test_invalid_netuid_rejected(raw, error, pattern):
    with pytest.raises(error, match=pattern):
        trackTempoJitter([{"netuid": raw, "block": 0, "timestamp": 0}])


@pytest.mark.parametrize(
    "raw,error,pattern",
    [
        (True, TypeError, "block must be an int, got bool"),
        (1.5, TypeError, "block must be an int, got float"),
        ("1", TypeError, "block must be an int, got str"),
        (-1, ValueError, "block must be >= 0"),
    ],
)
def test_invalid_block_rejected(raw, error, pattern):
    with pytest.raises(error, match=pattern):
        trackTempoJitter([{"netuid": 1, "block": raw, "timestamp": 0}])


@pytest.mark.parametrize(
    "raw,error,pattern",
    [
        (True, TypeError, "timestamp must be a number or ISO-8601 string, got bool"),
        (None, ValueError, "missing required field 'timestamp'"),
        ([], TypeError, "timestamp must be a number or ISO-8601 string, got list"),
        (float("nan"), ValueError, "timestamp must be finite"),
        (float("inf"), ValueError, "timestamp must be finite"),
        ("", ValueError, "timestamp must not be empty"),
        ("not-a-time", ValueError, "is not ISO-8601"),
        ("2026-13-40T00:00:00Z", ValueError, "is not ISO-8601"),
    ],
)
def test_invalid_timestamp_rejected(raw, error, pattern):
    with pytest.raises(error, match=pattern):
        trackTempoJitter([{"netuid": 1, "block": 0, "timestamp": raw}])


def test_zero_or_negative_interval_rejected():
    with pytest.raises(ValueError, match="must be > 0"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 0},
            ]
        )
    with pytest.raises(ValueError, match="block 1 is timestamped before block 0"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": -12},
            ]
        )
    with pytest.raises(ValueError, match="must be > 0"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 0},
            ]
        )


def test_explicit_interval_validation():
    with pytest.raises(ValueError, match="interval must be > 0"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 12, "interval": 0},
            ]
        )
    with pytest.raises(ValueError, match="interval must be > 0"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 12, "interval": -12},
            ]
        )
    with pytest.raises(TypeError, match="interval must be a number, got bool"):
        trackTempoJitter(
            [
                {"netuid": 1, "block": 0, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 12, "interval": True},
            ]
        )
    with pytest.raises(ValueError, match="requires a 'block' number"):
        trackTempoJitter(
            [
                {"netuid": 1, "timestamp": 0},
                {"netuid": 1, "timestamp": 12, "interval": 12},
            ]
        )


def test_duplicate_block_numbers_rejected():
    data = [
        {"netuid": 1, "block": 0, "timestamp": 0},
        {"netuid": 1, "block": 1, "timestamp": 12},
        {"netuid": 1, "block": 1, "timestamp": 24},
    ]
    with pytest.raises(ValueError, match="subnet 1: duplicate block numbers"):
        trackTempoJitter(data)


def test_blocks_going_backwards_in_time_rejected():
    data = [
        {"netuid": 1, "block": 0, "timestamp": 100},
        {"netuid": 1, "block": 1, "timestamp": 50},
    ]
    with pytest.raises(ValueError, match="block 1 is timestamped before block 0"):
        trackTempoJitter(data)


def test_partially_missing_blocks_rejected():
    data = [
        {"netuid": 1, "block": 0, "timestamp": 0},
        {"netuid": 1, "timestamp": 12},
    ]
    with pytest.raises(ValueError, match="block must be given for every observation or for none"):
        trackTempoJitter(data)
    with pytest.raises(ValueError, match="block must be given for every observation or for none"):
        trackTempoJitter(
            [
                {"netuid": 1, "timestamp": 0},
                {"netuid": 1, "block": 1, "timestamp": 12},
            ]
        )


def test_duplicate_timestamps_without_blocks_rejected():
    data = [{"netuid": 1, "timestamp": 0}, {"netuid": 1, "timestamp": 0}]
    with pytest.raises(ValueError, match="must be > 0"):
        trackTempoJitter(data)


def test_duplicate_blocks_only_checked_within_one_subnet():
    data = [
        {"netuid": 1, "block": 0, "timestamp": 0},
        {"netuid": 2, "block": 0, "timestamp": 0},
        {"netuid": 1, "block": 1, "timestamp": 12},
        {"netuid": 2, "block": 1, "timestamp": 12},
    ]
    records = trackTempoJitter(data)
    assert [(r.netuid, r.sequence, r.block) for r in records] == [(1, 0, 1), (2, 0, 1)]


# --------------------------------------------------------------------------
# Determinism and purity
# --------------------------------------------------------------------------


def test_repeated_calls_are_deterministic():
    data = constant_then_outlier() + rows_from_intervals(2, [12.0, 12.0, 12.0, 12.0, 50.0])
    first = trackTempoJitter(data, window=4, severe_threshold=10, **E)
    for _ in range(3):
        assert trackTempoJitter(data, window=4, severe_threshold=10, **E) == first


def test_inputs_are_not_mutated():
    data = constant_then_outlier()
    snapshot = [dict(row) for row in data]
    trackTempoJitter(data, window=3, **E)
    assert data == snapshot
    options = {"window": 3}
    trackTempoJitter(data, options)
    assert options == {"window": 3}


def test_records_compare_equal_across_equivalent_input_spellings():
    as_ints = rows_from_intervals(1, [12, 12, 12, 12, 12])
    as_floats = rows_from_intervals(1, [12.0] * 5)
    assert trackTempoJitter(as_ints, E) == trackTempoJitter(as_floats, E)
    int_expected = trackTempoJitter(as_floats, expected_interval_s=12)
    float_expected = trackTempoJitter(as_floats, expected_interval_s=12.0)
    assert int_expected == float_expected


def test_zero_interval_or_zero_jitter_is_never_negative_zero():
    records = trackTempoJitter(rows_from_intervals(1, [12.0] * 5), E)
    for record in records:
        for value in (
            record.jitter_s,
            record.jitter_pct,
            record.absolute_deviation_s,
            record.interval_s,
            record.expected_interval_s,
        ):
            assert value == 0.0 or math.copysign(1.0, value) == 1.0
        assert math.copysign(1.0, record.jitter_s) == 1.0
        assert math.copysign(1.0, record.jitter_pct) == 1.0
        assert math.copysign(1.0, record.absolute_deviation_s) == 1.0
        assert math.copysign(1.0, record.interval_s) == 1.0


def test_very_small_and_large_intervals_are_handled():
    records = trackTempoJitter(
        rows_from_intervals(1, [1e-6, 1e-6, 1e-6, 1e-6]),
        expected_interval_s=1e-6,
        epsilon=1e-12,
    )
    assert records[-1].outcome == OUTCOME_NORMAL
    large = trackTempoJitter(
        rows_from_intervals(1, [1e9, 1e9, 1e9, 3e9]),
        expected_interval_s=1e9,
    )
    assert large[-1].outcome == OUTCOME_ANOMALY
    assert large[-1].jitter_s == 2e9
    assert large[-1].jitter_pct == 200.0
