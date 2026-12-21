import math
import sqlite3

import pytest

from subnet_upgrade_radar.turso_write_lock_latency_tracker import (
    DEFAULT_THRESHOLD_MS,
    WriteLockLatencySnapshot,
    WriteLockLatencyTracker,
    WriteProbe,
    nearest_rank_percentile,
    time_write_probe,
)


def _fake_clock(*readings):
    values = iter(readings)
    return lambda: next(values)


# --- nearest_rank_percentile ------------------------------------------------


def test_percentile_nearest_rank_returns_observed_values():
    values = [float(v) for v in range(1, 21)]
    assert nearest_rank_percentile(values, 50) == 10.0
    assert nearest_rank_percentile(values, 95) == 19.0
    assert nearest_rank_percentile(values, 100) == 20.0


def test_percentile_single_value_and_unsorted_input_not_mutated():
    values = [30.0, 10.0, 20.0]
    assert nearest_rank_percentile(values, 50) == 20.0
    assert values == [30.0, 10.0, 20.0]
    assert nearest_rank_percentile([7.0], 95) == 7.0


@pytest.mark.parametrize("percentile", [0, -1, 100.5, math.nan])
def test_percentile_rejects_out_of_range(percentile):
    with pytest.raises(ValueError):
        nearest_rank_percentile([1.0], percentile)


def test_percentile_rejects_empty_and_bad_types():
    with pytest.raises(ValueError):
        nearest_rank_percentile([], 50)
    with pytest.raises(TypeError):
        nearest_rank_percentile([1.0], True)
    with pytest.raises(TypeError):
        nearest_rank_percentile([1.0], "50")


# --- WriteProbe ---------------------------------------------------------------


def test_write_probe_coerces_to_float():
    probe = WriteProbe(at_s=3, latency_ms=12)
    assert probe == WriteProbe(at_s=3.0, latency_ms=12.0)
    assert isinstance(probe.latency_ms, float)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"at_s": -1, "latency_ms": 1}, ValueError),
        ({"at_s": 0, "latency_ms": -0.5}, ValueError),
        ({"at_s": 0, "latency_ms": math.inf}, ValueError),
        ({"at_s": math.nan, "latency_ms": 1}, ValueError),
        ({"at_s": True, "latency_ms": 1}, TypeError),
        ({"at_s": 0, "latency_ms": "10"}, TypeError),
        ({"at_s": 0, "latency_ms": None}, TypeError),
    ],
)
def test_write_probe_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        WriteProbe(**kwargs)


# --- WriteLockLatencyTracker ------------------------------------------------


def test_empty_tracker_snapshot():
    snapshot = WriteLockLatencyTracker().snapshot()
    assert snapshot == WriteLockLatencySnapshot(
        sample_count=0,
        p50_ms=None,
        p95_ms=None,
        max_ms=None,
        contention_streak=0,
        contention_since_s=None,
        contention_duration_s=0.0,
        escalate=False,
        reason="no write probes recorded",
    )


def test_default_threshold_is_500_ms():
    assert DEFAULT_THRESHOLD_MS == 500.0
    assert WriteLockLatencyTracker().threshold_ms == 500.0


def test_percentiles_and_max_over_window():
    tracker = WriteLockLatencyTracker()
    for index, latency in enumerate(range(1, 21)):
        snapshot = tracker.record(float(index), float(latency))
    assert snapshot.sample_count == 20
    assert snapshot.p50_ms == 10.0
    assert snapshot.p95_ms == 19.0
    assert snapshot.max_ms == 20.0
    assert snapshot.escalate is False
    assert snapshot.reason == "no write-lock contention above 500 ms"


def test_window_evicts_oldest_probes():
    tracker = WriteLockLatencyTracker(window_size=3)
    tracker.record(0, 400)
    tracker.record(1, 10)
    tracker.record(2, 20)
    snapshot = tracker.record(3, 30)
    assert snapshot.sample_count == 3
    assert snapshot.max_ms == 30.0
    assert snapshot.p50_ms == 20.0


def test_exactly_threshold_is_not_contention():
    tracker = WriteLockLatencyTracker(sustained_probes=1, sustained_s=0)
    snapshot = tracker.record(0, 500)
    assert snapshot.contention_streak == 0
    assert snapshot.escalate is False
    snapshot = tracker.record(1, 500.001)
    assert snapshot.contention_streak == 1
    assert snapshot.escalate is True


def test_sustained_contention_escalates_after_count_and_duration():
    tracker = WriteLockLatencyTracker(sustained_probes=3, sustained_s=30)
    assert tracker.record(0, 100).escalate is False
    first = tracker.record(10, 600)
    assert (first.contention_streak, first.contention_since_s) == (1, 10.0)
    assert tracker.record(20, 700).escalate is False
    # Three probes, but only 20 s of contention so far.
    third = tracker.record(30, 800)
    assert third.contention_streak == 3
    assert third.contention_duration_s == 20.0
    assert third.escalate is False
    assert third.reason == (
        "transient write-lock contention: 3 probe(s) above 500 ms over 20 s"
    )
    fourth = tracker.record(40, 900)
    assert fourth.escalate is True
    assert fourth.contention_duration_s == 30.0
    assert fourth.reason == (
        "sustained write-lock contention: 4 probe(s) above 500 ms over 30 s"
    )


def test_long_duration_without_enough_probes_does_not_escalate():
    tracker = WriteLockLatencyTracker(sustained_probes=3, sustained_s=30)
    tracker.record(0, 900)
    snapshot = tracker.record(120, 900)
    assert snapshot.contention_duration_s == 120.0
    assert snapshot.escalate is False


def test_fast_probe_resets_streak_and_clears_escalation():
    tracker = WriteLockLatencyTracker(sustained_probes=2, sustained_s=5)
    tracker.record(0, 600)
    assert tracker.record(10, 600).escalate is True
    snapshot = tracker.record(20, 50)
    assert snapshot.contention_streak == 0
    assert snapshot.contention_since_s is None
    assert snapshot.contention_duration_s == 0.0
    assert snapshot.escalate is False
    restarted = tracker.record(30, 600)
    assert (restarted.contention_streak, restarted.contention_since_s) == (1, 30.0)


def test_streak_survives_window_smaller_than_streak():
    tracker = WriteLockLatencyTracker(window_size=1, sustained_probes=3, sustained_s=0)
    for at_s in range(3):
        snapshot = tracker.record(at_s, 750)
    assert snapshot.sample_count == 1
    assert snapshot.contention_streak == 3
    assert snapshot.escalate is True


def test_custom_threshold_in_reason():
    tracker = WriteLockLatencyTracker(threshold_ms=250.5, sustained_probes=1, sustained_s=0)
    snapshot = tracker.record(0, 251)
    assert snapshot.reason == (
        "sustained write-lock contention: 1 probe(s) above 250.5 ms over 0 s"
    )


def test_equal_timestamps_allowed_decreasing_rejected():
    tracker = WriteLockLatencyTracker()
    tracker.record(5, 10)
    tracker.record(5, 20)
    with pytest.raises(ValueError, match="must not decrease"):
        tracker.record(4.9, 30)
    # The rejected probe is not recorded.
    assert tracker.snapshot().sample_count == 2


def test_invalid_probe_leaves_state_unchanged():
    tracker = WriteLockLatencyTracker()
    tracker.record(0, 600)
    with pytest.raises(TypeError):
        tracker.record(1, "slow")
    with pytest.raises(ValueError):
        tracker.record(1, -1)
    snapshot = tracker.snapshot()
    assert snapshot.sample_count == 1
    assert snapshot.contention_streak == 1


def test_results_are_deterministic_across_runs():
    probes = [(i, (i * 137) % 900) for i in range(50)]

    def run():
        tracker = WriteLockLatencyTracker(window_size=20)
        return [tracker.record(at_s, latency) for at_s, latency in probes]

    assert run() == run()


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"window_size": 0}, ValueError),
        ({"window_size": 2.5}, TypeError),
        ({"window_size": True}, TypeError),
        ({"threshold_ms": -1}, ValueError),
        ({"threshold_ms": math.inf}, ValueError),
        ({"threshold_ms": "500"}, TypeError),
        ({"sustained_probes": 0}, ValueError),
        ({"sustained_probes": None}, TypeError),
        ({"sustained_s": -0.1}, ValueError),
        ({"sustained_s": math.nan}, ValueError),
    ],
)
def test_tracker_rejects_invalid_configuration(kwargs, error):
    with pytest.raises(error):
        WriteLockLatencyTracker(**kwargs)


# --- time_write_probe ---------------------------------------------------------


def test_time_write_probe_measures_lock_acquisition_with_fake_clock():
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        latency = time_write_probe(connection, clock=_fake_clock(10.0, 10.75))
        assert latency == 750.0
        assert connection.in_transaction is False
    finally:
        connection.close()


def test_time_write_probe_issues_begin_immediate_then_rollback():
    class RecordingConnection:
        def __init__(self):
            self.statements = []

        def execute(self, statement):
            self.statements.append(statement)

    connection = RecordingConnection()
    assert time_write_probe(connection, clock=_fake_clock(1.0, 1.0)) == 0.0
    assert connection.statements == ["BEGIN IMMEDIATE", "ROLLBACK"]


def test_time_write_probe_propagates_lock_error_when_locked(tmp_path):
    path = tmp_path / "radar.db"
    holder = sqlite3.connect(path, isolation_level=None)
    prober = sqlite3.connect(path, isolation_level=None, timeout=0)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            time_write_probe(prober, clock=_fake_clock(0.0, 0.0))
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        prober.close()


def test_time_write_probe_rejects_backwards_clock():
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        with pytest.raises(ValueError):
            time_write_probe(connection, clock=_fake_clock(5.0, 4.0))
        assert connection.in_transaction is False
    finally:
        connection.close()


def test_time_write_probe_feeds_tracker():
    connection = sqlite3.connect(":memory:", isolation_level=None)
    tracker = WriteLockLatencyTracker(sustained_probes=2, sustained_s=0)
    try:
        for at_s in range(2):
            latency = time_write_probe(connection, clock=_fake_clock(0.0, 0.6))
            snapshot = tracker.record(at_s, latency)
    finally:
        connection.close()
    assert snapshot.p95_ms == pytest.approx(600.0)
    assert snapshot.escalate is True
