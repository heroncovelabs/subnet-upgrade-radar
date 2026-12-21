"""Tests for the epoch tempo and block-cadence drift checker."""

import pytest

from subnet_upgrade_radar import epoch_tempo_drift_checker as m


def test_is_boundary_rule():
    # netuid 1, tempo 360: boundary when (b + 2) % 361 == 0
    assert m.is_boundary(359, 1, 360)
    assert not m.is_boundary(360, 1, 360)


def test_next_boundary_strictly_after():
    assert m.next_boundary_block(359, 1, 360) == 720
    assert m.next_boundary_block(0, 1, 360) == 359
    assert m.next_boundary_block(358, 1, 360) == 359


def test_boundaries_between():
    assert m.boundaries_between(0, 1100, 1, 360) == [359, 720, 1081]
    assert m.boundaries_between(359, 359, 1, 360) == []
    with pytest.raises(ValueError):
        m.boundaries_between(5, 1, 1, 360)


def test_type_validation():
    with pytest.raises(TypeError):
        m.is_boundary(True, 1, 10)
    with pytest.raises(ValueError):
        m.is_boundary(1, 1, 0)
    with pytest.raises(ValueError):
        m.is_boundary(-1, 1, 10)


def test_estimate_block_time():
    s = [(100, 1000.0), (110, 1120.0), (120, 1240.0)]
    assert m.estimate_block_time(s) == 12.0
    assert m.estimate_block_time(s, robust=False) == 12.0
    assert m.estimate_block_time([(1, 0.0)]) is None
    assert m.estimate_block_time([]) is None


def test_estimate_robust_ignores_outlier():
    s = [(0, 0.0), (10, 120.0), (20, 240.0), (30, 600.0), (40, 720.0)]
    assert m.estimate_block_time(s) == 12.0
    assert m.estimate_block_time(s, robust=False) == 18.0


def test_samples_unsorted_and_duplicates():
    s = [(10, 120.0), (0, 0.0), (10, 120.0)]
    assert m.estimate_block_time(s) == 12.0
    with pytest.raises(ValueError):
        m.estimate_block_time([(1, 1.0), (1, 2.0)])
    with pytest.raises(ValueError):
        m.estimate_block_time([(1, 5.0), (2, 4.0)])
    with pytest.raises(TypeError):
        m.estimate_block_time([5])
    with pytest.raises(ValueError):
        m.estimate_block_time([(1, float("nan"))])


def test_next_boundaries_estimate():
    s = [(300, 3600.0), (350, 4200.0)]
    out = m.estimate_next_boundaries(s, 1, 360, count=2)
    assert out[0] == {"block": 359, "blocks_until": 9, "eta_timestamp": 4308.0}
    assert out[1]["block"] == 720
    assert out[1]["eta_timestamp"] == 4200.0 + 370 * 12.0


def test_next_boundaries_explicit_block_time_and_errors():
    out = m.estimate_next_boundaries([(350, 100.0)], 1, 360, count=1, block_time_s=10)
    assert out[0]["eta_timestamp"] == 190.0
    with pytest.raises(ValueError):
        m.estimate_next_boundaries([(350, 100.0)], 1, 360)
    with pytest.raises(ValueError):
        m.estimate_next_boundaries([], 1, 360, block_time_s=12)
    with pytest.raises(ValueError):
        m.estimate_next_boundaries([(1, 1.0)], 1, 360, block_time_s=0)
    assert m.estimate_next_boundaries([(1, 1.0)], 1, 360, count=0, block_time_s=12) == []


def test_missed_windows():
    # netuid 0, tempo 99 -> boundaries at 99, 199, 299, 399
    assert m.detect_missed_windows([50, 250], 0, 99, start_block=0, end_block=399) == [
        {"boundary": 199, "window_start": 99, "window_end": 199},
        {"boundary": 399, "window_start": 299, "window_end": 399},
    ]


def test_missed_windows_edges():
    # weight-set exactly at boundary counts; at the previous boundary it belongs to the earlier epoch
    assert m.detect_missed_windows([99, 199], 0, 99, start_block=0, end_block=199) == []
    got = m.detect_missed_windows([99], 0, 99, start_block=0, end_block=199)
    assert [x["boundary"] for x in got] == [199]
    # trailing incomplete epoch not reported
    assert m.detect_missed_windows([], 0, 99, start_block=0, end_block=150) == [
        {"boundary": 99, "window_start": -1, "window_end": 99}]
    with pytest.raises(ValueError):
        m.detect_missed_windows([-1], 0, 99, start_block=0, end_block=10)


def test_check_ok():
    s = [(0, 0.0), (50, 600.0), (99, 1188.0)]
    r = m.check_epoch_drift(s, 0, 99, weight_set_blocks=[90])
    assert r.status == m.STATUS_OK
    assert r.drift_ratio == 0.0
    assert r.expected_epoch_seconds == 1200.0
    assert r.observed_epoch_seconds == 1200.0
    assert r.missed_windows == ()
    assert r.next_boundaries[0]["block"] == 199
    assert r.next_boundaries[0]["eta_timestamp"] == 1188.0 + 100 * 12.0


def test_check_drifting_and_missed():
    s = [(0, 0.0), (100, 1500.0), (200, 3000.0)]  # 15 s/block
    r = m.check_epoch_drift(s, 0, 99, weight_set_blocks=[10])
    assert r.status == m.STATUS_DRIFTING
    assert r.drift_ratio == pytest.approx(0.25)
    assert r.observed_epoch_seconds == 1500.0
    assert [w["boundary"] for w in r.missed_windows] == [199]
    d = r.as_dict()
    assert d["status"] == "drifting" and d["missed_windows"][0]["boundary"] == 199


def test_check_tolerance_boundary():
    s = [(0, 0.0), (100, 1260.0)]  # 12.6 s/block = +5%
    assert m.check_epoch_drift(s, 0, 99, tolerance=0.06).status == m.STATUS_OK
    assert m.check_epoch_drift(s, 0, 99, tolerance=0.04).status == m.STATUS_DRIFTING


def test_check_insufficient():
    r = m.check_epoch_drift([(5, 60.0)], 0, 99, weight_set_blocks=[])
    assert r.status == m.STATUS_INSUFFICIENT
    assert r.drift_ratio is None and r.missed_windows == ()
    assert r.next_boundaries[0]["eta_timestamp"] == 60.0 + 94 * 12.0
    r = m.check_epoch_drift([], 0, 99)
    assert r.next_boundaries == ()


def test_check_validation():
    with pytest.raises(ValueError):
        m.check_epoch_drift([], 0, 99, tolerance=-1)
    with pytest.raises(ValueError):
        m.check_epoch_drift([], 0, 99, nominal_block_time_s=0)
    with pytest.raises(TypeError):
        m.check_epoch_drift([], 0, "99")


def test_report_frozen():
    r = m.check_epoch_drift([], 0, 99)
    with pytest.raises(Exception):
        r.tempo = 5
