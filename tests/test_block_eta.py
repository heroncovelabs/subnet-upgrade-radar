from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.block_eta import estimate_block_eta

NOW = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_future_target_basic():
    r = estimate_block_eta(100, 200, now_utc=NOW)
    assert r["remaining_blocks"] == 100
    assert r["remaining_seconds"] == 1200.0
    assert r["past_target"] is False
    assert r["overdue_blocks"] == 0
    assert r["overdue_seconds"] == 0.0
    assert r["target_utc"] == "2025-01-01T12:20:00+00:00"


def test_jitter_bounds_symmetric():
    r = estimate_block_eta(0, 100, now_utc=NOW, block_time_s=10.0, jitter_pct=0.1)
    assert r["remaining_seconds"] == 1000.0
    assert r["low_utc"] == (NOW + timedelta(seconds=900)).isoformat()
    assert r["high_utc"] == (NOW + timedelta(seconds=1100)).isoformat()
    assert r["target_utc"] == (NOW + timedelta(seconds=1000)).isoformat()


def test_zero_jitter_collapses_bounds():
    r = estimate_block_eta(5, 15, now_utc=NOW, jitter_pct=0.0)
    assert r["low_utc"] == r["target_utc"] == r["high_utc"]


def test_default_block_time_is_12s():
    r = estimate_block_eta(0, 10, now_utc=NOW)
    assert r["remaining_seconds"] == 120.0


def test_exactly_at_target_is_past_with_zero_overdue():
    r = estimate_block_eta(50, 50, now_utc=NOW)
    assert r["past_target"] is True
    assert r["remaining_blocks"] == 0
    assert r["remaining_seconds"] == 0.0
    assert r["overdue_blocks"] == 0
    assert r["target_utc"] == NOW.isoformat()


def test_past_target_handling():
    r = estimate_block_eta(110, 100, now_utc=NOW, block_time_s=12.0, jitter_pct=0.05)
    assert r["past_target"] is True
    assert r["remaining_blocks"] == 0
    assert r["remaining_seconds"] == 0.0
    assert r["overdue_blocks"] == 10
    assert r["overdue_seconds"] == 120.0
    assert r["target_utc"] == (NOW - timedelta(seconds=120)).isoformat()
    assert r["low_utc"] == (NOW - timedelta(seconds=126)).isoformat()
    assert r["high_utc"] == (NOW - timedelta(seconds=114)).isoformat()


def test_non_utc_aware_time_is_normalised():
    tz = timezone(timedelta(hours=2))
    local = datetime(2025, 1, 1, 14, 0, 0, tzinfo=tz)  # == NOW
    assert estimate_block_eta(0, 10, now_utc=local) == estimate_block_eta(0, 10, now_utc=NOW)


def test_deterministic_repeat_calls():
    a = estimate_block_eta(1, 999, now_utc=NOW, block_time_s=6.0, jitter_pct=0.2)
    b = estimate_block_eta(1, 999, now_utc=NOW, block_time_s=6.0, jitter_pct=0.2)
    assert a == b


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        estimate_block_eta(0, 1, now_utc=datetime(2025, 1, 1))


def test_non_datetime_rejected():
    with pytest.raises(TypeError):
        estimate_block_eta(0, 1, now_utc="2025-01-01")


@pytest.mark.parametrize("cur,tgt", [(-1, 5), (5, -1)])
def test_negative_blocks_rejected(cur, tgt):
    with pytest.raises(ValueError):
        estimate_block_eta(cur, tgt, now_utc=NOW)


def test_bool_and_float_blocks_rejected():
    with pytest.raises(TypeError):
        estimate_block_eta(True, 5, now_utc=NOW)
    with pytest.raises(TypeError):
        estimate_block_eta(1.0, 5, now_utc=NOW)


@pytest.mark.parametrize("bt", [0, -1.0])
def test_nonpositive_block_time_rejected(bt):
    with pytest.raises(ValueError):
        estimate_block_eta(0, 1, now_utc=NOW, block_time_s=bt)


@pytest.mark.parametrize("j", [-0.1, 1.0, 2.0])
def test_jitter_out_of_range_rejected(j):
    with pytest.raises(ValueError):
        estimate_block_eta(0, 1, now_utc=NOW, jitter_pct=j)
