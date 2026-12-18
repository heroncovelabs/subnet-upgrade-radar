from datetime import datetime, timezone

import pytest

from subnet_upgrade_radar.epoch_schedule import (
    compute_upcoming_tempos,
    find_maintenance_window,
)


def test_upcoming_tempos_follow_boundary_rule():
    # tempo=10, netuid=0 -> boundaries where (b + 1) % 11 == 0 -> 10, 21, 32, ...
    out = compute_upcoming_tempos(0, 0, 10, count=3)
    assert [e["block"] for e in out] == [10, 21, 32]
    assert [e["blocks_until"] for e in out] == [10, 21, 32]


def test_eta_seconds_and_utc():
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)
    out = compute_upcoming_tempos(100, 0, 10, count=1, block_time_s=12.0, now_utc=now)
    entry = out[0]
    assert entry["block"] == 109  # (109 + 1) % 11 == 0
    assert entry["eta_seconds"] == entry["blocks_until"] * 12.0
    assert entry["eta_utc"] == datetime.fromtimestamp(
        now.timestamp() + entry["eta_seconds"], tz=timezone.utc
    ).isoformat()


def test_eta_utc_none_without_now():
    out = compute_upcoming_tempos(0, 1, 5, count=1)
    assert out[0]["eta_utc"] is None


def test_netuid_shifts_boundaries():
    # netuid=1, tempo=10 -> (b + 2) % 11 == 0 -> 9, 20
    out = compute_upcoming_tempos(0, 1, 10, count=2)
    assert [e["block"] for e in out] == [9, 20]


def test_boundary_strictly_after_current_block():
    # current block 10 is itself a boundary for netuid 0, tempo 10: excluded
    out = compute_upcoming_tempos(10, 0, 10, count=1)
    assert out[0]["block"] == 21


def test_count_zero_returns_empty():
    assert compute_upcoming_tempos(0, 0, 10, count=0) == []


def test_deterministic_repeat():
    a = compute_upcoming_tempos(500, 7, 360, count=4)
    b = compute_upcoming_tempos(500, 7, 360, count=4)
    assert a == b


@pytest.mark.parametrize(
    "args,kwargs,exc",
    [
        ((-1, 0, 10), {}, ValueError),
        ((0, -1, 10), {}, ValueError),
        ((0, 0, 0), {}, ValueError),
        ((0, 0, 10), {"count": -1}, ValueError),
        ((0, 0, 10), {"block_time_s": 0}, ValueError),
        ((0, 0, 10), {"block_time_s": "12"}, TypeError),
        ((1.5, 0, 10), {}, TypeError),
        ((True, 0, 10), {}, TypeError),
        ((0, 0, 10), {"now_utc": "2024-01-01"}, TypeError),
    ],
)
def test_upcoming_tempos_validation(args, kwargs, exc):
    with pytest.raises(exc):
        compute_upcoming_tempos(*args, **kwargs)


def test_window_found_between_distant_boundaries():
    schedules = [
        {"netuid": 1, "block": 10},
        {"netuid": 2, "block": 20},
        {"netuid": 3, "block": 200},
    ]
    w = find_maintenance_window(schedules, min_gap_blocks=60)
    assert w == {
        "found": True,
        "start_block": 20,
        "end_block": 200,
        "gap_blocks": 180,
        "netuids": [2, 3],
    }


def test_window_none_when_all_gaps_too_small():
    schedules = [{"netuid": 1, "block": 0}, {"netuid": 2, "block": 30}]
    w = find_maintenance_window(schedules, min_gap_blocks=60)
    assert w["found"] is False
    assert w["start_block"] is None and w["end_block"] is None
    assert w["netuids"] == []


def test_window_empty_schedules():
    assert find_maintenance_window([])["found"] is False


def test_window_accepts_nested_lists():
    a = compute_upcoming_tempos(0, 0, 10, count=2)
    b = compute_upcoming_tempos(0, 1, 10, count=2)
    w = find_maintenance_window([a, b], min_gap_blocks=5)
    # merged blocks: 9, 10, 20, 21 -> first gap >= 5 is 10 -> 20
    assert w["found"] is True
    assert (w["start_block"], w["end_block"]) == (10, 20)
    assert w["netuids"] == [0, 1]


def test_window_same_block_conflict_not_a_window():
    schedules = [{"netuid": 1, "block": 50}, {"netuid": 2, "block": 50}]
    assert find_maintenance_window(schedules, min_gap_blocks=1)["found"] is False


def test_window_invalid_entry_raises():
    with pytest.raises(ValueError):
        find_maintenance_window([{"netuid": 1}])


def test_window_invalid_min_gap_raises():
    with pytest.raises(ValueError):
        find_maintenance_window([], min_gap_blocks=0)
