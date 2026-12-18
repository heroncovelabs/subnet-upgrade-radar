import pytest

from subnet_upgrade_radar.maintenance_lock import evaluate_upgrade_freeze, next_allowed_window

W1 = {"start": "2024-01-01T10:00:00Z", "end": "2024-01-01T12:00:00Z", "reason": "epoch boundary"}
W_NET7 = {"start": "2024-01-01T20:00:00Z", "end": "2024-01-01T21:00:00Z", "netuid": 7, "reason": "subnet 7 freeze"}


def test_inside_window_is_frozen():
    r = evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [W1])
    assert r["frozen"] is True
    assert r["upgrade_allowed"] is False
    assert r["frozen_until"] == "2024-01-01T12:00:00Z"
    assert r["active_windows"][0]["reason"] == "epoch boundary"


def test_outside_window_is_allowed():
    r = evaluate_upgrade_freeze("2024-01-01T13:00:00Z", [W1])
    assert r["frozen"] is False
    assert r["upgrade_allowed"] is True
    assert r["active_windows"] == []
    assert r["frozen_until"] is None


def test_start_inclusive_end_exclusive():
    assert evaluate_upgrade_freeze("2024-01-01T10:00:00Z", [W1])["frozen"] is True
    assert evaluate_upgrade_freeze("2024-01-01T12:00:00Z", [W1])["frozen"] is False


def test_no_windows_is_allowed():
    r = evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [])
    assert r["upgrade_allowed"] is True


def test_netuid_scoped_window():
    now = "2024-01-01T20:30:00Z"
    assert evaluate_upgrade_freeze(now, [W_NET7], netuid=7)["frozen"] is True
    assert evaluate_upgrade_freeze(now, [W_NET7], netuid=8)["frozen"] is False
    # No netuid given: every window applies.
    assert evaluate_upgrade_freeze(now, [W_NET7])["frozen"] is True


def test_global_window_applies_to_any_netuid():
    r = evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [W1], netuid=99)
    assert r["frozen"] is True
    assert r["netuid"] == 99


def test_datetime_objects_accepted_and_converted_to_utc():
    from datetime import datetime, timedelta, timezone
    tz = timezone(timedelta(hours=2))
    now = datetime(2024, 1, 1, 13, 0, tzinfo=tz)  # 11:00Z
    r = evaluate_upgrade_freeze(now, [W1])
    assert r["now_utc"] == "2024-01-01T11:00:00Z"
    assert r["frozen"] is True


def test_naive_datetime_rejected():
    from datetime import datetime
    with pytest.raises(ValueError):
        evaluate_upgrade_freeze(datetime(2024, 1, 1), [W1])


def test_invalid_timestamp_rejected():
    with pytest.raises(ValueError):
        evaluate_upgrade_freeze("not-a-time", [W1])


def test_end_before_start_rejected():
    bad = {"start": "2024-01-01T12:00:00Z", "end": "2024-01-01T10:00:00Z"}
    with pytest.raises(ValueError):
        evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [bad])


def test_missing_fields_rejected():
    with pytest.raises(ValueError):
        evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [{"start": "2024-01-01T10:00:00Z"}])


def test_bad_netuid_type_rejected():
    bad = dict(W1, netuid="7")
    with pytest.raises(TypeError):
        evaluate_upgrade_freeze("2024-01-01T11:00:00Z", [bad])


def test_overlapping_windows_report_latest_end():
    w2 = {"start": "2024-01-01T11:00:00Z", "end": "2024-01-01T15:00:00Z"}
    r = evaluate_upgrade_freeze("2024-01-01T11:30:00Z", [W1, w2])
    assert len(r["active_windows"]) == 2
    assert r["frozen_until"] == "2024-01-01T15:00:00Z"


def test_result_is_deterministic_regardless_of_window_order():
    w2 = {"start": "2024-01-01T11:00:00Z", "end": "2024-01-01T15:00:00Z"}
    a = evaluate_upgrade_freeze("2024-01-01T11:30:00Z", [W1, w2])
    b = evaluate_upgrade_freeze("2024-01-01T11:30:00Z", [w2, W1])
    assert a == b


def test_next_allowed_when_not_frozen_is_now():
    r = next_allowed_window("2024-01-01T13:00:00Z", [W1])
    assert r["frozen"] is False
    assert r["allowed_at"] == "2024-01-01T13:00:00Z"
    assert r["wait_seconds"] == 0
    assert r["blocking_windows"] == []


def test_next_allowed_inside_window_returns_end():
    r = next_allowed_window("2024-01-01T11:00:00Z", [W1])
    assert r["frozen"] is True
    assert r["allowed_at"] == "2024-01-01T12:00:00Z"
    assert r["wait_seconds"] == 3600


def test_next_allowed_chains_back_to_back_windows():
    w2 = {"start": "2024-01-01T12:00:00Z", "end": "2024-01-01T13:00:00Z", "reason": "blackout"}
    r = next_allowed_window("2024-01-01T10:30:00Z", [W1, w2])
    assert r["allowed_at"] == "2024-01-01T13:00:00Z"
    assert len(r["blocking_windows"]) == 2


def test_next_allowed_ignores_future_windows():
    future = {"start": "2024-01-02T00:00:00Z", "end": "2024-01-02T01:00:00Z"}
    r = next_allowed_window("2024-01-01T13:00:00Z", [future])
    assert r["allowed_at"] == "2024-01-01T13:00:00Z"


def test_next_allowed_empty_windows():
    r = next_allowed_window("2024-01-01T13:00:00Z", [])
    assert r["frozen"] is False
    assert r["wait_seconds"] == 0
