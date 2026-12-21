from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.pool_checkout_leak_monitor import (
    CRITICAL,
    KIND_IDLE_IN_TRANSACTION,
    KIND_LONG_CHECKOUT,
    WARNING,
    LeakThresholds,
    SessionSnapshot,
    detect_pool_leaks,
    format_leak_report,
    parse_activity_csv,
    parse_activity_row,
)

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


def ago(seconds: float) -> str:
    return (NOW - timedelta(seconds=seconds)).isoformat()


def row(pid, state, *, xact=None, change=None, app="public-repo-api", **extra):
    base = {
        "pid": pid,
        "state": state,
        "datname": "radar",
        "application_name": app,
        "backend_type": "client backend",
        "xact_start": ago(xact) if xact is not None else None,
        "state_change": ago(change) if change is not None else None,
        "query": "SELECT 1",
    }
    base.update(extra)
    return base


def test_parses_postgres_text_timestamps_and_nulls():
    session = parse_activity_row(
        {
            "pid": "4242",
            "state": "idle in transaction",
            "datname": "radar",
            "application_name": "",
            "backend_type": "client backend",
            "backend_start": "2026-12-21 11:00:00.5+00",
            "xact_start": "2026-12-21 13:58:00+0200",
            "query_start": "2026-12-21T11:58:00Z",
            "state_change": "\\N",
        }
    )
    assert session.pid == 4242
    assert session.application_name is None
    assert session.state_change is None
    assert session.backend_start == datetime(2026, 12, 21, 11, 0, 0, 500000, tzinfo=timezone.utc)
    assert session.xact_start == datetime(2026, 12, 21, 11, 58, tzinfo=timezone.utc)
    assert session.query_start == datetime(2026, 12, 21, 11, 58, tzinfo=timezone.utc)


def test_flags_idle_in_transaction_and_long_checkout_sorted():
    rows = [
        row(10, "active", xact=5, change=5),
        row(11, "idle in transaction", xact=90, change=70),
        row(12, "idle in transaction (aborted)", xact=4000, change=3900),
        row(13, "active", xact=600, change=1),
        row(14, "idle", change=10000),
    ]
    report = detect_pool_leaks(rows, NOW)

    assert report.sessions_scanned == 5
    assert [(f.pid, f.kind, f.severity) for f in report.findings] == [
        (12, KIND_LONG_CHECKOUT, CRITICAL),
        (12, KIND_IDLE_IN_TRANSACTION, CRITICAL),
        (13, KIND_LONG_CHECKOUT, WARNING),
        (11, KIND_IDLE_IN_TRANSACTION, WARNING),
    ]
    assert report.findings[1].age_seconds == 3900.0
    assert report.critical_count == 2
    assert report.warning_count == 2
    assert report.leaking_pids == (11, 12, 13)


def test_thresholds_are_inclusive():
    thresholds = LeakThresholds(60, 120, 300, 600)
    report = detect_pool_leaks(
        [row(1, "idle in transaction", xact=59, change=59), row(2, "idle in transaction", change=60)],
        NOW,
        thresholds,
    )
    assert [(f.pid, f.severity) for f in report.findings] == [(2, WARNING)]

    report = detect_pool_leaks([row(3, "active", xact=600)], NOW, thresholds)
    assert [(f.kind, f.severity) for f in report.findings] == [(KIND_LONG_CHECKOUT, CRITICAL)]


def test_skips_background_workers_and_other_pools():
    rows = [
        row(1, None, xact=5000, backend_type="autovacuum worker"),
        row(2, "idle in transaction", change=500, app="private-repo-worker"),
        row(3, "idle in transaction", change=500),
    ]
    report = detect_pool_leaks(rows, NOW, application_name="public-repo-api")
    assert report.sessions_scanned == 1
    assert report.leaking_pids == (3,)


def test_missing_backend_type_counts_as_client():
    rows = [row(7, "idle in transaction", change=400, backend_type=None)]
    assert detect_pool_leaks(rows, NOW).leaking_pids == (7,)


def test_accepts_session_snapshot_objects():
    session = SessionSnapshot(pid=5, state="active", xact_start=NOW - timedelta(hours=1))
    report = detect_pool_leaks([session], NOW)
    assert [(f.kind, f.severity, f.age_seconds) for f in report.findings] == [
        (KIND_LONG_CHECKOUT, CRITICAL, 3600.0)
    ]


def test_parse_activity_csv_round_trip():
    text = (
        "pid,state,datname,application_name,backend_type,xact_start,state_change,query\n"
        f"21,idle in transaction,radar,private-repo-worker,client backend,{ago(700)},{ago(650)},COMMIT\n"
        "22,idle,radar,private-repo-worker,client backend,,2026-12-21 11:00:00+00,SELECT 1\n"
    )
    sessions = parse_activity_csv(text)
    assert [s.pid for s in sessions] == [21, 22]
    assert sessions[1].xact_start is None
    report = detect_pool_leaks(sessions, NOW)
    assert [(f.kind, f.severity) for f in report.findings] == [
        (KIND_IDLE_IN_TRANSACTION, CRITICAL),
        (KIND_LONG_CHECKOUT, WARNING),
    ]


def test_parse_activity_csv_empty_and_invalid():
    assert parse_activity_csv("") == []
    with pytest.raises(ValueError, match="pid"):
        parse_activity_csv("state\nidle\n")
    with pytest.raises(ValueError, match="line 2"):
        parse_activity_csv("pid,state\n1,sleeping\n")
    with pytest.raises(ValueError, match="more fields"):
        parse_activity_csv("pid,state\n1,idle,extra\n")
    with pytest.raises(TypeError):
        parse_activity_csv(b"pid\n1\n")


@pytest.mark.parametrize(
    "bad_row, error",
    [
        ({"state": "idle"}, ValueError),
        ({"pid": 0, "state": "idle"}, ValueError),
        ({"pid": "abc", "state": "idle"}, ValueError),
        ({"pid": True, "state": "idle"}, TypeError),
        ({"pid": 1, "state": "sleeping"}, ValueError),
        ({"pid": 1, "state": 3}, TypeError),
        ({"pid": 1, "state": "idle", "xact_start": "2026-12-21 11:00:00"}, ValueError),
        ({"pid": 1, "state": "idle", "xact_start": "yesterday"}, ValueError),
        ({"pid": 1, "state": "idle", "xact_start": 1700000000}, TypeError),
        ({"pid": 1, "state": "idle", "xact_start": datetime(2026, 12, 21)}, ValueError),
    ],
)
def test_parse_activity_row_rejects_invalid_input(bad_row, error):
    with pytest.raises(error):
        parse_activity_row(bad_row)


def test_parse_activity_row_rejects_non_mapping():
    with pytest.raises(TypeError):
        parse_activity_row([("pid", 1)])


def test_detect_rejects_invalid_snapshot():
    with pytest.raises(ValueError, match="duplicate pid 1"):
        detect_pool_leaks([row(1, "idle"), row(1, "active")], NOW)
    with pytest.raises(ValueError, match="later than observed_at"):
        detect_pool_leaks([row(1, "active", xact=-5)], NOW)
    with pytest.raises(ValueError, match="state_change"):
        detect_pool_leaks([row(1, "idle in transaction", xact=5)], NOW)
    with pytest.raises(ValueError, match="timezone-aware"):
        detect_pool_leaks([], datetime(2026, 12, 21))
    with pytest.raises(TypeError):
        detect_pool_leaks([], "2026-12-21T12:00:00Z")
    with pytest.raises(TypeError):
        detect_pool_leaks(row(1, "idle"), NOW)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"idle_in_transaction_warning_s": 0}, ValueError),
        ({"checkout_critical_s": -1}, ValueError),
        ({"checkout_warning_s": float("nan")}, ValueError),
        ({"checkout_critical_s": float("inf")}, ValueError),
        ({"idle_in_transaction_warning_s": "60"}, TypeError),
        ({"checkout_warning_s": True}, TypeError),
        ({"idle_in_transaction_warning_s": 500, "idle_in_transaction_critical_s": 100}, ValueError),
        ({"checkout_warning_s": 900, "checkout_critical_s": 600}, ValueError),
    ],
)
def test_thresholds_validation(kwargs, error):
    with pytest.raises(error):
        LeakThresholds(**kwargs)


def test_format_leak_report_is_deterministic_and_signed():
    rows = [row(31, "idle in transaction", change=400, app="public-repo-api")]
    report = detect_pool_leaks(rows, NOW)
    text = format_leak_report(report)
    assert text == format_leak_report(detect_pool_leaks(rows, NOW))
    assert text.splitlines() == [
        "Pool checkout leak scan at 2026-12-21T12:00:00+00:00",
        "Sessions scanned: 1; critical: 1; warning: 0",
        "[CRITICAL] idle_in_transaction app=public-repo-api pid 31 has been 'idle in transaction' for 400s.",
        "-- The Ormas team",
    ]


def test_format_leak_report_clean_snapshot():
    text = format_leak_report(detect_pool_leaks([row(1, "idle", change=50)], NOW))
    assert "No stale sessions detected." in text
    assert text.endswith("-- The Ormas team")
