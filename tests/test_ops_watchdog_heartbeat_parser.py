from datetime import datetime, timedelta, timezone

from subnet_upgrade_radar.ops_watchdog_heartbeat_parser import (
    analyze_heartbeats,
    parse_line,
    parse_timestamp,
    silent_gaps,
)

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)


def line(minutes, extra="heartbeat ok"):
    return (T0 + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ") + " " + extra


def test_parse_timestamp_variants():
    assert parse_timestamp("2026-01-01T00:00:00Z") == T0
    assert parse_timestamp("2026-01-01T01:00:00+01:00") == T0
    assert parse_timestamp("2026-01-01T00:00:00") == T0


def test_parse_line_rejects_non_heartbeat():
    assert parse_line("garbage") is None
    assert parse_line("2026-01-01T00:00:00Z other event") is None
    assert parse_line("") is None
    assert parse_line("2026-01-01T00:00:00Z Heartbeat ok", 3).line_no == 3


def test_clean_cadence():
    r = analyze_heartbeats([line(m) for m in (0, 5, 10, 15)])
    assert r.cadence_ok and not r.gaps and len(r.heartbeats) == 4


def test_small_jitter_tolerated():
    r = analyze_heartbeats([line(0), "2026-01-01T00:05:20Z heartbeat"])
    assert r.cadence_ok


def test_late_gap():
    r = analyze_heartbeats([line(0), line(5), line(12)])
    assert not r.cadence_ok
    assert [g.severity for g in r.gaps] == ["late"]
    assert r.gaps[0].missed_sweeps == 0


def test_silent_gap():
    r = analyze_heartbeats([line(0), line(5), line(40)])
    g = r.gaps[0]
    assert g.severity == "silent" and g.missed_sweeps == 6
    assert silent_gaps(r) == [g]


def test_trailing_silence_with_now():
    lines = [line(0), line(5)]
    assert analyze_heartbeats(lines, now=T0 + timedelta(minutes=9)).cadence_ok
    r = analyze_heartbeats(lines, now=T0 + timedelta(minutes=30))
    assert r.trailing_silence is not None and not r.cadence_ok
    assert len(silent_gaps(r)) == 1


def test_malformed_duplicates_and_order():
    r = analyze_heartbeats([line(0), "junk", line(0), line(10), line(5)])
    assert r.malformed_lines == (2,)
    assert r.duplicates == 1
    assert r.out_of_order == (5,)
    assert not r.cadence_ok


def test_empty_input_not_ok():
    r = analyze_heartbeats([])
    assert not r.cadence_ok and r.heartbeats == ()
