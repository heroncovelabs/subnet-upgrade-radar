from datetime import datetime, timezone

import pytest

from subnet_upgrade_radar.incident_timeline import (
    build_incident_timeline,
    render_incident_markdown,
)


def _events():
    return [
        {"timestamp": "2024-05-01T12:10:00Z", "type": "detected", "description": "alert fired"},
        {"timestamp": "2024-05-01T12:00:00Z", "type": "outage_start", "description": "RPC down"},
        {"timestamp": "2024-05-01T11:00:00Z", "type": "upgrade", "description": "runtime 505 -> 506"},
        {"timestamp": "2024-05-01T12:45:30Z", "type": "recovered", "description": "RPC back"},
    ]


def test_events_sorted_chronologically():
    tl = build_incident_timeline(_events())
    types = [e["type"] for e in tl["events"]]
    assert types == ["upgrade", "outage_start", "detected", "recovered"]
    assert tl["event_count"] == 4


def test_durations_computed():
    tl = build_incident_timeline(_events())
    assert tl["outage_start"] == "2024-05-01T12:00:00Z"
    assert tl["detected_at"] == "2024-05-01T12:10:00Z"
    assert tl["recovered_at"] == "2024-05-01T12:45:30Z"
    assert tl["time_to_detect_seconds"] == 600
    assert tl["time_to_recover_seconds"] == 2730


def test_offsets_relative_to_first_event():
    tl = build_incident_timeline(_events())
    assert [e["offset_seconds"] for e in tl["events"]] == [0, 3600, 4200, 6330]


def test_empty_events():
    tl = build_incident_timeline([])
    assert tl["events"] == []
    assert tl["event_count"] == 0
    assert tl["outage_start"] is None
    assert tl["time_to_detect_seconds"] is None
    assert tl["time_to_recover_seconds"] is None


def test_no_outage_means_no_durations():
    tl = build_incident_timeline([{"timestamp": "2024-01-01T00:00:00Z", "type": "upgrade"}])
    assert tl["time_to_detect_seconds"] is None
    assert tl["time_to_recover_seconds"] is None
    assert tl["events"][0]["description"] == ""


def test_detect_without_recovery():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "outage_start"},
        {"timestamp": "2024-01-01T00:02:00Z", "type": "detected"},
    ])
    assert tl["time_to_detect_seconds"] == 120
    assert tl["recovered_at"] is None
    assert tl["time_to_recover_seconds"] is None


def test_detected_before_outage_is_ignored():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "detected"},
        {"timestamp": "2024-01-01T00:05:00Z", "type": "outage_start"},
    ])
    assert tl["detected_at"] is None
    assert tl["time_to_detect_seconds"] is None


def test_first_detection_and_recovery_used():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "outage_start"},
        {"timestamp": "2024-01-01T00:01:00Z", "type": "detected"},
        {"timestamp": "2024-01-01T00:03:00Z", "type": "detected"},
        {"timestamp": "2024-01-01T00:04:00Z", "type": "recovered"},
        {"timestamp": "2024-01-01T00:09:00Z", "type": "recovered"},
    ])
    assert tl["time_to_detect_seconds"] == 60
    assert tl["time_to_recover_seconds"] == 240


def test_timezone_offsets_normalised_to_utc():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T02:00:00+02:00", "type": "outage_start"},
        {"timestamp": "2024-01-01T00:30:00Z", "type": "recovered"},
    ])
    assert tl["outage_start"] == "2024-01-01T00:00:00Z"
    assert tl["time_to_recover_seconds"] == 1800


def test_naive_and_datetime_inputs():
    tl = build_incident_timeline([
        {"timestamp": datetime(2024, 1, 1, tzinfo=timezone.utc), "type": "outage_start"},
        {"timestamp": "2024-01-01T00:00:45", "type": "detected"},
    ])
    assert tl["time_to_detect_seconds"] == 45


def test_stable_order_for_equal_timestamps():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "b"},
        {"timestamp": "2024-01-01T00:00:00Z", "type": "a"},
    ])
    assert [e["type"] for e in tl["events"]] == ["b", "a"]


def test_missing_fields_raise():
    with pytest.raises(ValueError):
        build_incident_timeline([{"type": "upgrade"}])
    with pytest.raises(ValueError):
        build_incident_timeline([{"timestamp": "2024-01-01T00:00:00Z"}])


def test_invalid_timestamp_raises():
    with pytest.raises(ValueError):
        build_incident_timeline([{"timestamp": "not-a-date", "type": "x"}])
    with pytest.raises(ValueError):
        build_incident_timeline([{"timestamp": 12345, "type": "x"}])


def test_render_is_deterministic():
    tl = build_incident_timeline(_events())
    assert render_incident_markdown(tl) == render_incident_markdown(tl)


def test_render_contains_summary_and_table():
    md = render_incident_markdown(build_incident_timeline(_events()))
    assert md.startswith("# Incident Timeline\n")
    assert "- Time to detect: 10m 0s\n" in md
    assert "- Time to recover: 45m 30s\n" in md
    assert "| 2024-05-01T11:00:00Z | +0s | upgrade | runtime 505 -> 506 |" in md
    assert md.endswith("\n")


def test_render_empty_timeline():
    md = render_incident_markdown(build_incident_timeline([]))
    assert "_No events recorded._" in md
    assert "- Time to detect: n/a" in md


def test_render_escapes_pipes_and_newlines():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "note", "description": "a|b\nc"},
    ])
    md = render_incident_markdown(tl)
    assert "a\\|b c" in md


def test_render_fractional_duration_shows_exact_seconds():
    tl = build_incident_timeline([
        {"timestamp": "2024-01-01T00:00:00Z", "type": "outage_start"},
        {"timestamp": "2024-01-01T00:00:01.500Z", "type": "detected"},
    ])
    md = render_incident_markdown(tl)
    assert "- Time to detect: 1s (1.5s)" in md
