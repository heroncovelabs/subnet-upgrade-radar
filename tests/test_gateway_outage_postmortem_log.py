import json
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.gateway_outage_postmortem_log import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    STATUS_NO_OUTAGE,
    STATUS_ONGOING,
    STATUS_RESOLVED,
    build_outage_timeline,
    render_postmortem_markdown,
)


def _utc(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 3, 4, hour, minute, second, tzinfo=timezone.utc)


def _events():
    return [
        {"timestamp": "2026-03-04T10:20:00Z", "kind": "recovered", "note": "store healthy"},
        {
            "timestamp": "2026-03-04T10:05:00Z",
            "kind": "job_impact",
            "scope": PRIVATE_REPO,
            "affected_jobs": 4,
            "graded_jobs": 2,
        },
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout", "affected_jobs": 3},
        {"timestamp": "2026-03-04T10:02:30Z", "kind": "validator_fallback"},
        {
            "timestamp": "2026-03-04T09:50:00Z",
            "kind": "job_impact",
            "affected_jobs": 9,
            "graded_jobs": 9,
            "note": "before outage",
        },
        {
            "timestamp": "2026-03-04T10:30:00Z",
            "kind": "job_impact",
            "affected_jobs": 7,
            "note": "after recovery",
        },
    ]


def test_correlates_onset_fallback_and_recovery():
    timeline = build_outage_timeline(_events())
    assert timeline.status == STATUS_RESOLVED
    assert timeline.timeout_onset == _utc(10, 0)
    assert timeline.fallback_at == _utc(10, 2, 30)
    assert timeline.recovered_at == _utc(10, 20)
    assert timeline.seconds_to_fallback == 150
    assert timeline.seconds_to_recover == 1200


def test_counts_only_jobs_inside_outage_window():
    timeline = build_outage_timeline(_events())
    assert timeline.public_repo_jobs == 3
    assert timeline.private_repo_jobs == 4
    assert timeline.total_affected_jobs == 7
    assert timeline.graded_jobs == 2
    assert [event.in_window for event in timeline.events] == [
        False, True, True, True, True, False,
    ]


def test_events_sorted_chronologically_with_stable_ties():
    events = [
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout", "note": "a"},
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "note": "b"},
        {"timestamp": "2026-03-04T09:00:00Z", "kind": "job_impact", "note": "c"},
    ]
    timeline = build_outage_timeline(events)
    assert [event.note for event in timeline.events] == ["c", "a", "b"]


def test_ongoing_outage_counts_everything_after_onset():
    events = [
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout", "affected_jobs": 1},
        {"timestamp": "2026-03-04T11:00:00Z", "kind": "job_impact", "affected_jobs": 5},
    ]
    timeline = build_outage_timeline(events)
    assert timeline.status == STATUS_ONGOING
    assert timeline.recovered_at is None
    assert timeline.seconds_to_recover is None
    assert timeline.fallback_at is None
    assert timeline.seconds_to_fallback is None
    assert timeline.public_repo_jobs == 6


def test_no_outage_when_no_store_timeout():
    events = [
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "validator_fallback"},
        {"timestamp": "2026-03-04T10:05:00Z", "kind": "recovered", "affected_jobs": 2},
    ]
    timeline = build_outage_timeline(events)
    assert timeline.status == STATUS_NO_OUTAGE
    assert timeline.timeout_onset is None
    assert timeline.fallback_at is None
    assert timeline.recovered_at is None
    assert timeline.total_affected_jobs == 0
    assert all(not event.in_window for event in timeline.events)


def test_empty_input_produces_empty_timeline():
    timeline = build_outage_timeline([])
    assert timeline.events == ()
    assert timeline.status == STATUS_NO_OUTAGE
    assert "_No events recorded._" in render_postmortem_markdown(timeline)


def test_fallback_and_recovery_before_onset_are_ignored():
    events = [
        {"timestamp": "2026-03-04T09:00:00Z", "kind": "validator_fallback"},
        {"timestamp": "2026-03-04T09:10:00Z", "kind": "recovered"},
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout"},
    ]
    timeline = build_outage_timeline(events)
    assert timeline.status == STATUS_ONGOING
    assert timeline.fallback_at is None
    assert timeline.recovered_at is None


def test_fallback_after_recovery_is_not_correlated():
    events = [
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout"},
        {"timestamp": "2026-03-04T10:10:00Z", "kind": "recovered"},
        {"timestamp": "2026-03-04T10:20:00Z", "kind": "validator_fallback"},
    ]
    timeline = build_outage_timeline(events)
    assert timeline.recovered_at == _utc(10, 10)
    assert timeline.fallback_at is None


def test_first_store_timeout_defines_onset():
    events = [
        {"timestamp": "2026-03-04T10:05:00Z", "kind": "store_timeout"},
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout"},
    ]
    assert build_outage_timeline(events).timeout_onset == _utc(10, 0)


def test_accepts_datetimes_offsets_and_naive_values_as_utc():
    plus_two = timezone(timedelta(hours=2))
    events = [
        {"timestamp": datetime(2026, 3, 4, 12, 0, tzinfo=plus_two), "kind": "store_timeout"},
        {"timestamp": datetime(2026, 3, 4, 10, 1), "kind": "validator_fallback"},
        {"timestamp": "2026-03-04T10:02:00", "kind": "recovered"},
    ]
    timeline = build_outage_timeline(events)
    assert timeline.timeout_onset == _utc(10, 0)
    assert timeline.seconds_to_fallback == 60
    assert timeline.seconds_to_recover == 120


def test_to_dict_is_json_serialisable_and_deterministic():
    first = build_outage_timeline(_events()).to_dict()
    second = build_outage_timeline(_events()).to_dict()
    assert json.dumps(first) == json.dumps(second)
    assert first["timeout_onset"] == "2026-03-04T10:00:00Z"
    assert first["recovered_at"] == "2026-03-04T10:20:00Z"
    assert first["affected_jobs"] == {
        PUBLIC_REPO: 3,
        PRIVATE_REPO: 4,
        "total": 7,
        "graded": 2,
    }
    assert first["events"][0]["kind"] == "job_impact"
    assert first["events"][0]["in_window"] is False


def test_render_markdown_contains_summary_table_and_signature():
    text = render_postmortem_markdown(build_outage_timeline(_events()))
    assert text.startswith("# Gateway Outage Postmortem\n")
    assert "- Status: resolved" in text
    assert "- Store timeout onset: 2026-03-04T10:00:00Z" in text
    assert "- Validator fallback: 2026-03-04T10:02:30Z" in text
    assert "- Seconds to recover: 1200" in text
    assert "- Affected public repo jobs: 3" in text
    assert "- Affected private repo jobs: 4" in text
    assert "- Affected Graded jobs: 2" in text
    assert "| 2026-03-04T10:05:00Z | job_impact | private repo | 4 | 2 | yes |  |" in text
    assert text.endswith("Signed: The Ormas team\n")


def test_render_markdown_escapes_pipes_and_newlines_in_notes():
    events = [{"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout", "note": "a|b\nc"}]
    text = render_postmortem_markdown(build_outage_timeline(events))
    assert "a\\|b c" in text


def test_render_markdown_uses_na_for_missing_values():
    events = [{"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout"}]
    text = render_postmortem_markdown(build_outage_timeline(events))
    assert "- Validator fallback: n/a" in text
    assert "- Recovered at: n/a" in text
    assert "- Seconds to recover: n/a" in text


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ("not-a-mapping", "must be a mapping"),
        ({"kind": "store_timeout"}, "missing 'timestamp'"),
        ({"timestamp": "2026-03-04T10:00:00Z"}, "missing 'kind'"),
        ({"timestamp": "yesterday", "kind": "store_timeout"}, "invalid timestamp"),
        ({"timestamp": 1700000000, "kind": "store_timeout"}, "invalid timestamp"),
        ({"timestamp": "2026-03-04T10:00:00Z", "kind": "meltdown"}, "unknown kind"),
        (
            {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "scope": "mirror"},
            "unknown scope",
        ),
        (
            {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "affected_jobs": -1},
            "non-negative",
        ),
        (
            {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "affected_jobs": "3"},
            "must be an int",
        ),
        (
            {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "affected_jobs": True},
            "must be an int",
        ),
        (
            {
                "timestamp": "2026-03-04T10:00:00Z",
                "kind": "job_impact",
                "affected_jobs": 1,
                "graded_jobs": 2,
            },
            "above affected_jobs",
        ),
        (
            {"timestamp": "2026-03-04T10:00:00Z", "kind": "job_impact", "note": 5},
            "must be a string",
        ),
    ],
)
def test_invalid_events_raise_value_error(event, message):
    with pytest.raises(ValueError, match=message):
        build_outage_timeline([event])


def test_error_reports_event_index():
    events = [
        {"timestamp": "2026-03-04T10:00:00Z", "kind": "store_timeout"},
        {"timestamp": "2026-03-04T10:01:00Z", "kind": "unknown"},
    ]
    with pytest.raises(ValueError, match="event 1"):
        build_outage_timeline(events)
