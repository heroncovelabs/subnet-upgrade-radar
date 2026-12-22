import math

import pytest

from subnet_upgrade_radar.stale_grading_slot_detector import (
    ACTIVE,
    GRADED,
    RETRYABLE_ERROR,
    STALE,
    TERMINAL_ERROR,
    GradingJob,
    SlaConfig,
    StaleSlotReport,
    classify_job,
    detect_stale_slots,
    render_summary,
)

NOW = 1_700_000_000


def _job(**overrides):
    record = {"job_id": "job-1", "state": "running", "state_entered_at": NOW - 60}
    record.update(overrides)
    return GradingJob.from_mapping(record)


def test_running_job_within_window_is_active():
    result = classify_job(_job(), NOW)
    assert result.classification == ACTIVE
    assert result.age_s == 60.0
    assert result.overdue_s == 0.0


def test_job_exactly_at_window_boundary_is_active():
    result = classify_job(_job(state_entered_at=NOW - 3600), NOW)
    assert result.classification == ACTIVE


def test_running_job_past_window_is_stale():
    result = classify_job(_job(state_entered_at=NOW - 3700), NOW)
    assert result.classification == STALE
    assert result.overdue_s == 100.0
    assert result.reason == "running exceeded SLA window by 100s"


def test_recent_heartbeat_keeps_overdue_job_active():
    job = _job(state_entered_at=NOW - 5000, last_heartbeat_at=NOW - 300)
    result = classify_job(job, NOW)
    assert result.classification == ACTIVE
    assert result.overdue_s == 1400.0


def test_old_heartbeat_does_not_save_overdue_job():
    job = _job(state_entered_at=NOW - 5000, last_heartbeat_at=NOW - 301)
    assert classify_job(job, NOW).classification == STALE


def test_per_state_windows_are_applied():
    config = SlaConfig(state_windows_s={"queued": 10, "running": 20, "grading": 30})
    assert classify_job(_job(state="queued", state_entered_at=NOW - 15), NOW, config).classification == STALE
    assert classify_job(_job(state="grading", state_entered_at=NOW - 15), NOW, config).classification == ACTIVE


def test_graded_job_is_graded_regardless_of_age():
    result = classify_job(_job(state="graded", state_entered_at=0), NOW)
    assert result.classification == GRADED


@pytest.mark.parametrize("code", ["platform_timeout", "worker_lost", "rate_limited", " sandbox_unavailable "])
def test_retryable_platform_errors(code):
    result = classify_job(_job(state="failed", error_code=code), NOW)
    assert result.classification == RETRYABLE_ERROR
    assert result.reason.startswith("retryable platform error:")


@pytest.mark.parametrize("code", ["tests_failed", None, ""])
def test_non_retryable_errors(code):
    result = classify_job(_job(state="failed", error_code=code), NOW)
    assert result.classification == TERMINAL_ERROR


def test_terminal_error_without_code_is_unspecified():
    assert classify_job(_job(state="failed"), NOW).reason == "non-retryable error: unspecified"


def test_detect_sorts_stale_first_by_overdue_then_id():
    jobs = [
        {"job_id": "a", "state": "graded", "state_entered_at": NOW - 10},
        {"job_id": "b", "state": "running", "state_entered_at": NOW - 4000},
        {"job_id": "c", "state": "running", "state_entered_at": NOW - 9000, "repo": "private"},
        {"job_id": "d", "state": "failed", "state_entered_at": NOW - 10, "error_code": "worker_lost"},
        {"job_id": "e", "state": "failed", "state_entered_at": NOW - 10, "error_code": "bad_patch"},
        {"job_id": "f", "state": "queued", "state_entered_at": NOW - 10},
    ]
    report = detect_stale_slots(jobs, NOW)
    assert [a.job_id for a in report.assessments] == ["c", "b", "d", "e", "f", "a"]
    assert report.counts() == {
        ACTIVE: 1,
        STALE: 2,
        GRADED: 1,
        RETRYABLE_ERROR: 1,
        TERMINAL_ERROR: 1,
    }
    assert [a.job_id for a in report.stale] == ["c", "b"]
    assert [a.job_id for a in report.retryable] == ["d"]


def test_detect_is_deterministic_regardless_of_input_order():
    jobs = [
        {"job_id": f"job-{i}", "state": "grading", "state_entered_at": NOW - 2000}
        for i in range(5)
    ]
    forward = detect_stale_slots(jobs, NOW)
    backward = detect_stale_slots(list(reversed(jobs)), NOW)
    assert forward == backward


def test_detect_accepts_grading_job_instances_and_empty_input():
    report = detect_stale_slots([_job()], NOW)
    assert report.assessments[0].classification == ACTIVE
    assert detect_stale_slots([], NOW).assessments == ()


def test_render_summary_lists_stale_and_retryable_jobs():
    jobs = [
        {"job_id": "pub-1", "state": "grading", "state_entered_at": NOW - 2000},
        {"job_id": "priv-1", "state": "failed", "state_entered_at": NOW, "repo": "private", "error_code": "platform_timeout"},
    ]
    text = render_summary(detect_stale_slots(jobs, NOW))
    assert text == "\n".join(
        [
            "Stale grading slot summary",
            "active: 0, stale: 1, graded: 0, retryable_error: 1, terminal_error: 0",
            "Stale jobs:",
            "- pub-1 (public repo, grading): grading exceeded SLA window by 200s",
            "Retryable jobs:",
            "- priv-1 (private repo, failed): retryable platform error: platform_timeout",
            "-- The Ormas team",
        ]
    )


def test_render_summary_when_nothing_is_stranded():
    text = render_summary(detect_stale_slots([_job(state="graded")], NOW))
    assert "all slots are Graded or active" in text
    assert text.endswith("-- The Ormas team")


def test_render_summary_rejects_non_report():
    with pytest.raises(TypeError):
        render_summary("report")


def test_by_classification_rejects_unknown_name():
    with pytest.raises(ValueError):
        StaleSlotReport(()).by_classification("lost")


def test_duplicate_job_ids_rejected():
    jobs = [_job(), _job()]
    with pytest.raises(ValueError, match="duplicate job_id"):
        detect_stale_slots(jobs, NOW)


@pytest.mark.parametrize("jobs", ["job-1", {"job_id": "x"}, 42])
def test_detect_rejects_non_iterable_job_collections(jobs):
    with pytest.raises(TypeError):
        detect_stale_slots(jobs, NOW)


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"job_id": ""}, ValueError),
        ({"job_id": "   "}, ValueError),
        ({"job_id": 7}, ValueError),
        ({"state": "paused"}, ValueError),
        ({"repo": "internal"}, ValueError),
        ({"state_entered_at": "yesterday"}, TypeError),
        ({"state_entered_at": True}, TypeError),
        ({"state_entered_at": -1}, ValueError),
        ({"state_entered_at": math.nan}, ValueError),
        ({"last_heartbeat_at": math.inf}, ValueError),
        ({"error_code": 500}, TypeError),
        ({"surprise": 1}, ValueError),
    ],
)
def test_invalid_job_records_rejected(overrides, error):
    with pytest.raises(error):
        _job(**overrides)


def test_missing_required_field_rejected():
    with pytest.raises(ValueError, match="state_entered_at"):
        GradingJob.from_mapping({"job_id": "x", "state": "queued"})


def test_non_mapping_record_rejected():
    with pytest.raises(TypeError):
        detect_stale_slots([["job-1", "running"]], NOW)


@pytest.mark.parametrize("now, error", [(-5, ValueError), ("now", TypeError), (math.nan, ValueError)])
def test_invalid_now_rejected(now, error):
    with pytest.raises(error):
        classify_job(_job(state_entered_at=0), now)


def test_future_timestamps_rejected():
    with pytest.raises(ValueError, match="future"):
        classify_job(_job(state_entered_at=NOW + 1), NOW)
    with pytest.raises(ValueError, match="future"):
        classify_job(_job(last_heartbeat_at=NOW + 1), NOW)


def test_classify_rejects_wrong_types():
    with pytest.raises(TypeError):
        classify_job({"job_id": "x"}, NOW)
    with pytest.raises(TypeError):
        classify_job(_job(), NOW, config={"running": 1})


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"state_windows_s": {"queued": 1, "running": 1}}, ValueError),
        ({"state_windows_s": {"queued": 1, "running": 1, "grading": 1, "paused": 1}}, ValueError),
        ({"state_windows_s": {"queued": 0, "running": 1, "grading": 1}}, ValueError),
        ({"state_windows_s": {"queued": "1", "running": 1, "grading": 1}}, TypeError),
        ({"state_windows_s": [("queued", 1)]}, TypeError),
        ({"heartbeat_grace_s": -1}, ValueError),
        ({"heartbeat_grace_s": math.inf}, ValueError),
        ({"heartbeat_grace_s": False}, TypeError),
    ],
)
def test_invalid_sla_config_rejected(kwargs, error):
    with pytest.raises(error):
        SlaConfig(**kwargs)
