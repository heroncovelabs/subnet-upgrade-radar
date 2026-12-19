from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.capability_map.evidence_freshness import (
    STATUS_AGING,
    STATUS_FRESH,
    STATUS_INVALID,
    STATUS_STALE,
    STATUS_UNVERIFIED,
    Badge,
    FreshnessRecord,
    FreshnessThresholds,
    assess_record,
    audit_freshness,
    parse_timestamp,
    render_badge,
    report_badge,
)

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def _days_ago(days, **extra):
    return NOW - timedelta(days=days, **extra)


def test_default_thresholds():
    thresholds = FreshnessThresholds()
    assert (thresholds.aging_after_days, thresholds.stale_after_days) == (30, 90)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aging_after_days": -1},
        {"stale_after_days": -5},
        {"aging_after_days": 1.5},
        {"stale_after_days": True},
        {"aging_after_days": 10, "stale_after_days": 5},
    ],
)
def test_thresholds_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        FreshnessThresholds(**kwargs)


def test_classify_boundaries_are_inclusive_of_threshold_day():
    thresholds = FreshnessThresholds(aging_after_days=7, stale_after_days=14)
    assert thresholds.classify(timedelta(0)) == STATUS_FRESH
    assert thresholds.classify(timedelta(days=7)) == STATUS_FRESH
    assert thresholds.classify(timedelta(days=7, seconds=1)) == STATUS_AGING
    assert thresholds.classify(timedelta(days=14)) == STATUS_AGING
    assert thresholds.classify(timedelta(days=14, seconds=1)) == STATUS_STALE


def test_zero_thresholds_make_any_positive_age_stale():
    thresholds = FreshnessThresholds(aging_after_days=0, stale_after_days=0)
    assert thresholds.classify(timedelta(0)) == STATUS_FRESH
    assert thresholds.classify(timedelta(seconds=1)) == STATUS_STALE


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2026-12-01T00:00:00Z", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("2026-12-01T00:00:00z", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("2026-12-01T02:00:00+02:00", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("2026-12-01", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        (" 2026-12-01T00:00:00 ", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        (datetime(2026, 12, 1), datetime(2026, 12, 1, tzinfo=timezone.utc)),
    ],
)
def test_parse_timestamp_normalises_to_utc(value, expected):
    parsed = parse_timestamp(value)
    assert parsed == expected
    assert parsed.tzinfo == timezone.utc


@pytest.mark.parametrize("value", ["", "   ", "yesterday", "2026-13-01", 1700000000, None])
def test_parse_timestamp_rejects_bad_input(value):
    with pytest.raises(ValueError):
        parse_timestamp(value)


def test_assess_record_fresh_reports_age():
    record = assess_record("sn1", _days_ago(3, hours=5), NOW)
    assert record == FreshnessRecord(
        "sn1", STATUS_FRESH, _days_ago(3, hours=5), 3, "verified 3 day(s) ago"
    )


def test_assess_record_missing_timestamp_is_unverified():
    record = assess_record("sn1", None, NOW)
    assert record.status == STATUS_UNVERIFIED
    assert record.verified_at is None and record.age_days is None


def test_assess_record_unparseable_timestamp_is_invalid():
    record = assess_record("sn1", "not-a-date", NOW)
    assert record.status == STATUS_INVALID
    assert "unparseable" in record.detail


def test_assess_record_future_timestamp_is_invalid():
    record = assess_record("sn1", NOW + timedelta(minutes=1), NOW)
    assert record.status == STATUS_INVALID
    assert record.age_days is None
    assert "future" in record.detail


def test_assess_record_accepts_naive_now_as_utc():
    record = assess_record("sn1", "2026-12-18T12:00:00Z", NOW.replace(tzinfo=None))
    assert (record.status, record.age_days) == (STATUS_FRESH, 1)


def test_audit_freshness_classifies_mixed_records_in_order():
    records = [
        {"id": "sn1", "verified_at": _days_ago(1).isoformat()},
        {"id": "sn8", "verified_at": _days_ago(45)},
        {"id": "sn19", "verified_at": "2026-01-01T00:00:00Z"},
        {"id": "sn21"},
        {"id": "sn64", "verified_at": "garbage"},
    ]
    report = audit_freshness(records, NOW)

    assert [r.record_id for r in report.records] == ["sn1", "sn8", "sn19", "sn21", "sn64"]
    assert [r.status for r in report.records] == [
        STATUS_FRESH,
        STATUS_AGING,
        STATUS_STALE,
        STATUS_UNVERIFIED,
        STATUS_INVALID,
    ]
    assert report.counts() == {
        STATUS_FRESH: 1,
        STATUS_AGING: 1,
        STATUS_STALE: 1,
        STATUS_UNVERIFIED: 1,
        STATUS_INVALID: 1,
    }
    assert [r.record_id for r in report.stale_records] == ["sn19"]
    assert report.stale_records[0].age_days == 352
    assert [r.record_id for r in report.with_status(STATUS_UNVERIFIED, STATUS_INVALID)] == [
        "sn21",
        "sn64",
    ]
    assert report.overall_status == STATUS_INVALID
    assert report.audited_at == NOW


def test_audit_freshness_custom_thresholds_and_keys():
    records = [
        {"capability": "text-gen", "last_checked": _days_ago(2)},
        {"capability": "embeddings", "last_checked": _days_ago(6)},
        {"capability": "vision", "last_checked": _days_ago(11)},
    ]
    thresholds = FreshnessThresholds(aging_after_days=3, stale_after_days=10)
    report = audit_freshness(
        records, NOW, thresholds, id_key="capability", timestamp_key="last_checked"
    )
    assert [r.status for r in report.records] == [STATUS_FRESH, STATUS_AGING, STATUS_STALE]
    assert report.thresholds == thresholds
    assert report.overall_status == STATUS_STALE


def test_audit_freshness_all_fresh():
    report = audit_freshness([{"id": "a", "verified_at": NOW}], NOW)
    assert report.overall_status == STATUS_FRESH
    assert report.stale_records == ()


def test_audit_freshness_empty_input():
    report = audit_freshness([], NOW)
    assert report.records == ()
    assert report.overall_status == STATUS_UNVERIFIED
    assert set(report.counts().values()) == {0}


def test_overall_status_ranks_unverified_above_stale():
    records = [{"id": "a", "verified_at": _days_ago(400)}, {"id": "b"}]
    assert audit_freshness(records, NOW).overall_status == STATUS_UNVERIFIED


@pytest.mark.parametrize("records", [[{}], [{"id": ""}], [{"id": 7}]])
def test_audit_freshness_requires_string_ids(records):
    with pytest.raises(ValueError, match="record 0"):
        audit_freshness(records, NOW)


def test_audit_freshness_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        audit_freshness([{"id": "a"}, {"id": "a"}], NOW)


def test_audit_freshness_requires_datetime_now():
    with pytest.raises(TypeError):
        audit_freshness([], "2026-12-19")


def test_audit_is_deterministic():
    records = [{"id": "a", "verified_at": _days_ago(40)}, {"id": "b"}]
    assert audit_freshness(records, NOW) == audit_freshness(records, NOW)


@pytest.mark.parametrize(
    "status, message, color",
    [
        (STATUS_FRESH, "fresh", "brightgreen"),
        (STATUS_AGING, "aging", "yellow"),
        (STATUS_STALE, "stale", "red"),
        (STATUS_UNVERIFIED, "unverified", "lightgrey"),
        (STATUS_INVALID, "invalid", "critical"),
    ],
)
def test_render_badge_per_status(status, message, color):
    assert render_badge(status) == Badge("evidence", message, color)


def test_render_badge_rejects_unknown_status():
    with pytest.raises(ValueError):
        render_badge("expired")


def test_badge_url_and_markdown_escape_shields_separators():
    badge = render_badge(STATUS_STALE, label="capability-map evidence_v2")
    assert badge.url() == (
        "https://img.shields.io/badge/capability--map%20evidence__v2-stale-red"
    )
    assert badge.markdown() == (
        "![capability-map evidence_v2: stale]"
        "(https://img.shields.io/badge/capability--map%20evidence__v2-stale-red)"
    )


def test_report_badge_summarises_worst_status():
    records = [
        {"id": "a", "verified_at": _days_ago(1)},
        {"id": "b", "verified_at": _days_ago(100)},
        {"id": "c", "verified_at": _days_ago(200)},
    ]
    badge = report_badge(audit_freshness(records, NOW))
    assert badge == Badge("evidence", "2/3 stale", "red")
    assert badge.url() == "https://img.shields.io/badge/evidence-2%2F3%20stale-red"


def test_report_badge_all_fresh_and_empty():
    fresh = audit_freshness([{"id": "a", "verified_at": NOW}], NOW)
    assert report_badge(fresh, label="capmap") == Badge("capmap", "1/1 fresh", "brightgreen")
    assert report_badge(audit_freshness([], NOW)) == Badge("evidence", "no records", "lightgrey")
