"""Tests for the key-release audit log anomaly scanner."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.key_release_audit_anomaly_scan import (
    DEFAULT_MIN_FAILURES,
    DEFAULT_WINDOW_SECONDS,
    FAILURE_OPERATIONS,
    OK_OUTCOME,
    SUPPORTED_OPERATIONS,
    AnomalyGroup,
    AuditScanError,
    AuditScanReport,
    scan_key_release_audit_log,
)

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
DIGEST_A = "sha256:" + "a" * 16
DIGEST_B = "sha256:" + "b" * 16
DIGEST_C = "sha256:" + "c" * 16


def iso(seconds: int = 0) -> str:
    """UTC ISO-8601 timestamp ``seconds`` after T0."""
    return (T0 + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def event(
    seconds: int = 0,
    *,
    operation: str = "mint",
    outcome: str = "denied",
    runner: str = "runner-a",
    digest: str | None = DIGEST_A,
    timestamp: object = None,
    **extra,
) -> dict:
    """Build one audit event mapping; pass ``digest=None`` to omit the field.

    ``timestamp`` overrides the ``seconds``-derived ISO string when given.
    """
    row = {
        "timestamp": iso(seconds) if timestamp is None else timestamp,
        "operation": operation,
        "outcome": outcome,
        "runner": runner,
    }
    if digest is not None:
        row["digest"] = digest
    row.update(extra)
    return row


def scan(events, **options):
    return scan_key_release_audit_log(events, **options)


def test_defaults_and_constants():
    assert DEFAULT_WINDOW_SECONDS == 3600
    assert DEFAULT_MIN_FAILURES == 1
    assert FAILURE_OPERATIONS == ("mint", "attest")
    assert SUPPORTED_OPERATIONS == ("mint", "attest", "verify", "revoke")
    assert OK_OUTCOME == "ok"


def test_empty_log_yields_empty_report():
    report = scan([])
    assert isinstance(report, AuditScanReport)
    assert report.total_events == 0
    assert report.failure_events == 0
    assert report.ignored_events == 0
    assert report.anomalies == ()
    assert dict(report.failures_by_runner) == {}
    assert dict(report.failures_by_digest) == {}
    assert dict(report.failures_by_window) == {}
    assert report.window_seconds == 3600
    assert report.min_failures == 1
    assert report.min_distinct_digests == 1


def test_aggregate_mappings_are_read_only():
    report = scan([event(0)])
    for mapping in (report.failures_by_runner, report.failures_by_digest, report.failures_by_window):
        assert isinstance(mapping, MappingProxyType)
        with pytest.raises(TypeError):
            mapping["x"] = 1  # type: ignore[index]


def test_single_failure_forms_one_anomaly_group_with_exact_fields():
    report = scan([event(5, operation="mint", outcome="denied", runner="runner-a", digest=DIGEST_A)])
    assert report.total_events == 1
    assert report.failure_events == 1
    assert report.ignored_events == 0
    assert report.anomalies == (
        AnomalyGroup(
            runner="runner-a",
            digest=DIGEST_A,
            window_start="2026-12-01T00:00:00Z",
            window_end="2026-12-01T01:00:00Z",
            failure_count=1,
            operations=("mint",),
            distinct_digests=1,
            first_seen="2026-12-01T00:00:05Z",
            last_seen="2026-12-01T00:00:05Z",
        ),
    )
    assert dict(report.failures_by_runner) == {"runner-a": 1}
    assert dict(report.failures_by_digest) == {DIGEST_A: 1}
    assert dict(report.failures_by_window) == {"2026-12-01T00:00:00Z": 1}


def test_ok_events_and_non_failure_operations_are_ignored():
    events = [
        event(0, operation="mint", outcome="ok"),
        event(1, operation="attest", outcome="ok"),
        event(2, operation="verify", outcome="denied"),
        event(3, operation="revoke", outcome="denied"),
        event(4, operation="attest", outcome="denied", digest=DIGEST_B),
    ]
    report = scan(events)
    assert report.total_events == 5
    assert report.failure_events == 1
    assert report.ignored_events == 4
    assert [g.digest for g in report.anomalies] == [DIGEST_B]
    assert dict(report.failures_by_runner) == {"runner-a": 1}
    assert dict(report.failures_by_digest) == {DIGEST_B: 1}


def test_outcome_ok_is_case_insensitive():
    report = scan([event(0, outcome="OK"), event(1, outcome=" Ok "), event(2, outcome="ok")])
    assert report.failure_events == 0
    assert report.anomalies == ()


def test_non_ok_outcomes_any_value_are_failures():
    events = [
        event(0, outcome="denied"),
        event(1, outcome="timeout"),
        event(2, outcome="policy_rejected"),
    ]
    report = scan(events)
    assert report.failure_events == 3
    [group] = report.anomalies
    assert group.failure_count == 3
    assert group.first_seen == iso(0)
    assert group.last_seen == iso(2)


def test_groups_split_by_runner_and_digest():
    events = [
        event(0, runner="runner-a", digest=DIGEST_A),
        event(1, runner="runner-a", digest=DIGEST_A),
        event(2, runner="runner-b", digest=DIGEST_A),
        event(3, runner="runner-a", digest=DIGEST_B),
    ]
    report = scan(events)
    by_key = {(g.runner, g.digest): g.failure_count for g in report.anomalies}
    assert by_key == {
        ("runner-a", DIGEST_A): 2,
        ("runner-a", DIGEST_B): 1,
        ("runner-b", DIGEST_A): 1,
    }
    assert dict(report.failures_by_runner) == {"runner-a": 3, "runner-b": 1}
    assert dict(report.failures_by_digest) == {DIGEST_A: 3, DIGEST_B: 1}


def test_groups_split_by_time_window_across_hour_boundary():
    events = [
        event(3599, digest=DIGEST_A),  # 00:59:59 -> first hour
        event(3600, digest=DIGEST_A),  # 01:00:00 -> second hour
        event(3601, digest=DIGEST_A),
    ]
    report = scan(events)
    assert [(g.window_start, g.failure_count) for g in report.anomalies] == [
        ("2026-12-01T00:00:00Z", 1),
        ("2026-12-01T01:00:00Z", 2),
    ]
    assert dict(report.failures_by_window) == {
        "2026-12-01T00:00:00Z": 1,
        "2026-12-01T01:00:00Z": 2,
    }
    second = report.anomalies[1]
    assert second.first_seen == "2026-12-01T01:00:00Z"
    assert second.last_seen == "2026-12-01T01:00:01Z"
    assert second.window_end == "2026-12-01T02:00:00Z"


def test_window_seconds_option_uses_floor_buckets():
    events = [
        event(0, digest=DIGEST_A),
        event(59, digest=DIGEST_A),
        event(60, digest=DIGEST_A),
        event(119, digest=DIGEST_A),
        event(120, digest=DIGEST_A),
    ]
    report = scan(events, window_seconds=60)
    assert [(g.window_start, g.failure_count) for g in report.anomalies] == [
        ("2026-12-01T00:00:00Z", 2),
        ("2026-12-01T00:01:00Z", 2),
        ("2026-12-01T00:02:00Z", 1),
    ]
    assert dict(report.failures_by_window) == {
        "2026-12-01T00:00:00Z": 2,
        "2026-12-01T00:01:00Z": 2,
        "2026-12-01T00:02:00Z": 1,
    }
    assert report.window_seconds == 60


def test_window_seconds_of_one_groups_only_identical_instants():
    report = scan(
        [event(0), event(0), event(1)],
        window_seconds=1,
    )
    assert [(g.window_start, g.failure_count) for g in report.anomalies] == [
        ("2026-12-01T00:00:00Z", 2),
        ("2026-12-01T00:00:01Z", 1),
    ]


def test_min_failures_threshold_filters_groups():
    events = [
        event(0, digest=DIGEST_A),
        event(1, digest=DIGEST_A),
        event(2, digest=DIGEST_A),
        event(3, digest=DIGEST_B),
        event(4, digest=DIGEST_B),
        event(5, digest=DIGEST_C),
    ]
    report = scan(events, min_failures=2)
    assert [(g.digest, g.failure_count) for g in report.anomalies] == [
        (DIGEST_A, 3),
        (DIGEST_B, 2),
    ]
    # Aggregate counts still cover every failure event, including sub-threshold groups.
    assert report.failure_events == 6
    assert dict(report.failures_by_digest) == {DIGEST_A: 3, DIGEST_B: 2, DIGEST_C: 1}
    assert report.min_failures == 2


def test_min_failures_above_every_group_yields_no_anomalies():
    report = scan([event(0), event(1)], min_failures=5)
    assert report.anomalies == ()
    assert report.failure_events == 2


def test_default_min_distinct_digests_keeps_undigested_groups():
    events = [
        event(0, digest=None),
        event(1, digest=None),
        event(2, digest=DIGEST_A),
    ]
    report = scan(events)
    by_digest = {g.digest: g for g in report.anomalies}
    assert set(by_digest) == {"", DIGEST_A}
    assert by_digest[""].failure_count == 2
    assert by_digest[""].distinct_digests == 0
    assert by_digest[DIGEST_A].distinct_digests == 1


def test_min_distinct_digests_above_one_requires_a_digest():
    events = [
        event(0, digest=None),
        event(1, digest=None),
        event(2, digest=DIGEST_A),
    ]
    strict = scan(events, min_distinct_digests=2)
    assert strict.anomalies == ()
    assert strict.min_distinct_digests == 2
    # Aggregate counts still cover every failure event.
    assert dict(strict.failures_by_digest) == {"": 2, DIGEST_A: 1}


def test_missing_and_blank_digests_normalise_to_empty_string():
    events = [
        event(0, digest=None),
        event(1, digest="   "),
        {"timestamp": iso(2), "operation": "mint", "outcome": "error", "runner": "runner-a"},
    ]
    report = scan(events)
    [group] = report.anomalies
    assert group.digest == ""
    assert group.failure_count == 3
    assert group.distinct_digests == 0
    assert dict(report.failures_by_digest) == {"": 3}


def test_digest_and_runner_are_whitespace_trimmed():
    report = scan([event(0, runner="  runner-a  ", digest="  " + DIGEST_A + " ")])
    [group] = report.anomalies
    assert group.runner == "runner-a"
    assert group.digest == DIGEST_A


def test_operation_is_case_and_whitespace_insensitive():
    report = scan([event(0, operation="  Attest "), event(60, operation="MINT")])
    [group] = report.anomalies
    assert group.operations == ("attest", "mint")
    assert group.failure_count == 2


def test_mixed_mint_and_attest_failures_share_a_group_and_report_sorted_operations():
    events = [
        event(0, operation="mint"),
        event(10, operation="attest"),
        event(20, operation="mint"),
    ]
    [group] = scan(events).anomalies
    assert group.operations == ("attest", "mint")
    assert group.failure_count == 3


def test_anomalies_are_ordered_by_window_then_runner_then_digest():
    events = [
        event(3700, runner="runner-z", digest=DIGEST_A),
        event(3700, runner="runner-a", digest=DIGEST_C),
        event(3700, runner="runner-a", digest=DIGEST_A),
        event(100, runner="runner-z", digest=DIGEST_A),
        event(100, runner="runner-a", digest=DIGEST_B),
        event(100, runner="runner-a", digest=DIGEST_A),
    ]
    report = scan(events)
    assert [(g.window_start, g.runner, g.digest) for g in report.anomalies] == [
        ("2026-12-01T00:00:00Z", "runner-a", DIGEST_A),
        ("2026-12-01T00:00:00Z", "runner-a", DIGEST_B),
        ("2026-12-01T00:00:00Z", "runner-z", DIGEST_A),
        ("2026-12-01T01:00:00Z", "runner-a", DIGEST_A),
        ("2026-12-01T01:00:00Z", "runner-a", DIGEST_C),
        ("2026-12-01T01:00:00Z", "runner-z", DIGEST_A),
    ]


def test_report_is_independent_of_input_order():
    events = [
        event(0, runner="runner-b", digest=DIGEST_B, operation="attest"),
        event(100, runner="runner-a", digest=DIGEST_A),
        event(3800, runner="runner-a", digest=DIGEST_A),
        event(50, runner="runner-a", digest=DIGEST_A, outcome="ok"),
        event(40, runner="runner-c", digest=DIGEST_C, operation="mint"),
    ]
    forward = scan(events)
    backward = scan(list(reversed(events)))
    assert forward == backward


def test_repeated_scans_are_equal_and_records_are_frozen():
    events = [event(0), event(1, operation="attest")]
    first = scan(events)
    second = scan(events)
    assert first == second
    [group] = first.anomalies
    assert isinstance(group, AnomalyGroup)
    with pytest.raises(FrozenInstanceError):
        group.failure_count = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.total_events = 0  # type: ignore[misc]


def test_events_can_be_any_iterable_of_mappings():
    generator = (row for row in [event(0), event(1)])
    report = scan(generator)
    assert report.failure_events == 2


def test_timestamp_accepts_datetime_values_naive_as_utc():
    events = [
        event(0),
        event(0, timestamp=datetime(2026, 12, 1, 0, 30)),
        event(0, timestamp=datetime(2026, 12, 1, 0, 45, tzinfo=timezone.utc)),
    ]
    report = scan(events)
    [group] = report.anomalies
    assert group.failure_count == 3
    assert group.first_seen == "2026-12-01T00:00:00Z"
    assert group.last_seen == "2026-12-01T00:45:00Z"


def test_timestamp_offsets_are_converted_to_utc_windows():
    # 07:30+07:00 is 00:30Z -> first hour bucket.
    # 01:30+02:00 is 23:30Z on Nov 30 -> previous day's last bucket.
    events = [
        event(0, timestamp="2026-12-01T07:30:00+07:00"),
        event(0, timestamp="2026-12-01T01:30:00+02:00"),
    ]
    report = scan(events)
    assert [(g.window_start, g.window_end) for g in report.anomalies] == [
        ("2026-11-30T23:00:00Z", "2026-12-01T00:00:00Z"),
        ("2026-12-01T00:00:00Z", "2026-12-01T01:00:00Z"),
    ]


def test_timestamp_accepts_lowercase_z_and_space_separator():
    events = [
        event(0, timestamp="2026-12-01t00:00:10z"),
        event(0, timestamp="2026-12-01 00:00:20Z"),
    ]
    report = scan(events)
    [group] = report.anomalies
    assert group.failure_count == 2
    assert group.first_seen == "2026-12-01T00:00:10Z"
    assert group.last_seen == "2026-12-01T00:00:20Z"


def test_windows_before_the_unix_epoch_floor_toward_negative_infinity():
    events = [
        event(0, timestamp="1969-12-31T23:59:59Z"),  # -1 s -> bucket -1
        event(0, timestamp="1969-12-31T23:00:00Z"),  # -3600 s -> bucket -1
        event(0, timestamp="1970-01-01T00:00:00Z"),  # 0 s -> bucket 0
    ]
    report = scan(events)
    assert [(g.window_start, g.failure_count) for g in report.anomalies] == [
        ("1969-12-31T23:00:00Z", 2),
        ("1970-01-01T00:00:00Z", 1),
    ]


def test_sub_second_timestamps_stay_in_their_window():
    events = [
        event(0, timestamp="2026-12-01T00:59:59.999999Z"),
        event(0, timestamp="2026-12-02T00:00:00.000001Z"),
    ]
    report = scan(events)
    assert [g.window_start for g in report.anomalies] == [
        "2026-12-01T00:00:00Z",
        "2026-12-02T00:00:00Z",
    ]


def test_first_and_last_seen_are_taken_from_event_timestamps_not_input_order():
    events = [
        event(900),
        event(100),
        event(500),
    ]
    [group] = scan(events).anomalies
    assert group.first_seen == "2026-12-01T00:01:40Z"
    assert group.last_seen == "2026-12-01T00:15:00Z"
    assert group.failure_count == 3


def test_event_detail_is_never_echoed_or_grouped_on():
    events = [
        event(0, detail="first secret-token-123"),
        event(1, detail="second secret-token-456"),
    ]
    report = scan(events)
    [group] = report.anomalies
    assert group.failure_count == 2
    rendered = repr(report)
    assert "secret-token-123" not in rendered
    assert "secret-token-456" not in rendered


def test_error_messages_do_not_echo_event_content():
    leaked = "super-secret-value"
    with pytest.raises(AuditScanError) as excinfo:
        scan([event(0, detail=leaked, outcome="")])
    assert leaked not in str(excinfo.value)
    assert "events[0]" in str(excinfo.value)
    assert "outcome" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Invalid options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["window_seconds", "min_failures", "min_distinct_digests"])
@pytest.mark.parametrize("bad", [0, -1, -100])
def test_non_positive_option_values_are_rejected(name, bad):
    with pytest.raises(AuditScanError) as excinfo:
        scan([], **{name: bad})
    assert name in str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize("name", ["window_seconds", "min_failures", "min_distinct_digests"])
@pytest.mark.parametrize("bad", [True, False, 1.0, "60", None])
def test_non_integer_option_values_are_rejected(name, bad):
    with pytest.raises(AuditScanError) as excinfo:
        scan([], **{name: bad})
    assert name in str(excinfo.value)


# ---------------------------------------------------------------------------
# Invalid events
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 42, "not an iterable of mappings", {"a": 1}, b"bytes"])
def test_non_iterable_or_string_log_is_rejected(bad):
    with pytest.raises(AuditScanError):
        scan(bad)


@pytest.mark.parametrize("bad", [None, "event", 7, ["timestamp"], ("x",)])
def test_non_mapping_event_is_rejected_with_index(bad):
    with pytest.raises(AuditScanError) as excinfo:
        scan([event(0), bad])
    assert "events[1]" in str(excinfo.value)


@pytest.mark.parametrize("field", ["timestamp", "operation", "outcome", "runner"])
def test_missing_required_field_is_rejected_with_index_and_field(field):
    broken = event(0)
    del broken[field]
    with pytest.raises(AuditScanError) as excinfo:
        scan([event(0), broken])
    assert "events[1]" in str(excinfo.value)
    assert field in str(excinfo.value)


@pytest.mark.parametrize(
    "bad_timestamp",
    [
        None,
        0,
        1700000000.0,
        True,
        "",
        "   ",
        "yesterday",
        "2026-12-01",
        "2026-12-01T00:00:00+0700",
        "2026-13-40T00:00:00Z",
        "2026-12-01T25:00:00Z",
        100 * "x",
    ],
)
def test_invalid_timestamps_are_rejected(bad_timestamp):
    with pytest.raises(AuditScanError) as excinfo:
        scan([event(0), {**event(0), "timestamp": bad_timestamp}])
    assert "events[1]" in str(excinfo.value)
    assert "timestamp" in str(excinfo.value)


@pytest.mark.parametrize("bad_operation", [None, 1, "", "   ", "unknown", "burn", "attest!", "sign"])
def test_invalid_operation_names_are_rejected(bad_operation):
    with pytest.raises(AuditScanError) as excinfo:
        scan([{**event(0), "operation": bad_operation}])
    assert "operation" in str(excinfo.value)


@pytest.mark.parametrize("bad_outcome", [None, 1, "", "   ", True])
def test_invalid_outcome_values_are_rejected(bad_outcome):
    with pytest.raises(AuditScanError) as excinfo:
        scan([{**event(0), "outcome": bad_outcome}])
    assert "outcome" in str(excinfo.value)


@pytest.mark.parametrize("bad_runner", [None, 1, "", "   ", ["runner-a"]])
def test_invalid_runner_values_are_rejected(bad_runner):
    with pytest.raises(AuditScanError) as excinfo:
        scan([{**event(0), "runner": bad_runner}])
    assert "runner" in str(excinfo.value)


@pytest.mark.parametrize("bad_digest", [1, 3.5, ["sha256"], {"digest": "x"}])
def test_non_string_digest_is_rejected(bad_digest):
    with pytest.raises(AuditScanError) as excinfo:
        scan([{**event(0), "digest": bad_digest}])
    assert "digest" in str(excinfo.value)


def test_invalid_events_are_rejected_even_when_they_would_be_ignored():
    with pytest.raises(AuditScanError):
        scan([{**event(0, outcome="ok"), "runner": ""}])


def test_error_type_is_a_value_error():
    assert issubclass(AuditScanError, ValueError)
    with pytest.raises(ValueError):
        scan([event(0, operation="nope")])


def test_scan_never_mutates_input_events():
    events = [event(0), event(60, runner="runner-b")]
    snapshot = [dict(row) for row in events]
    scan(events)
    assert events == snapshot


def test_summary_counts_are_consistent_for_a_mixed_log():
    events = [
        event(0, digest=DIGEST_A),
        event(30, operation="attest", digest=DIGEST_A),
        event(60, outcome="ok", digest=DIGEST_A),
        event(90, operation="verify", outcome="denied"),
        event(3600, runner="runner-b", digest=DIGEST_B),
        event(3610, runner="runner-b", digest=DIGEST_B),
    ]
    report = scan(events)
    assert report.total_events == 6
    assert report.failure_events == 4
    assert report.ignored_events == 2
    assert report.total_events == report.failure_events + report.ignored_events
    assert sum(report.failures_by_runner.values()) == report.failure_events
    assert sum(report.failures_by_digest.values()) == report.failure_events
    assert sum(report.failures_by_window.values()) == report.failure_events
    assert sum(g.failure_count for g in report.anomalies) == report.failure_events
