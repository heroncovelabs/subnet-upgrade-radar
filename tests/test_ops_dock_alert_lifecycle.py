import pytest

from subnet_upgrade_radar.ops_dock_alert_lifecycle import (
    SUMMARY_MAX_LEN,
    SUMMARY_MIN_LEN,
    Alert,
    AlertLifecycleError,
    acknowledge,
    alert_fingerprint,
    alert_issues,
    fingerprint_issue,
    parse_alert,
    resolve,
    severity_issue,
    summary_issue,
)

FP = alert_fingerprint("public repo", "runtime_upgrade", "spec_version 506")


def _record(**overrides):
    record = {
        "fingerprint": FP,
        "severity": "critical",
        "summary": "Runtime upgrade 506 breaks Graded subnet weights",
        "state": "open",
        "opened_at": 1_700_000_000,
    }
    record.update(overrides)
    return record


def test_fingerprint_is_deterministic_lowercase_hex():
    again = alert_fingerprint(" public repo ", "runtime_upgrade", "spec_version 506\n")
    assert FP == again
    assert len(FP) == 64
    assert fingerprint_issue(FP) is None


def test_fingerprint_distinguishes_identity_parts():
    assert alert_fingerprint("public repo", "a", "bc") != alert_fingerprint("public repo", "ab", "c")
    assert alert_fingerprint("public repo", "r", "s") != alert_fingerprint("private repo", "r", "s")


@pytest.mark.parametrize("source", ["", "   ", None, 5])
def test_fingerprint_rejects_blank_identity(source):
    with pytest.raises(AlertLifecycleError, match="source"):
        alert_fingerprint(source, "rule", "subject")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "must be a string"),
        ("abc", "64 hex characters, got 3"),
        (FP.upper(), "lowercase hex"),
        ("g" * 64, "lowercase hex"),
        (FP + "0", "got 65"),
    ],
)
def test_fingerprint_issue_rejects_invalid(value, message):
    assert message in fingerprint_issue(value)


@pytest.mark.parametrize("value", ["info", "warning", "critical"])
def test_severity_enum_accepts_known(value):
    assert severity_issue(value) is None


@pytest.mark.parametrize("value", ["CRITICAL", "fatal", "", None, 1, ["info"]])
def test_severity_enum_rejects_unknown(value):
    assert severity_issue(value) == "severity must be one of info, warning, critical"


def test_summary_length_bounds_are_inclusive():
    assert summary_issue("x" * SUMMARY_MIN_LEN) is None
    assert summary_issue("x" * SUMMARY_MAX_LEN) is None
    assert "got 7" in summary_issue("x" * (SUMMARY_MIN_LEN - 1))
    assert "got 201" in summary_issue("x" * (SUMMARY_MAX_LEN + 1))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (42, "must be a string"),
        (" padded summary", "leading or trailing whitespace"),
        ("first line\nsecond line", "single line"),
    ],
)
def test_summary_issue_rejects_malformed(value, message):
    assert message in summary_issue(value)


def test_parse_alert_accepts_valid_record():
    alert = parse_alert(_record())
    assert alert == Alert(
        fingerprint=FP,
        severity="critical",
        summary="Runtime upgrade 506 breaks Graded subnet weights",
        state="open",
        opened_at=1_700_000_000,
    )
    assert alert.to_dict()["resolved_at"] is None
    assert alert_issues(alert.to_dict()) == []


def test_alert_issues_reports_everything_in_order():
    record = _record(fingerprint="XYZ", severity="fatal", summary="short", state="closed", extra=1)
    del record["opened_at"]
    assert alert_issues(record) == [
        "unknown field: extra",
        "missing field: opened_at",
        "fingerprint must be 64 hex characters, got 3",
        "severity must be one of info, warning, critical",
        "summary length must be between 8 and 200, got 5",
        "state must be one of open, acknowledged, resolved",
    ]


def test_parse_alert_rejects_non_mapping():
    with pytest.raises(AlertLifecycleError, match="must be a mapping"):
        parse_alert(["not", "a", "mapping"])


@pytest.mark.parametrize("opened_at", [-1, True, 1.5, "1700000000"])
def test_parse_alert_rejects_bad_opened_at(opened_at):
    with pytest.raises(AlertLifecycleError, match="opened_at must be a non-negative integer"):
        parse_alert(_record(opened_at=opened_at))


def test_resolved_record_requires_consistent_resolved_at():
    assert alert_issues(_record(state="resolved")) == [
        "resolved alert needs a non-negative integer resolved_at"
    ]
    assert alert_issues(_record(state="resolved", resolved_at=1)) == [
        "resolved_at must not be earlier than opened_at"
    ]
    assert alert_issues(_record(state="acknowledged", resolved_at=1_700_000_100)) == [
        "acknowledged alert must not have resolved_at"
    ]
    assert parse_alert(_record(state="resolved", resolved_at=1_700_000_100)).resolved_at == 1_700_000_100


def test_acknowledge_is_idempotent_and_blocked_after_resolve():
    alert = parse_alert(_record())
    acked = acknowledge(alert)
    assert acked.state == "acknowledged"
    assert acknowledge(acked) == acked
    with pytest.raises(AlertLifecycleError, match="resolved"):
        acknowledge(resolve(acked, 1_700_000_050))


def test_resolve_sets_state_and_time():
    alert = parse_alert(_record())
    resolved = resolve(alert, 1_700_000_100)
    assert resolved.state == "resolved"
    assert resolved.resolved_at == 1_700_000_100
    assert alert.state == "open"
    assert alert_issues(resolved.to_dict()) == []


def test_resolve_is_idempotent_and_keeps_first_time():
    resolved = resolve(parse_alert(_record()), 1_700_000_100)
    assert resolve(resolved, 1_700_000_100) is resolved
    assert resolve(resolved, 1_700_009_999) is resolved
    assert resolve(resolved, 1_700_009_999).resolved_at == 1_700_000_100


def test_resolve_at_opened_at_is_allowed():
    assert resolve(parse_alert(_record()), 1_700_000_000).resolved_at == 1_700_000_000


@pytest.mark.parametrize("at", [-5, True, 1.0, None])
def test_resolve_rejects_invalid_time(at):
    with pytest.raises(AlertLifecycleError, match="non-negative integer"):
        resolve(parse_alert(_record()), at)


def test_resolve_rejects_time_before_open():
    with pytest.raises(AlertLifecycleError, match="earlier than opened_at"):
        resolve(parse_alert(_record()), 1_699_999_999)
