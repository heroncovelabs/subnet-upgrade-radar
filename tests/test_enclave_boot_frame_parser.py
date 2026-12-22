import json

import pytest

from subnet_upgrade_radar.enclave_boot_frame_parser import (
    LIFECYCLE,
    REFUSAL_FRAMES,
    Anomaly,
    StartupRefusal,
    Transition,
    parse_frames,
    parse_frames_file,
)


def _log(*names):
    return "".join(json.dumps({"type": name}) + "\n" for name in names)


def test_full_lifecycle_reaches_offer_ready():
    report = parse_frames(_log(*LIFECYCLE))
    assert report.status == "offer_ready"
    assert not report.startup_refused
    assert report.anomalies == ()
    (attempt,) = report.attempts
    assert attempt.transitions == tuple(
        Transition(state, line) for line, state in enumerate(LIFECYCLE, start=1)
    )
    assert attempt.missing_states == ()


@pytest.mark.parametrize("count", [1, 2, 3])
def test_partial_lifecycle_is_incomplete(count):
    report = parse_frames(_log(*LIFECYCLE[:count]))
    assert report.status == "incomplete"
    assert report.attempts[0].state == LIFECYCLE[count - 1]
    assert report.attempts[0].missing_states == LIFECYCLE[count:]


@pytest.mark.parametrize("source", ["", "\n  \n", b""])
def test_empty_log_has_no_boot(source):
    report = parse_frames(source)
    assert report.status == "no_boot"
    assert report.attempts == ()
    assert report.anomalies == ()


@pytest.mark.parametrize("name", sorted(REFUSAL_FRAMES))
def test_refusal_frames_are_flagged(name):
    report = parse_frames(_log("booted", name))
    assert report.status == "refused"
    assert report.startup_refused
    assert report.refusals == (StartupRefusal(2, "booted", None),)


def test_refusal_before_boot():
    report = parse_frames(_log("startup_refused"))
    assert report.status == "refused"
    assert report.refusals == (StartupRefusal(1, None, None),)


def test_refused_attempt_cannot_advance():
    report = parse_frames(_log("booted", "refused", "ready"))
    assert report.status == "refused"
    assert report.attempts[0].state == "booted"
    assert report.anomalies == (Anomaly(3, "transition_after_refusal", "ready"),)


def test_refusal_after_offer_ready_is_not_a_startup_refusal():
    report = parse_frames(_log(*LIFECYCLE, "refused"))
    assert report.status == "offer_ready"
    assert not report.startup_refused
    assert report.anomalies == (Anomaly(5, "refusal_after_offer_ready", "refused"),)


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("attestation_failed", "attestation_failed"),
        ("free text with a secret", None),
        ("x" * 65, None),
        ({"code": 1}, None),
    ],
)
def test_refusal_reason_keeps_only_short_codes(reason, expected):
    line = json.dumps({"type": "startup_refused", "reason": reason})
    assert parse_frames(line).refusals[0].reason == expected


def test_reboot_after_refusal_starts_new_attempt_and_keeps_the_flag():
    report = parse_frames(_log("booted", "refused", *LIFECYCLE))
    assert [a.status for a in report.attempts] == ["refused", "offer_ready"]
    assert report.status == "offer_ready"
    assert report.startup_refused
    assert report.anomalies == ()


def test_reboot_mid_lifecycle_starts_new_attempt():
    report = parse_frames(_log("booted", "ready", "booted"))
    assert [a.state for a in report.attempts] == ["ready", "booted"]
    assert report.status == "incomplete"


def test_skipped_state_is_out_of_order_and_does_not_advance():
    report = parse_frames(_log("booted", "queue_received"))
    assert report.attempts[0].state == "booted"
    assert report.anomalies == (Anomaly(2, "out_of_order", "queue_received"),)


def test_transition_before_boot_is_out_of_order():
    report = parse_frames(_log("ready", *LIFECYCLE))
    assert len(report.attempts) == 1
    assert report.status == "offer_ready"
    assert report.anomalies == (Anomaly(1, "out_of_order", "ready"),)


def test_repeated_transition_is_duplicate():
    report = parse_frames(_log("booted", "ready", "ready"))
    assert report.anomalies == (Anomaly(3, "duplicate_transition", "ready"),)


def test_bad_lines_are_reported_and_parsing_continues():
    text = "\n".join(
        [
            '{"type": "booted"}',
            "not json",
            "[1, 2]",
            "",
            '{"seq": 1}',
            '{"type": 7}',
            "[" * 100_000,
            '{"type": "ready"}',
            '{"type": "queue_rec',
        ]
    )
    report = parse_frames(text)
    assert report.attempts[0].state == "ready"
    assert [(a.line, a.kind) for a in report.anomalies] == [
        (2, "malformed_line"),
        (3, "malformed_line"),
        (5, "missing_type"),
        (6, "missing_type"),
        (7, "malformed_line"),
        (9, "malformed_line"),
    ]


def test_event_key_fallback_and_unrelated_frames_ignored():
    report = parse_frames(['{"event": "booted"}', '{"type": "heartbeat"}', '{"type": "ready"}'])
    assert report.attempts[0].state == "ready"
    assert report.ignored_frames == 1
    assert report.anomalies == ()


def test_crlf_bom_and_unicode_line_separator():
    text = '\ufeff{"type": "booted", "note": "a\u2028b"}\r\n{"type": "ready"}\r\n'
    for source in (text, text.encode("utf-8")):
        report = parse_frames(source)
        assert report.attempts[0].state == "ready"
        assert report.anomalies == ()


def test_parse_file_reports_undecodable_line(tmp_path):
    path = tmp_path / "frames.jsonl"
    path.write_bytes(b'{"type": "booted"}\n\xff\xfe\n{"type": "ready"}\n')
    report = parse_frames_file(path)
    assert report.attempts[0].state == "ready"
    assert report.anomalies == (Anomaly(2, "malformed_line"),)


def test_parse_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        parse_frames_file(tmp_path / "absent.jsonl")


def test_to_dict_is_json_serializable_and_deterministic():
    text = _log("booted", "refused", "ready")
    data = parse_frames(text).to_dict()
    assert data == parse_frames(text).to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["status"] == "refused"
    assert data["attempts"][0]["missing_states"] == ["ready", "queue_received", "offer_ready"]
    assert data["attempts"][0]["refusals"] == [{"line": 2, "after_state": "booted", "reason": None}]
    assert data["anomalies"] == [{"line": 3, "kind": "transition_after_refusal", "frame": "ready"}]
