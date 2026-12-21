from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.inbox_sla_response_tracker import (
    KIND_NOTE,
    KIND_REPLY,
    KIND_REQUEST,
    InboxEntry,
    InboxParseError,
    SlaBreach,
    find_sla_breaches,
    parse_inbox,
    render_breach_report,
    track_inbox_sla,
)

UTC = timezone.utc
HOUR = 3600

INBOX = """# Cross-lane inbox

Preamble text is ignored.

## 2026-12-20T09:00:00Z | from: public-repo | to: private-repo | id: REQ-1 | kind: request
Please confirm the Graded review window.

## 2026-12-20T10:00:00Z | from: private-repo | to: public-repo | id: REQ-2 | kind: request
Need the public repo release notes.

## 2026-12-20T10:30:00+00:00 | from: public-repo | to: private-repo | id: RE-1 | kind: reply | re: REQ-1
Wrong lane: the public repo cannot answer its own request.

## 2026-12-20T11:00:00Z | from: public-repo | to: private-repo | id: NOTE-1 | kind: note
FYI only.

## 2026-12-20T12:00:00Z | from: public-repo | to: private-repo | id: RE-2 | kind: reply | re: REQ-2
Release notes attached.
"""


def at(hour: int, minute: int = 0, day: int = 20) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def header(ts: str = "2026-12-20T09:00:00Z", **fields: str) -> str:
    values = {"from": "public-repo", "to": "private-repo", "id": "REQ-1", "kind": "request"}
    values.update(fields)
    parts = [ts] + [f"{key}: {value}" for key, value in values.items()]
    return "## " + " | ".join(parts)


# --- parsing ---------------------------------------------------------------


def test_parse_inbox_reads_entries_in_document_order():
    entries = parse_inbox(INBOX)
    assert [e.entry_id for e in entries] == ["REQ-1", "REQ-2", "RE-1", "NOTE-1", "RE-2"]
    first = entries[0]
    assert first == InboxEntry(
        entry_id="REQ-1",
        timestamp=at(9),
        from_lane="public-repo",
        to_lane="private-repo",
        kind=KIND_REQUEST,
        reply_to=None,
        body="Please confirm the Graded review window.",
        line_no=5,
    )
    assert entries[2].kind == KIND_REPLY and entries[2].reply_to == "REQ-1"
    assert entries[2].timestamp == at(10, 30)
    assert entries[3].kind == KIND_NOTE


def test_parse_inbox_normalises_case_and_fractional_seconds():
    text = header(
        "2026-12-20T09:00:00.250Z", **{"from": "Public-Repo", "kind": "REQUEST"}
    )
    (entry,) = parse_inbox(text)
    assert entry.from_lane == "public-repo"
    assert entry.kind == KIND_REQUEST
    assert entry.timestamp == datetime(2026, 12, 20, 9, 0, 0, 250000, tzinfo=UTC)
    assert entry.body == ""


def test_parse_inbox_empty_and_preamble_only_documents():
    assert parse_inbox("") == []
    assert parse_inbox("# Title\n\nNo entries yet.\n") == []


def test_parse_inbox_rejects_non_string():
    with pytest.raises(TypeError):
        parse_inbox(b"## bytes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "ts",
    [
        "2026-12-20T09:00:00",  # naive
        "2026-12-20T09:00:00+02:00",  # non-UTC offset
        "2026-12-20 09:00:00Z",  # missing T
        "yesterday",
        "2026-13-40T09:00:00Z",  # impossible date
    ],
)
def test_parse_inbox_rejects_non_utc_or_invalid_timestamps(ts):
    with pytest.raises(InboxParseError, match="line 1"):
        parse_inbox(header(ts))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("## 2026-12-20T09:00:00Z | from: public-repo | to: private-repo | id: R", "missing field"),
        (header(extra="x"), "unknown field"),
        (header() + " | id: REQ-9", "duplicate field"),
        ("## 2026-12-20T09:00:00Z | from public-repo", "key: value"),
        (header(kind="question"), "kind must be one of"),
        (header(to="public-repo"), "cross lanes"),
        (header(**{"from": "public repo"}), "invalid from lane"),
        (header(id="REQ 1"), "invalid id"),
        (header(kind="reply"), "require a 're' field"),
        (header(re="REQ-0"), "only reply entries"),
    ],
)
def test_parse_inbox_rejects_malformed_headers(text, message):
    with pytest.raises(InboxParseError, match=message):
        parse_inbox(text)


def test_parse_inbox_rejects_duplicate_ids_with_line_numbers():
    text = header() + "\nbody\n" + header("2026-12-20T10:00:00Z")
    with pytest.raises(InboxParseError, match="line 3: duplicate id 'REQ-1'.*line 1") as info:
        parse_inbox(text)
    assert info.value.line_no == 3


def test_parse_inbox_rejects_reply_to_unknown_or_non_request():
    reply = header(
        "2026-12-20T10:00:00Z",
        **{"from": "private-repo", "to": "public-repo", "id": "RE-1", "kind": "reply", "re": "N-1"},
    )
    with pytest.raises(InboxParseError, match="unknown request 'N-1'"):
        parse_inbox(reply)
    with pytest.raises(InboxParseError, match="unknown request 'N-1'"):
        parse_inbox(header(id="N-1", kind="note") + "\n" + reply)


def test_invalid_input_errors_are_value_errors():
    assert issubclass(InboxParseError, ValueError)


# --- breach detection --------------------------------------------------------


def test_flags_unanswered_request_past_window_ignoring_wrong_lane_reply():
    breaches = track_inbox_sla(INBOX, {"private-repo": 4 * HOUR, "public-repo": 4 * HOUR}, at(14))
    assert breaches == [
        SlaBreach(
            entry_id="REQ-1",
            from_lane="public-repo",
            to_lane="private-repo",
            requested_at=at(9),
            deadline=at(13),
            overdue_seconds=HOUR,
        )
    ]


def test_request_within_window_is_not_flagged():
    assert track_inbox_sla(INBOX, {"private-repo": 6 * HOUR}, at(14), default_window_s=HOUR) == []


def test_deadline_boundary_is_not_a_breach():
    assert track_inbox_sla(INBOX, {"private-repo": 5 * HOUR}, at(14), default_window_s=HOUR) == []
    late = track_inbox_sla(
        INBOX, {"private-repo": 5 * HOUR}, at(14) + timedelta(seconds=1), default_window_s=HOUR
    )
    assert [(b.entry_id, b.overdue_seconds) for b in late] == [("REQ-1", 1)]


def test_reply_after_now_does_not_count_yet():
    breaches = track_inbox_sla(INBOX, {"private-repo": 10 * HOUR, "public-repo": HOUR}, at(11, 30))
    assert [(b.entry_id, b.overdue_seconds) for b in breaches] == [("REQ-2", 30 * 60)]


def test_requests_after_now_are_ignored():
    assert track_inbox_sla(INBOX, {}, at(8), default_window_s=60) == []


def test_default_window_covers_unconfigured_lanes():
    breaches = track_inbox_sla(INBOX, {"public-repo": HOUR}, at(23), default_window_s=2 * HOUR)
    assert [b.entry_id for b in breaches] == ["REQ-1"]
    assert breaches[0].deadline == at(11)


def test_missing_window_without_default_raises():
    with pytest.raises(ValueError, match="no response window configured for lane 'private-repo'"):
        track_inbox_sla(INBOX, {"public-repo": HOUR}, at(23))


def test_window_lane_keys_are_case_insensitive():
    breaches = track_inbox_sla(INBOX, {"Private-Repo": HOUR, "PUBLIC-REPO": HOUR}, at(23))
    assert [b.entry_id for b in breaches] == ["REQ-1"]


def test_breaches_sorted_by_deadline_then_id_and_now_normalised_to_utc():
    text = "\n".join(
        [
            header("2026-12-20T09:00:00Z", id="B"),
            header("2026-12-20T09:00:00Z", id="A"),
            header(
                "2026-12-20T08:00:00Z",
                **{"from": "private-repo", "to": "public-repo", "id": "C"},
            ),
        ]
    )
    now = datetime(2026, 12, 21, 2, 0, tzinfo=timezone(timedelta(hours=2)))
    breaches = track_inbox_sla(text, {"private-repo": HOUR, "public-repo": 2 * HOUR}, now)
    assert [b.entry_id for b in breaches] == ["A", "B", "C"]
    assert breaches[0].overdue_seconds == 14 * HOUR


def test_result_is_deterministic_across_entry_order():
    entries = parse_inbox(INBOX)
    windows = {"private-repo": HOUR, "public-repo": HOUR}
    assert find_sla_breaches(entries, windows, at(23)) == find_sla_breaches(
        list(reversed(entries)), windows, at(23)
    )


@pytest.mark.parametrize(
    ("windows", "default", "error"),
    [
        ({"private-repo": 0}, None, ValueError),
        ({"private-repo": -5}, None, ValueError),
        ({"private-repo": 1.5}, None, TypeError),
        ({"private-repo": True}, None, TypeError),
        ({"private-repo": "60"}, None, TypeError),
        ({}, 0, ValueError),
        ([("private-repo", 60)], None, TypeError),
    ],
)
def test_invalid_windows_are_rejected(windows, default, error):
    with pytest.raises(error):
        find_sla_breaches(parse_inbox(INBOX), windows, at(23), default)


def test_invalid_now_is_rejected():
    entries = parse_inbox(INBOX)
    with pytest.raises(ValueError, match="timezone-aware"):
        find_sla_breaches(entries, {}, datetime(2026, 12, 20, 12), 60)
    with pytest.raises(TypeError):
        find_sla_breaches(entries, {}, "2026-12-20T12:00:00Z", 60)  # type: ignore[arg-type]


def test_non_entry_items_are_rejected():
    with pytest.raises(TypeError, match="InboxEntry"):
        find_sla_breaches([{"id": "REQ-1"}], {}, at(12), 60)  # type: ignore[list-item]


# --- report rendering --------------------------------------------------------


def test_render_breach_report_table_and_signature():
    breaches = track_inbox_sla(INBOX, {"private-repo": 4 * HOUR, "public-repo": HOUR}, at(14))
    report = render_breach_report(breaches, at(14))
    assert report == (
        "# Inbox SLA report (2026-12-20T14:00:00Z)\n"
        "\n"
        "| Request | From | To | Requested | Deadline | Overdue (s) |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| REQ-1 | public-repo | private-repo | 2026-12-20T09:00:00Z | "
        "2026-12-20T13:00:00Z | 3600 |\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_breach_report_empty():
    report = render_breach_report([], at(14))
    assert "All requests are answered or within their response window." in report
    assert report.endswith("-- The Ormas team\n")
