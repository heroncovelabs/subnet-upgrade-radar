import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.gateway_5xx_rolling_window_audit import (
    DEFAULT_HISTORY_WINDOW_SECONDS,
    DEFAULT_RECENT_WINDOW_SECONDS,
    HISTORY_WINDOW_SECONDS,
    RECENT_WINDOW_SECONDS,
    SERVICES_LIMIT,
    Gateway5xxAudit,
    Gateway5xxEvent,
    ServiceWindowCounts,
    WindowCounts,
    auditGateway5xxRollingWindow,
    audit_gateway_5xx_rolling_window,
    formatGateway5xxAuditMarkdown,
    main,
)

AS_OF = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


def _event(
    minutes_ago=1.0,
    status=502,
    service="gateway-a",
    route="/v1/query",
    **extra,
):
    """Build a gateway 5xx event a number of minutes before ``AS_OF``."""
    record = {
        "occurred_at": AS_OF - timedelta(minutes=minutes_ago),
        "status": status,
        "service": service,
        "route": route,
    }
    if service is None:
        del record["service"]
    if route is None:
        del record["route"]
    record.update(extra)
    return record


def _audit(events, **kwargs):
    return auditGateway5xxRollingWindow(events, AS_OF, **kwargs)


def _services(audit):
    return [(row.service, row.recent_events, row.history_events) for row in audit.services]


# ---------------------------------------------------------------------------
# Window constants and defaults
# ---------------------------------------------------------------------------


def test_window_constants_match_the_requested_windows():
    assert RECENT_WINDOW_SECONDS == 15 * 60
    assert HISTORY_WINDOW_SECONDS == 24 * 60 * 60
    assert DEFAULT_RECENT_WINDOW_SECONDS == 15 * 60
    assert DEFAULT_HISTORY_WINDOW_SECONDS == 24 * 60 * 60
    assert SERVICES_LIMIT == 1000


def test_snake_case_alias_is_the_same_auditor():
    assert audit_gateway_5xx_rolling_window is auditGateway5xxRollingWindow


# ---------------------------------------------------------------------------
# Happy paths and half-open window boundaries
# ---------------------------------------------------------------------------


def test_event_inside_the_recent_window_is_active_and_historical():
    audit = _audit([_event(minutes_ago=1)])
    assert audit.recent_open is True
    assert audit.has_recent_failures is True
    assert audit.recent.errors == 1
    assert audit.recent.events == 1
    assert audit.history.errors == 1
    assert audit.history.events == 1
    assert audit.active_events == 1
    assert audit.historical_events == 1
    assert audit.aging_events == 0
    assert audit.expired_events == 0
    assert audit.valid_events == 1
    assert audit.duplicates == 0
    assert audit.invalid_items == ()
    assert audit.invalid_reasons == ()
    assert audit.ignored_statuses == ()
    assert audit.errored is False
    assert audit.recent.empty is False
    assert audit.history.empty is False
    assert audit.recent.first_occurred_at == AS_OF - timedelta(minutes=1)
    assert audit.recent.last_occurred_at == AS_OF - timedelta(minutes=1)
    assert audit.recent.first_seen == "2026-12-21T11:59:00Z"
    assert audit.recent.last_seen == "2026-12-21T11:59:00Z"
    assert audit.history.first_seen == "2026-12-21T11:59:00Z"
    assert audit.history.last_seen == "2026-12-21T11:59:00Z"
    assert audit.as_of_iso == "2026-12-21T12:00:00Z"


def test_event_at_the_reference_time_counts():
    audit = _audit([_event(minutes_ago=0)])
    assert audit.recent.errors == 1
    assert audit.history.errors == 1
    assert audit.recent.last_seen == "2026-12-21T12:00:00Z"


def test_event_exactly_fifteen_minutes_old_has_left_the_recent_window():
    audit = _audit([_event(minutes_ago=15)])
    assert audit.recent_open is False
    assert audit.recent.errors == 0
    assert audit.recent.events == 0
    assert audit.recent.empty is True
    assert audit.recent.first_seen is None
    assert audit.recent.last_seen is None
    assert audit.history.errors == 1
    assert audit.history.events == 1
    assert audit.aging_events == 1
    assert audit.valid_events == 1


def test_event_one_second_inside_the_recent_window_is_active():
    event = _event(minutes_ago=15) | {
        "occurred_at": AS_OF - timedelta(seconds=RECENT_WINDOW_SECONDS - 1)
    }
    audit = _audit([event])
    assert audit.recent_open is True
    assert audit.recent.errors == 1
    assert audit.aging_events == 0


def test_event_one_second_inside_the_history_window_is_still_history():
    event = _event(minutes_ago=24 * 60) | {
        "occurred_at": AS_OF - timedelta(seconds=HISTORY_WINDOW_SECONDS - 1)
    }
    audit = _audit([event])
    assert audit.recent.errors == 0
    assert audit.history.errors == 1
    assert audit.history.events == 1
    assert audit.aging_events == 1
    assert audit.expired_events == 0
    assert audit.valid_events == 1
    assert audit.history.first_seen == "2026-12-20T12:00:01Z"


def test_event_exactly_twenty_four_hours_old_has_left_the_history_window():
    audit = _audit([_event(minutes_ago=24 * 60)])
    assert audit.recent.errors == 0
    assert audit.history.errors == 0
    assert audit.history.events == 0
    assert audit.history.empty is True
    assert audit.expired_events == 1
    assert audit.valid_events == 1
    assert audit.events == ()
    assert audit.services == ()
    assert audit.status_counts == {}


def test_event_older_than_the_history_window_is_expired():
    audit = _audit([_event(minutes_ago=24 * 60 + 1)])
    assert audit.recent.errors == 0
    assert audit.history.errors == 0
    assert audit.history.events == 0
    assert audit.history.empty is True
    assert audit.expired_events == 1
    assert audit.valid_events == 1
    assert audit.events == ()
    assert audit.services == ()
    assert audit.status_counts == {}


def test_recent_and_aging_events_are_separated_but_both_in_history():
    events = [
        _event(minutes_ago=5),
        _event(minutes_ago=30),
        _event(minutes_ago=23 * 60),
        _event(minutes_ago=30 * 60),
    ]
    audit = _audit(events)
    assert audit.recent.errors == 1
    assert audit.recent.events == 1
    assert audit.history.errors == 3
    assert audit.history.events == 3
    assert audit.aging_events == 2
    assert audit.expired_events == 1
    assert audit.valid_events == 4
    assert audit.recent_open is True
    assert audit.history.first_seen == "2026-12-20T13:00:00Z"
    assert audit.history.last_seen == "2026-12-21T11:55:00Z"
    assert audit.recent.first_seen == "2026-12-21T11:55:00Z"


def test_all_accepted_events_are_ordered_by_timestamp():
    events = [
        _event(minutes_ago=120),
        _event(minutes_ago=2),
        _event(minutes_ago=20),
    ]
    audit = _audit(events)
    assert [e.occurred_at for e in audit.events] == sorted(
        e.occurred_at for e in audit.events
    )
    stamps = [e.occurred_at.strftime("%H:%M") for e in audit.events]
    assert stamps == ["10:00", "11:40", "11:58"]


def test_events_with_equal_timestamps_are_ordered_by_service_route_status_id():
    same_time = AS_OF - timedelta(minutes=3)
    events = [
        {"occurred_at": same_time, "status": 503, "service": "b", "route": "/x"},
        {"occurred_at": same_time, "status": 502, "service": "b", "route": "/x"},
        {"occurred_at": same_time, "status": 502, "service": "a", "route": "/z"},
        {"occurred_at": same_time, "status": 502, "service": "a", "route": "/y"},
        {"occurred_at": same_time, "status": 502, "service": "a", "route": "/y", "event_id": "e2"},
        {"occurred_at": same_time, "status": 502, "service": "a", "route": "/y", "event_id": "e1"},
    ]
    audit = _audit(events)
    order = [
        (e.service, e.route, e.status, e.event_id) for e in audit.events
    ]
    assert order == [
        ("a", "/y", 502, None),
        ("a", "/y", 502, "e1"),
        ("a", "/y", 502, "e2"),
        ("a", "/z", 502, None),
        ("b", "/x", 502, None),
        ("b", "/x", 503, None),
    ]


def test_empty_and_none_inputs_yield_an_empty_audit():
    for value in ([], (), None, iter([])):
        audit = _audit(value)
        assert audit.recent.errors == 0
        assert audit.history.errors == 0
        assert audit.recent_open is False
        assert audit.aging_events == 0
        assert audit.expired_events == 0
        assert audit.valid_events == 0
        assert audit.events == ()
        assert audit.services == ()
        assert audit.services_omitted == 0
        assert audit.status_counts == {}
        assert audit.errored is False
        assert audit.invalid_items == ()
        assert audit.ignored_statuses == ()


def test_generator_input_is_accepted():
    events = (_event(minutes_ago=float(i + 1)) for i in range(4))
    audit = _audit(events)
    assert audit.recent.errors == 4
    assert audit.history.errors == 4
    assert audit.recent_open is True


def test_audit_is_deterministic_and_does_not_mutate_the_input():
    events = [
        _event(minutes_ago=3, event_id="a"),
        _event(minutes_ago=40, event_id="b"),
        _event(minutes_ago=400, status=504, service="gateway-b"),
    ]
    before = [dict(item) for item in events]
    first = _audit(events)
    second = _audit(events)
    assert first == second
    assert first.to_json() == second.to_json()
    assert events == before


def test_any_ordering_of_a_clean_stream_gives_the_same_audit():
    events = [
        _event(minutes_ago=2, status=502, service="gateway-a", event_id="a"),
        _event(minutes_ago=7, status=503, service="gateway-b", event_id="b"),
        _event(minutes_ago=20, status=500, service="gateway-a", event_id="c"),
        _event(minutes_ago=21, status=504, service="gateway-c", event_id="d"),
        _event(minutes_ago=23 * 60, status=502, service="gateway-b", event_id="e"),
    ]
    expected = _audit(events)
    for rotation in range(1, len(events)):
        rotated = events[rotation:] + events[:rotation]
        assert _audit(rotated) == expected
        assert _audit(rotated).to_json() == expected.to_json()
        assert _audit(list(reversed(rotated))) == expected


def test_repeated_event_in_the_history_window_wins_over_an_expired_copy():
    events = [
        _event(minutes_ago=24 * 60 + 30, event_id="copy"),
        _event(minutes_ago=30, event_id="copy"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 1
    assert audit.valid_events == 1
    assert audit.expired_events == 0
    assert audit.history.errors == 1
    assert audit.aging_events == 1
    assert len(audit.events) == 1


def test_repeated_event_outside_the_history_window_keeps_the_first_copy():
    events = [
        _event(minutes_ago=24 * 60 + 30, event_id="copy"),
        _event(minutes_ago=24 * 60 + 40, event_id="copy"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 1
    assert audit.valid_events == 1
    assert audit.expired_events == 1
    assert audit.history.errors == 0


def test_positions_reported_for_ignored_and_invalid_items():
    events = [
        _event(minutes_ago=1, status=404),
        _event(minutes_ago=1, event_id="ok"),
        "bad",
        _event(minutes_ago=2, status=200),
    ]
    audit = _audit(events)
    assert audit.ignored_statuses == (0, 3)
    assert audit.invalid_items == (2,)
    assert audit.invalid_reasons == ("expected a mapping or event object",)
    assert audit.valid_events == 1


def test_service_breakdown_sums_match_the_window_error_totals():
    events = [
        _event(minutes_ago=1, service="gateway-a", count=2, event_id="a1"),
        _event(minutes_ago=5, service="gateway-b", count=3, event_id="b1"),
        _event(minutes_ago=30, service="gateway-a", count=4, event_id="a2"),
        _event(minutes_ago=40, service=None, count=1, event_id="u1"),
    ]
    audit = _audit(events)
    assert sum(row.recent_events for row in audit.services) == audit.recent.errors == 5
    assert sum(row.history_events for row in audit.services) == audit.history.errors == 10
    assert [(r.service, r.recent_events, r.history_events) for r in audit.services] == [
        ("gateway-a", 2, 6),
        ("gateway-b", 3, 3),
        ("(unspecified)", 0, 1),
    ]


# ---------------------------------------------------------------------------
# Timestamp forms
# ---------------------------------------------------------------------------


def test_iso_string_timestamps_with_z_and_offsets_are_accepted():
    events = [
        {"occurred_at": "2026-12-21T11:59:00Z", "status": 502},
        {"occurred_at": "2026-12-21T11:50:00+00:00", "status": 503},
        {"occurred_at": "2026-12-21T13:30:00+02:00", "status": 504},
        {"occurred_at": "2026-12-21T13:48:00+02:00", "status": 501},
        {"occurred_at": " 2026-12-21T12:00:00z ", "status": 500},
    ]
    audit = _audit(events)
    assert audit.invalid_items == ()
    assert audit.recent.errors == 4
    assert audit.history.errors == 5
    assert audit.aging_events == 1


def test_naive_datetimes_are_treated_as_utc():
    naive = AS_OF.replace(tzinfo=None) - timedelta(minutes=2)
    audit = _audit([{"occurred_at": naive, "status": 502}])
    assert audit.invalid_items == ()
    assert audit.recent.errors == 1
    assert audit.recent.first_seen == "2026-12-21T11:58:00Z"


def test_epoch_timestamps_are_accepted_for_events():
    moment = AS_OF - timedelta(minutes=4)
    audit = _audit(
        [
            {"occurred_at": int(moment.timestamp()), "status": 502},
            {"occurred_at": moment.timestamp(), "status": 503},
        ]
    )
    assert audit.invalid_items == ()
    assert audit.recent.errors == 2
    assert audit.recent.events == 2


def test_as_of_accepts_aware_naive_iso_and_epoch_forms():
    expected = _audit([_event(minutes_ago=1)])
    naive_as_of = AS_OF.replace(tzinfo=None)
    epoch_as_of = AS_OF.timestamp()
    assert auditGateway5xxRollingWindow([_event(minutes_ago=1)], naive_as_of) == expected
    assert (
        auditGateway5xxRollingWindow(
            [_event(minutes_ago=1)], "2026-12-21T12:00:00Z"
        )
        == expected
    )
    assert (
        auditGateway5xxRollingWindow(
            [_event(minutes_ago=1)], "2026-12-21T14:00:00+02:00"
        )
        == expected
    )
    assert auditGateway5xxRollingWindow([_event(minutes_ago=1)], epoch_as_of) == expected
    assert auditGateway5xxRollingWindow([_event(minutes_ago=1)], int(epoch_as_of)) == expected


def test_as_of_is_normalized_to_utc():
    offset_as_of = datetime(2026, 12, 21, 14, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    audit = auditGateway5xxRollingWindow([], offset_as_of)
    assert audit.as_of == AS_OF
    assert audit.as_of.tzinfo == timezone.utc
    assert audit.as_of_iso == "2026-12-21T12:00:00Z"


# ---------------------------------------------------------------------------
# Event fields: status, service, route, count, event_id
# ---------------------------------------------------------------------------


def test_status_boundaries_of_the_5xx_range_count():
    events = [
        _event(minutes_ago=1, status=500, event_id="min"),
        _event(minutes_ago=1, status=599, event_id="max"),
    ]
    audit = _audit(events)
    assert audit.valid_events == 2
    assert audit.recent.errors == 2
    assert audit.status_counts == {500: 1, 599: 1}


def test_status_outside_5xx_is_ignored_and_never_counted():
    events = [
        _event(minutes_ago=1, status=200),
        _event(minutes_ago=1, status=404),
        _event(minutes_ago=1, status=429),
        _event(minutes_ago=1, status=499),
        _event(minutes_ago=1, status=600),
        _event(minutes_ago=1, status=502, event_id="real"),
    ]
    audit = _audit(events)
    assert audit.ignored_statuses == (0, 1, 2, 3, 4)
    assert audit.valid_events == 1
    assert audit.recent.errors == 1
    assert audit.history.errors == 1
    assert audit.invalid_items == ()
    assert audit.errored is False
    assert audit.status_counts == {502: 1}
    assert audit.expired_events == 0
    assert audit.duplicates == 0


@pytest.mark.parametrize("status", [None, "502", 502.0, True, False, [], {}])
def test_non_integer_status_makes_the_item_invalid(status):
    item = _event(minutes_ago=1)
    if status is None:
        del item["status"]
    else:
        item["status"] = status
    audit = _audit([item])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("status is not an HTTP status integer",)
    assert audit.recent.errors == 0
    assert audit.ignored_statuses == ()
    assert audit.errored is True


def test_status_code_alias_is_accepted():
    audit = _audit([{"occurred_at": AS_OF, "status_code": 503}])
    assert audit.invalid_items == ()
    assert audit.recent.errors == 1
    assert audit.events[0].status == 503


def test_event_count_weights_the_error_totals_but_not_the_event_count():
    events = [
        _event(minutes_ago=2, count=3, event_id="a"),
        _event(minutes_ago=20, count=5, event_id="b"),
        _event(minutes_ago=24 * 60 + 5, count=7, event_id="c"),
    ]
    audit = _audit(events)
    assert audit.recent.errors == 3
    assert audit.recent.events == 1
    assert audit.history.errors == 8
    assert audit.history.events == 2
    assert audit.aging_events == 5
    assert audit.valid_events == 3
    assert audit.expired_events == 1
    assert audit.status_counts == {502: 8}
    assert [(row.service, row.recent_events, row.history_events) for row in audit.services] == [
        ("gateway-a", 3, 8)
    ]


def test_weight_alias_is_accepted_for_count():
    audit = _audit([_event(minutes_ago=1, weight=4, event_id="w")])
    assert audit.recent.errors == 4
    assert audit.recent.events == 1
    assert audit.events[0].count == 4


@pytest.mark.parametrize("count", [0, -1, 1.5, "2", True, [], 2.0])
def test_count_must_be_a_positive_integer(count):
    audit = _audit([_event(minutes_ago=1, count=count, event_id="c")])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("count must be a positive integer",)
    assert audit.recent.errors == 0
    assert audit.valid_events == 0
    assert audit.errored is True


def test_default_count_is_one():
    audit = _audit([_event(minutes_ago=1)])
    assert audit.events[0].count == 1
    assert audit.recent.errors == 1


def test_missing_or_blank_service_groups_under_unspecified():
    events = [
        _event(minutes_ago=1, service=None, event_id="a"),
        _event(minutes_ago=2, service="   ", event_id="b"),
        _event(minutes_ago=3, service=42, event_id="c"),
        _event(minutes_ago=4, service="gateway-a", event_id="d"),
    ]
    audit = _audit(events)
    assert audit.invalid_items == ()
    assert _services(audit) == [("(unspecified)", 3, 3), ("gateway-a", 1, 1)]
    assert audit.events[0].service == "gateway-a"
    assert audit.events[1].service is None
    assert audit.events[2].service is None
    assert audit.events[3].service is None


def test_service_and_route_are_trimmed():
    audit = _audit(
        [_event(minutes_ago=1, service="  gateway-a  ", route=" /v1/query ")]
    )
    assert audit.events[0].service == "gateway-a"
    assert audit.events[0].route == "/v1/query"


def test_event_without_service_route_or_id_serializes_none_fields():
    audit = _audit([{"occurred_at": AS_OF, "status": 502}])
    assert audit.events[0].to_dict() == {
        "occurred_at": "2026-12-21T12:00:00Z",
        "status": 502,
        "service": None,
        "route": None,
        "count": 1,
        "event_id": None,
    }


def test_event_object_attributes_are_accepted():
    @dataclass
    class Row:
        occurred_at: datetime
        status: int
        service: str = "gateway-a"

    audit = _audit([Row(occurred_at=AS_OF - timedelta(minutes=2), status=503)])
    assert audit.invalid_items == ()
    assert audit.recent.errors == 1
    assert _services(audit) == [("gateway-a", 1, 1)]


# ---------------------------------------------------------------------------
# Invalid items
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "item",
    [
        "502 at 2026-12-21T11:59:00Z",
        b"502",
        None,
        42,
        [],
        ("2026-12-21T12:00:00Z", 502),
        object(),
    ],
)
def test_item_that_is_not_a_mapping_or_event_object_is_invalid(item):
    audit = _audit([item])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("expected a mapping or event object",)
    assert audit.errored is True
    assert audit.valid_events == 0
    assert audit.ignored_statuses == ()


def test_missing_timestamp_is_invalid():
    audit = _audit([{"status": 502}])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("missing occurred_at",)
    assert audit.recent.errors == 0


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "yesterday",
        "2026-13-01T00:00:00Z",
        10**30,
        -5,
        float("nan"),
        float("inf"),
        [],
        1.5e18,
    ],
)
def test_unparseable_timestamp_is_invalid(value):
    audit = _audit([{"occurred_at": value, "status": 502}])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("unparseable occurred_at",)
    assert audit.recent.errors == 0
    assert audit.history.errors == 0
    assert audit.errored is True


def test_timestamp_in_the_future_is_invalid_for_both_windows():
    audit = _audit([_event(minutes_ago=-1)])
    assert audit.invalid_items == (0,)
    assert audit.invalid_reasons == ("occurred_at is in the future",)
    assert audit.recent.errors == 0
    assert audit.history.errors == 0
    assert audit.expired_events == 0
    assert audit.valid_events == 0


def test_invalid_items_are_reported_by_position_alongside_valid_ones():
    events = [
        _event(minutes_ago=1, event_id="ok-1"),
        "not an event",
        _event(minutes_ago=2, event_id="ok-2"),
        {"status": 503},
        _event(minutes_ago=3, event_id="ok-3"),
    ]
    audit = _audit(events)
    assert audit.invalid_items == (1, 3)
    assert audit.invalid_reasons == (
        "expected a mapping or event object",
        "missing occurred_at",
    )
    assert audit.valid_events == 3
    assert audit.recent.errors == 3
    assert audit.errored is True


def test_invalid_reasons_are_fixed_wording_and_never_echo_input_text():
    secrets = "credential-token-should-not-appear"
    events = [
        {"occurred_at": secrets, "status": 502},
        {"occurred_at": secrets, "status": "not-a-status"},
        {"occurred_at": AS_OF, "status": 502, "count": secrets},
        secrets,
    ]
    audit = _audit(events)
    assert audit.invalid_items == (0, 1, 2, 3)
    assert audit.invalid_reasons == (
        "unparseable occurred_at",
        "unparseable occurred_at",
        "count must be a positive integer",
        "expected a mapping or event object",
    )
    rendered = audit.to_json() + formatGateway5xxAuditMarkdown(audit)
    assert secrets not in rendered


# ---------------------------------------------------------------------------
# De-duplication
# ---------------------------------------------------------------------------


def test_same_event_id_is_counted_once():
    events = [
        _event(minutes_ago=1, event_id="dup"),
        _event(minutes_ago=1, event_id="dup"),
        _event(minutes_ago=1, event_id="unique"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 1
    assert audit.recent.errors == 2
    assert audit.recent.events == 2
    assert audit.valid_events == 2


def test_same_event_id_is_dropped_even_when_the_copy_sits_in_another_window():
    events = [
        _event(minutes_ago=1, event_id="copy"),
        _event(minutes_ago=30, event_id="copy"),
        _event(minutes_ago=24 * 60 + 5, event_id="copy"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 2
    assert audit.valid_events == 1
    assert audit.recent.errors == 1
    assert audit.history.errors == 1


def test_content_equal_events_without_an_id_are_counted_once():
    events = [
        _event(minutes_ago=5, status=502, service="gateway-a", route="/v1/query"),
        _event(minutes_ago=5, status=502, service="gateway-a", route="/v1/query"),
        _event(minutes_ago=5, status=502, service="gateway-a", route="/v1/other"),
        _event(minutes_ago=5, status=503, service="gateway-a", route="/v1/query"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 1
    assert audit.recent.errors == 3
    assert audit.recent.events == 3


def test_content_identity_includes_the_count():
    events = [
        _event(minutes_ago=5, count=1),
        _event(minutes_ago=5, count=2),
    ]
    audit = _audit(events)
    assert audit.duplicates == 0
    assert audit.recent.errors == 3
    assert audit.recent.events == 2


def test_different_event_ids_keep_otherwise_identical_events():
    events = [
        _event(minutes_ago=5, event_id="a"),
        _event(minutes_ago=5, event_id="b"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 0
    assert audit.recent.events == 2


def test_expired_duplicates_are_skipped_too():
    events = [
        _event(minutes_ago=24 * 60 + 10, event_id="old"),
        _event(minutes_ago=24 * 60 + 10, event_id="old"),
    ]
    audit = _audit(events)
    assert audit.duplicates == 1
    assert audit.expired_events == 1
    assert audit.valid_events == 1


# ---------------------------------------------------------------------------
# Service breakdown and status counts
# ---------------------------------------------------------------------------


def test_service_breakdown_counts_recent_and_history_per_service():
    events = [
        _event(minutes_ago=2, service="gateway-a", event_id="a1"),
        _event(minutes_ago=3, service="gateway-a", event_id="a2"),
        _event(minutes_ago=60, service="gateway-a", event_id="a3"),
        _event(minutes_ago=90, service="gateway-b", event_id="b1"),
        _event(minutes_ago=10, service="gateway-c", event_id="c1"),
    ]
    audit = _audit(events)
    assert _services(audit) == [
        ("gateway-a", 2, 3),
        ("gateway-c", 1, 1),
        ("gateway-b", 0, 1),
    ]
    assert audit.services[0].first_seen == "2026-12-21T11:00:00Z"
    assert audit.services[0].last_seen == "2026-12-21T11:58:00Z"
    assert audit.services[2].first_seen == "2026-12-21T10:30:00Z"
    assert audit.services_omitted == 0
    for row in audit.services:
        assert isinstance(row, ServiceWindowCounts)
        assert row.recent_events <= row.history_events


def test_service_breakdown_orders_by_history_then_recent_then_name():
    events = [
        _event(minutes_ago=30, service="b", event_id="b-1"),
        _event(minutes_ago=30, service="a", event_id="a-1"),
        _event(minutes_ago=1, service="c", event_id="c-1"),
        _event(minutes_ago=30, service="d", event_id="d-1"),
        _event(minutes_ago=31, service="d", event_id="d-2"),
    ]
    audit = _audit(events)
    assert _services(audit) == [
        ("d", 0, 2),
        ("c", 1, 1),
        ("a", 0, 1),
        ("b", 0, 1),
    ]


def test_services_limit_caps_the_breakdown_and_reports_omitted():
    events = [
        _event(minutes_ago=1, service=f"gateway-{i}", event_id=f"e{i}")
        for i in range(5)
    ]
    audit = _audit(events, services_limit=2)
    assert [row.service for row in audit.services] == ["gateway-0", "gateway-1"]
    assert audit.services_omitted == 3
    assert audit.recent.errors == 5
    assert audit.recent.events == 5

    everything = _audit(events, services_limit=0)
    assert everything.services == ()
    assert everything.services_omitted == 5


def test_expired_events_do_not_appear_in_the_service_breakdown():
    audit = _audit([_event(minutes_ago=24 * 60 + 100, service="gateway-old")])
    assert audit.services == ()
    assert audit.services_omitted == 0
    assert audit.expired_events == 1


def test_status_counts_cover_the_history_window_only():
    events = [
        _event(minutes_ago=1, status=500, event_id="r"),
        _event(minutes_ago=30, status=502, count=2, event_id="h"),
        _event(minutes_ago=40, status=503, event_id="h2"),
        _event(minutes_ago=50, status=503, event_id="h3"),
        _event(minutes_ago=24 * 60 + 60, status=504, event_id="x"),
    ]
    audit = _audit(events)
    assert audit.status_counts == {500: 1, 502: 2, 503: 2}


# ---------------------------------------------------------------------------
# Window configuration
# ---------------------------------------------------------------------------


def test_custom_recent_window_before_default_boundary_is_active():
    audit = _audit(
        [_event(minutes_ago=20), _event(minutes_ago=5)],
        recent_window_seconds=30 * 60,
    )
    assert audit.recent.errors == 2
    assert audit.aging_events == 0
    assert audit.recent_window_seconds == 1800.0


def test_recent_window_at_least_as_wide_as_history_treats_all_history_as_active():
    events = [
        _event(minutes_ago=12 * 60),
        _event(minutes_ago=23 * 60),
        _event(minutes_ago=25 * 60),
    ]
    audit = _audit(
        events,
        recent_window_seconds=HISTORY_WINDOW_SECONDS,
        history_window_seconds=HISTORY_WINDOW_SECONDS,
    )
    assert audit.history.errors == 2
    assert audit.recent.errors == 2
    assert audit.aging_events == 0
    assert audit.expired_events == 1


def test_custom_windows_can_exclude_the_recent_boundary():
    audit = _audit(
        [_event(minutes_ago=10)],
        recent_window_seconds=5 * 60,
        history_window_seconds=60 * 60,
    )
    assert audit.recent.errors == 0
    assert audit.history.errors == 1
    assert audit.aging_events == 1

    audit = _audit(
        [_event(minutes_ago=10)],
        recent_window_seconds=5 * 60,
        history_window_seconds=10 * 60,
    )
    assert audit.history.errors == 0
    assert audit.expired_events == 1


def test_float_window_widths_are_supported():
    audit = _audit(
        [_event(minutes_ago=1)],
        recent_window_seconds=90.5,
        history_window_seconds=3600.25,
    )
    assert audit.recent_window_seconds == 90.5
    assert audit.history_window_seconds == 3600.25
    assert audit.recent.errors == 1


@pytest.mark.parametrize("width", [0, -1, -0.5, float("nan"), float("inf"), float("-inf")])
def test_non_positive_or_non_finite_window_width_is_rejected(width):
    with pytest.raises(ValueError):
        _audit([], recent_window_seconds=width)
    with pytest.raises(ValueError):
        _audit([], history_window_seconds=width)


@pytest.mark.parametrize("width", [None, "900", True, []])
def test_non_numeric_window_width_is_rejected(width):
    with pytest.raises(TypeError):
        _audit([], recent_window_seconds=width)
    with pytest.raises(TypeError):
        _audit([], history_window_seconds=width)


@pytest.mark.parametrize("limit", [-1, -100])
def test_negative_services_limit_is_rejected(limit):
    with pytest.raises(ValueError):
        _audit([], services_limit=limit)


@pytest.mark.parametrize("limit", [None, 1.5, "2", True, False])
def test_non_integer_services_limit_is_rejected(limit):
    with pytest.raises(TypeError):
        _audit([], services_limit=limit)


# ---------------------------------------------------------------------------
# Invalid top-level arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "events",
    [
        "2026-12-21T12:00:00Z",
        b"[]",
        bytearray(b"[]"),
        {"occurred_at": "2026-12-21T12:00:00Z", "status": 502},
        42,
        3.5,
        object(),
    ],
)
def test_events_that_are_not_an_iterable_of_events_raise_type_error(events):
    with pytest.raises(TypeError):
        auditGateway5xxRollingWindow(events, AS_OF)


@pytest.mark.parametrize("as_of", [None, True, [], {}, object()])
def test_as_of_of_the_wrong_type_raises_type_error(as_of):
    with pytest.raises(TypeError):
        auditGateway5xxRollingWindow([], as_of)


@pytest.mark.parametrize(
    "as_of",
    ["", "   ", "not a timestamp", "2026-13-40T00:00:00Z", -1, 10**30, float("nan"), float("inf")],
)
def test_unparseable_as_of_raises_value_error(as_of):
    with pytest.raises(ValueError):
        auditGateway5xxRollingWindow([], as_of)


def test_missing_as_of_is_a_type_error():
    with pytest.raises(TypeError):
        auditGateway5xxRollingWindow([])


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_to_dict_exact_shape_for_a_small_stream():
    audit = _audit(
        [
            _event(minutes_ago=5, status=502, service="gateway-a", route="/v1/query", event_id="e1"),
            _event(minutes_ago=30, status=503, service="gateway-b", route="/v1/query", count=2, event_id="e2"),
            _event(minutes_ago=24 * 60 + 30, status=504, event_id="e3"),
        ]
    )
    assert audit.to_dict() == {
        "as_of": "2026-12-21T12:00:00Z",
        "recent_window_seconds": 900.0,
        "history_window_seconds": 86400.0,
        "recent": {
            "window_seconds": 900.0,
            "window": "recent",
            "events": 1,
            "errors": 1,
            "first_seen": "2026-12-21T11:55:00Z",
            "last_seen": "2026-12-21T11:55:00Z",
        },
        "history": {
            "window_seconds": 86400.0,
            "window": "history",
            "events": 2,
            "errors": 3,
            "first_seen": "2026-12-21T11:30:00Z",
            "last_seen": "2026-12-21T11:55:00Z",
        },
        "recent_open": True,
        "aging_events": 2,
        "valid_events": 3,
        "expired_events": 1,
        "duplicates": 0,
        "services": [
            {
                "service": "gateway-b",
                "recent_events": 0,
                "history_events": 2,
                "first_seen": "2026-12-21T11:30:00Z",
                "last_seen": "2026-12-21T11:30:00Z",
            },
            {
                "service": "gateway-a",
                "recent_events": 1,
                "history_events": 1,
                "first_seen": "2026-12-21T11:55:00Z",
                "last_seen": "2026-12-21T11:55:00Z",
            },
        ],
        "services_omitted": 0,
        "events": [
            {
                "occurred_at": "2026-12-21T11:30:00Z",
                "status": 503,
                "service": "gateway-b",
                "route": "/v1/query",
                "count": 2,
                "event_id": "e2",
            },
            {
                "occurred_at": "2026-12-21T11:55:00Z",
                "status": 502,
                "service": "gateway-a",
                "route": "/v1/query",
                "count": 1,
                "event_id": "e1",
            },
        ],
        "status_counts": {"502": 1, "503": 2},
        "invalid_items": [],
        "invalid_reasons": [],
        "ignored_statuses": [],
        "errored": False,
    }


def test_to_json_is_canonical_and_round_trips():
    audit = _audit([_event(minutes_ago=1, event_id="a"), _event(minutes_ago=30, event_id="b")])
    text = audit.to_json()
    assert text == json.dumps(audit.to_dict(), sort_keys=True, separators=(",", ":"))
    assert '"as_of":"2026-12-21T12:00:00Z"' in text
    assert json.loads(text) == audit.to_dict()


def test_to_dict_bounds_long_lists_while_counts_stay_complete():
    events = [
        _event(minutes_ago=float(i + 1) / 60.0, service=f"gateway-{i:04d}", event_id=f"e{i}")
        for i in range(150)
    ]
    events += [f"bad-{i}" for i in range(150)]
    audit = _audit(events)
    assert audit.recent.errors == 150
    assert audit.recent.events == 150
    assert len(audit.invalid_items) == 150
    assert len(audit.services) == 150
    payload = audit.to_dict()
    assert len(payload["events"]) == 100
    assert len(payload["services"]) == 100
    assert len(payload["invalid_items"]) == 100
    assert len(payload["invalid_reasons"]) == 100
    assert payload["valid_events"] == 150
    assert payload["recent"]["errors"] == 150
    assert payload["errored"] is True


def test_to_dict_keeps_the_most_recent_hundred_events():
    events = [
        _event(minutes_ago=(150 - i) / 60.0, service=f"gateway-{i:04d}", event_id=f"e{i}")
        for i in range(150)
    ]
    payload = _audit(events).to_dict()
    ids = [entry["event_id"] for entry in payload["events"]]
    assert len(ids) == 100
    assert ids[0] == "e50"
    assert ids[-1] == "e149"


def test_window_counts_and_event_to_dict_shapes():
    assert WindowCounts(window_seconds=900.0, window="recent").to_dict() == {
        "window_seconds": 900.0,
        "window": "recent",
        "events": 0,
        "errors": 0,
        "first_seen": None,
        "last_seen": None,
    }
    event = Gateway5xxEvent(
        occurred_at=AS_OF,
        status=500,
        service="gateway-a",
        route="/health",
        count=2,
        event_id="x",
    )
    assert event.to_dict() == {
        "occurred_at": "2026-12-21T12:00:00Z",
        "status": 500,
        "service": "gateway-a",
        "route": "/health",
        "count": 2,
        "event_id": "x",
    }


def test_audit_and_event_are_frozen():
    audit = _audit([_event(minutes_ago=1)])
    with pytest.raises(Exception):
        audit.recent_open = False
    with pytest.raises(Exception):
        audit.events[0].status = 500


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def test_markdown_report_for_an_open_incident():
    audit = _audit(
        [
            _event(minutes_ago=5, status=502, service="gateway-a", event_id="a"),
            _event(minutes_ago=30, status=503, service="gateway-a", event_id="b"),
            _event(minutes_ago=24 * 60 + 30, status=504, event_id="c"),
        ]
    )
    assert formatGateway5xxAuditMarkdown(audit) == (
        "# Gateway 5xx rolling-window audit\n"
        "\n"
        "Reference time: 2026-12-21T12:00:00Z\n"
        "Recent window: 15m\n"
        "History window: 24h\n"
        "\n"
        "## Recent active failures\n"
        "\n"
        "- 1 5xx error(s) in the last 15m (1 event(s)); still open.\n"
        "- First seen: 2026-12-21T11:55:00Z; last seen: 2026-12-21T11:55:00Z.\n"
        "\n"
        "## 24h history\n"
        "\n"
        "- 2 5xx error(s) across 2 event(s).\n"
        "- Aging (outside the recent window): 1 error(s).\n"
        "- Expired (older than the history window): 1 event(s).\n"
        "- Duplicates skipped: 0.\n"
        "\n"
        "## Services\n"
        "\n"
        "- gateway-a: recent=1, history=2\n"
        "\n"
        "## Status codes\n"
        "\n"
        "- 502: 1 error(s)\n"
        "- 503: 1 error(s)\n"
        "\n"
        "## Input problems\n"
        "\n"
        "- None.\n"
    )


def test_markdown_report_for_a_clear_recent_window_and_no_history():
    audit = _audit([])
    assert formatGateway5xxAuditMarkdown(audit) == (
        "# Gateway 5xx rolling-window audit\n"
        "\n"
        "Reference time: 2026-12-21T12:00:00Z\n"
        "Recent window: 15m\n"
        "History window: 24h\n"
        "\n"
        "## Recent active failures\n"
        "\n"
        "- No 5xx errors in the last 15m; the recent window is clear.\n"
        "\n"
        "## 24h history\n"
        "\n"
        "- 0 5xx error(s) across 0 event(s).\n"
        "- Aging (outside the recent window): 0 error(s).\n"
        "- Expired (older than the history window): 0 event(s).\n"
        "- Duplicates skipped: 0.\n"
        "\n"
        "## Services\n"
        "\n"
        "- None.\n"
        "\n"
        "## Status codes\n"
        "\n"
        "- None.\n"
        "\n"
        "## Input problems\n"
        "\n"
        "- None.\n"
    )


def test_markdown_report_lists_input_problems_by_position():
    audit = _audit(
        [
            _event(minutes_ago=1, event_id="ok"),
            "junk",
            {"occurred_at": AS_OF, "status": 404},
        ]
    )
    report = formatGateway5xxAuditMarkdown(audit)
    assert "- Row 1: expected a mapping or event object.\n" in report
    assert "- Non-5xx statuses ignored at row(s): 2.\n" in report


def test_markdown_report_notes_omitted_services():
    events = [_event(minutes_ago=1, service=f"gateway-{i}", event_id=str(i)) for i in range(3)]
    report = formatGateway5xxAuditMarkdown(_audit(events, services_limit=1))
    assert "- 2 more service(s) omitted.\n" in report


def test_markdown_report_requires_an_audit():
    with pytest.raises(TypeError):
        formatGateway5xxAuditMarkdown({"recent_open": True})


def test_markdown_report_uses_compact_duration_labels():
    audit = _audit([_event(minutes_ago=1)], recent_window_seconds=45, history_window_seconds=7200)
    report = formatGateway5xxAuditMarkdown(audit)
    assert "Recent window: 45s\n" in report
    assert "History window: 2h\n" in report

    audit = _audit([_event(minutes_ago=1)], recent_window_seconds=90.5, history_window_seconds=3600.25)
    report = formatGateway5xxAuditMarkdown(audit)
    assert "Recent window: 90.5s\n" in report
    assert "History window: 3600.25s\n" in report


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_main_prints_markdown_and_returns_zero(tmp_path, capsys):
    path = tmp_path / "events.json"
    path.write_text(
        json.dumps([{"occurred_at": "2026-12-21T11:59:00Z", "status": 502, "service": "gateway-a"}]),
        encoding="utf-8",
    )
    code = main([str(path), "--as-of", "2026-12-21T12:00:00Z"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("# Gateway 5xx rolling-window audit\n")
    assert "- 1 5xx error(s) in the last 15m (1 event(s)); still open.\n" in out


def test_main_json_output_is_canonical(tmp_path, capsys):
    path = tmp_path / "events.json"
    path.write_text(
        json.dumps([{"occurred_at": "2026-12-21T11:00:00Z", "status": 503}]),
        encoding="utf-8",
    )
    code = main([str(path), "--as-of", "2026-12-21T12:00:00Z", "--json"])
    out = capsys.readouterr().out.strip()
    assert code == 0
    payload = json.loads(out)
    assert payload["recent_open"] is False
    assert payload["history"]["errors"] == 1
    assert payload["aging_events"] == 1
    assert out == json.dumps(payload, sort_keys=True, separators=(",", ":"))


def test_main_returns_one_when_rows_are_invalid(tmp_path, capsys):
    path = tmp_path / "events.json"
    path.write_text(json.dumps([{"status": 502}, "bad"]), encoding="utf-8")
    code = main([str(path), "--as-of", "2026-12-21T12:00:00Z", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["invalid_items"] == [0, 1]
    assert payload["errored"] is True


def test_main_returns_two_on_unusable_input(tmp_path, capsys):
    missing = tmp_path / "missing.json"
    assert main([str(missing), "--as-of", "2026-12-21T12:00:00Z"]) == 2
    capsys.readouterr()

    not_a_list = tmp_path / "object.json"
    not_a_list.write_text(json.dumps({"occurred_at": "2026-12-21T11:59:00Z", "status": 502}), encoding="utf-8")
    assert main([str(not_a_list), "--as-of", "2026-12-21T12:00:00Z"]) == 2
    capsys.readouterr()

    good = tmp_path / "events.json"
    good.write_text("[]", encoding="utf-8")
    assert main([str(good), "--as-of", "not a time"]) == 2
    assert "error:" in capsys.readouterr().err


def test_main_reads_a_json_list_from_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(json.dumps([{"occurred_at": "2026-12-21T11:59:00Z", "status": 500}])),
    )
    code = main(["-", "--as-of", "2026-12-21T12:00:00Z", "--recent-window-seconds", "90"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Recent window: 90s\n" in out
    assert "- 1 5xx error(s) in the last 90s (1 event(s)); still open.\n" in out


def test_main_requires_as_of(tmp_path):
    path = tmp_path / "events.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([str(path)])
