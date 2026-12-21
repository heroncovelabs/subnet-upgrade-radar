import dataclasses
import json
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.autoscaler_scale_event_auditor import (
    ACTION_SCALE_DOWN,
    ACTION_SCALE_UP,
    ACTIONS,
    AUDIT_CLEAN,
    AUDIT_VIOLATION,
    DEFAULT_COOLDOWN_S,
    DEFAULT_THRASH_MIN_SWITCHES,
    DEFAULT_THRASH_WINDOW_S,
    FINDING_COOLDOWN_VIOLATION,
    FINDING_THRASH,
    MAX_SECONDS,
    ScaleAuditReport,
    ScaleEvent,
    ScaleEventAudit,
    ThrashIncident,
    auditScaleEvents,
    audit_scale_events,
    parseScaleEvent,
    parse_scale_event,
)

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _ts(seconds):
    """Return an ISO-8601 UTC timestamp ``seconds`` after BASE."""
    return (BASE + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(seconds, action="scale_up", **extra):
    """Build a well-formed raw event ``seconds`` after BASE."""
    record = {"timestamp": _ts(seconds), "action": action}
    record.update(extra)
    return record


def _codes(report):
    return [(index, code) for index, code in report.findings]


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_empty_none_and_generator_inputs_are_clean():
    for value in ([], (), None, iter([])):
        report = auditScaleEvents(value)
        assert report.compliant is True
        assert report.status == AUDIT_CLEAN
        assert report.event_count == 0
        assert report.audits == ()
        assert report.incidents == ()
        assert report.findings == ()
        assert report.violation_count == 0
        assert report.thrash_count == 0


def test_single_event_is_clean_and_has_no_gap():
    report = auditScaleEvents([_event(0)])
    assert report.compliant
    [audit] = report.audits
    assert audit.index == 0
    assert audit.gap_s is None
    assert audit.effective_cooldown_s == DEFAULT_COOLDOWN_S
    assert audit.violation is False
    assert audit.message == "Event #0 (scale_up) is the first event for its host pool."


def test_generator_input_is_accepted():
    events = (_event(i * 1000) for i in range(3))
    report = auditScaleEvents(events)
    assert report.compliant
    assert report.event_count == 3


def test_same_direction_events_spaced_by_cooldown_are_clean():
    events = [_event(0, "scale_up"), _event(300, "scale_up"), _event(600, "scale_up")]
    report = auditScaleEvents(events)
    assert report.compliant
    assert report.cooldown_violations == ()
    assert [audit.gap_s for audit in report.audits] == [None, 300, 300]
    assert [audit.effective_cooldown_s for audit in report.audits] == [300, 300, 300]


def test_equal_gap_to_effective_cooldown_is_compliant():
    report = auditScaleEvents([_event(0, "scale_up"), _event(DEFAULT_COOLDOWN_S, "scale_down")])
    assert report.compliant
    assert report.audits[1].violation is False
    assert report.audits[1].gap_s == DEFAULT_COOLDOWN_S


def test_hyphenated_and_short_action_aliases_are_accepted():
    events = [
        {"timestamp": _ts(0), "action": "UP"},
        {"timestamp": _ts(300), "action": " scale_down "},
        {"timestamp": _ts(600), "action": "scale-up"},
        {"timestamp": _ts(900), "action": "ScaleDown"},
    ]
    # A wide cooldown and a narrow thrash window isolate the alias handling.
    report = auditScaleEvents(events, cooldown_s=300, thrash_window_s=10)
    assert [event.action for event in report.events] == [
        ACTION_SCALE_UP,
        ACTION_SCALE_DOWN,
        ACTION_SCALE_UP,
        ACTION_SCALE_DOWN,
    ]
    assert report.compliant
    assert ACTIONS == ("scale_up", "scale_down")


def test_action_kind_alias_and_attribute_objects_are_accepted():
    first = {"timestamp": _ts(0), "kind": "scale_up"}
    second = {"at": _ts(300), "action": "scale_down"}
    report = auditScaleEvents([first, second], cooldown_s=300)
    assert report.compliant

    class RawEvent:
        def __init__(self, timestamp, action):
            self.timestamp = timestamp
            self.action = action

    from_object = auditScaleEvents(
        [RawEvent(BASE, "scale_up"), RawEvent(BASE + timedelta(seconds=300), "scale_down")],
        cooldown_s=300,
    )
    assert from_object.compliant
    assert [event.action for event in from_object.events] == ["scale_up", "scale_down"]


def test_naive_datetimes_and_offset_strings_are_read_as_utc():
    naive = datetime(2026, 1, 1, 0, 0, 0)
    offset = "2026-01-01T02:00:00+02:00"  # same instant as BASE
    report = auditScaleEvents(
        [
            {"timestamp": naive, "action": "scale_up"},
            {"timestamp": offset, "action": "scale_down"},
        ],
        cooldown_s=0,
    )
    assert [event.timestamp for event in report.events] == [BASE, BASE]
    assert report.compliant


def test_capacity_direction_is_validated_and_delta_reported():
    up = parseScaleEvent(_event(0, "scale_up", from_capacity=4, to_capacity=6))
    assert up.capacity_delta == 2
    down = parseScaleEvent(_event(0, "scale_down", from_capacity=6, to_capacity=4))
    assert down.capacity_delta == -2

    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_up", from_capacity=6, to_capacity=4))
    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_down", from_capacity=4, to_capacity=6))


def test_zero_delta_capacity_is_allowed_for_both_directions():
    assert parseScaleEvent(_event(0, "scale_up", from_capacity=4, to_capacity=4)).capacity_delta == 0
    assert (
        parseScaleEvent(_event(0, "scale_down", from_capacity=4, to_capacity=4)).capacity_delta == 0
    )


@pytest.mark.parametrize("action", ["scale_up", "scale_down", "scale-up", "UP", "Down"])
def test_action_normalization_covers_all_aliases(action):
    event = parseScaleEvent({"timestamp": "2026-01-01T00:00:00Z", "action": action})
    assert event.action in ACTIONS


# ---------------------------------------------------------------------------
# Cooldown violations
# ---------------------------------------------------------------------------


def test_event_inside_cooldown_is_flagged():
    report = auditScaleEvents([_event(0, "scale_up"), _event(60, "scale_up")], cooldown_s=300)
    assert not report.compliant
    assert report.status == AUDIT_VIOLATION
    assert _codes(report) == [(1, FINDING_COOLDOWN_VIOLATION)]
    violation = report.audits[1]
    assert violation.violation is True
    assert violation.gap_s == 60
    assert violation.effective_cooldown_s == 300
    assert "Cooldown violation" in violation.message
    assert "#1" in violation.message


def test_negative_gap_is_a_violation():
    report = auditScaleEvents([_event(0, "scale_up"), _event(-30, "scale_up")], cooldown_s=300)
    # Sorted chronologically, the later-timestamp event is the first event.
    assert _codes(report) == [(0, FINDING_COOLDOWN_VIOLATION)]
    assert report.audits[0].violation is True


def test_same_direction_repeat_does_not_reset_cooldown_clock():
    # scale_up at 0, scale_up at 250, scale_down at 400: the same-direction
    # repeat at 250 never sets the switch clock, so both the repeat (gap 250)
    # and the later reversal (gap 150) see the full 300s cooldown.
    events = [_event(0, "scale_up"), _event(250, "scale_up"), _event(400, "scale_down")]
    report = auditScaleEvents(events, cooldown_s=300)
    assert _codes(report) == [
        (1, FINDING_COOLDOWN_VIOLATION),
        (2, FINDING_COOLDOWN_VIOLATION),
    ]
    assert report.audits[1].effective_cooldown_s == 300
    assert report.audits[2].effective_cooldown_s == 300


def test_direction_switch_resets_and_reduces_the_effective_cooldown():
    # up@0 -> down@100 (switch, clock reset at 100).
    # up@350: gap 250, since_switch 250 -> effective 50 -> compliant.
    events = [
        _event(0, "scale_up"),
        _event(100, "scale_down"),
        _event(350, "scale_up"),
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    assert report.audits[1].effective_cooldown_s == 300
    assert report.audits[1].violation is True
    assert report.audits[2].effective_cooldown_s == 50
    assert report.audits[2].violation is False


def test_effective_cooldown_never_goes_negative():
    events = [
        _event(0, "scale_up"),
        _event(10, "scale_down"),  # switch at 10
        _event(1000, "scale_up"),  # 990s after switch > 300s cooldown
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    assert report.audits[2].effective_cooldown_s == 0
    assert report.violation_count == 1  # only the switch event at 10 violates


def test_same_direction_after_switch_uses_switch_reduced_effective_cooldown():
    # up@0, down@50 (switch at 50), down@200: since_switch=150 -> effective 150,
    # gap=150 (not strictly smaller) -> compliant.
    events = [_event(0, "scale_up"), _event(50, "scale_down"), _event(200, "scale_down")]
    report = auditScaleEvents(events, cooldown_s=300)
    assert report.audits[2].effective_cooldown_s == 150
    assert report.audits[2].violation is False


def test_custom_cooldown_and_zero_cooldown():
    # A 10s gap is compliant under a 5s cooldown and violates a 20s cooldown.
    assert auditScaleEvents([_event(0, "scale_up"), _event(10, "scale_up")], cooldown_s=5).compliant
    assert not auditScaleEvents(
        [_event(0, "scale_up"), _event(10, "scale_up")], cooldown_s=20
    ).compliant
    zero = auditScaleEvents([_event(0, "scale_up"), _event(0, "scale_up")], cooldown_s=0)
    assert zero.compliant
    assert zero.audits[1].effective_cooldown_s == 0


# ---------------------------------------------------------------------------
# Thrashing
# ---------------------------------------------------------------------------


def _alternating(start, step, count, first="scale_up"):
    """Build ``count`` alternating events, spaced ``step`` seconds apart."""
    second = "scale_down" if first == "scale_up" else "scale_up"
    actions = [first if i % 2 == 0 else second for i in range(count)]
    return [_event(start + i * step, action) for i, action in enumerate(actions)]


def test_three_close_reversals_make_a_thrash_incident():
    # 4 alternating events -> 3 reversals, each 100s apart (<= 600s window).
    events = _alternating(0, 100, 4)
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    assert report.incidents == (
        ThrashIncident(
            host_pool="default", start_index=0, end_index=3, switches=3, window_s=300
        ),
    )
    assert report.thrash_count == 1
    # Each reversal after the first (events 2 and 3) is flagged.
    thrash_codes = [index for index, code in report.findings if code == FINDING_THRASH]
    assert thrash_codes == [2, 3]


def test_two_reversals_below_default_threshold_are_not_thrash():
    events = _alternating(0, 100, 3)  # 2 reversals < 3
    report = auditScaleEvents(events, cooldown_s=0)
    assert report.incidents == ()
    assert report.compliant


def test_reversal_gap_beyond_window_breaks_the_run():
    # Reversals at 0->100 (close), 100->900 (gap 800 > 600, far), 900->1000, 1000->1100.
    events = [
        _event(0, "scale_up"),
        _event(100, "scale_down"),
        _event(900, "scale_up"),
        _event(1000, "scale_down"),
        _event(1100, "scale_up"),
    ]
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    # The far reversal at 900 breaks: run 1 has only 1 close reversal,
    # run 2 (900->1000, 1000->1100) has only 2 close reversals < 3.
    assert report.incidents == ()


def test_gap_exactly_equal_to_window_is_close():
    events = _alternating(0, DEFAULT_THRASH_WINDOW_S, 4)
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    assert report.thrash_count == 1
    assert report.incidents[0].window_s == 3 * DEFAULT_THRASH_WINDOW_S


def test_gap_one_second_past_window_is_far():
    events = _alternating(0, DEFAULT_THRASH_WINDOW_S + 1, 4)
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    assert report.incidents == ()


def test_same_direction_repeat_breaks_a_run():
    events = [
        _event(0, "scale_up"),
        _event(100, "scale_down"),  # reversal 1
        _event(200, "scale_up"),  # reversal 2
        _event(300, "scale_up"),  # same direction: breaks run
        _event(400, "scale_down"),  # reversal (new run)
        _event(500, "scale_up"),  # reversal (new run)
    ]
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    # Each run has at most 2 close reversals (the break costs one), so no incident.
    assert report.incidents == ()


def test_min_switches_is_configurable():
    events = _alternating(0, 100, 3)  # 2 reversals
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=2)
    assert report.thrash_count == 1
    assert report.incidents[0].switches == 2
    assert [index for index, code in report.findings if code == FINDING_THRASH] == [2]


def test_two_thrash_incidents_are_reported_separately():
    first = _alternating(0, 100, 4)  # 3 reversals: indices 0..3
    # A gap of 10000s out of window resets; then another 3 reversals.
    second = _event(10000, "scale_down")
    second_run = _alternating(10100, 100, 3, first="scale_up")  # reversals 4->5->6
    events = first + [second] + second_run
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    assert report.thrash_count == 2
    assert [(i.start_index, i.end_index, i.switches) for i in report.incidents] == [
        (0, 3, 3),
        (4, 7, 3),
    ]


def test_incident_spans_first_opening_event_to_last_closing_event():
    events = _alternating(0, 100, 5)  # 4 reversals: 0-1, 1-2, 2-3, 3-4
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    assert report.incidents[0] == ThrashIncident(
        host_pool="default", start_index=0, end_index=4, switches=4, window_s=400
    )


# ---------------------------------------------------------------------------
# Host pools
# ---------------------------------------------------------------------------


def test_pools_are_audited_independently():
    events = [
        _event(0, "scale_up", host_pool="alpha"),
        _event(10, "scale_down", host_pool="beta"),
        _event(100, "scale_up", host_pool="alpha"),
        _event(110, "scale_up", host_pool="beta"),
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    # alpha: up@0 -> up@100 (gap 100 < 300) violation at index 2.
    # beta: down@10 -> up@110 (gap 100 < 300) violation at index 3.
    assert _codes(report) == [
        (2, FINDING_COOLDOWN_VIOLATION),
        (3, FINDING_COOLDOWN_VIOLATION),
    ]
    assert {audit.host_pool for audit in report.audits} == {"alpha", "beta"}


def test_first_event_of_each_pool_has_no_gap():
    events = [
        _event(0, "scale_up", host_pool="alpha"),
        _event(1000, "scale_down", host_pool="beta"),
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    assert report.compliant
    assert [audit.gap_s for audit in report.audits] == [None, None]


def test_missing_pool_defaults_to_default_and_blank_pool_is_default():
    events = [
        {"timestamp": _ts(0), "action": "scale_up"},
        {"timestamp": _ts(60), "action": "scale_down", "host_pool": "   "},
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    assert [audit.host_pool for audit in report.audits] == ["default", "default"]
    assert _codes(report) == [(1, FINDING_COOLDOWN_VIOLATION)]


def test_pool_alias_key_is_accepted():
    event = parseScaleEvent({"timestamp": _ts(0), "action": "scale_up", "pool": "nitro-main"})
    assert event.host_pool == "nitro-main"


# ---------------------------------------------------------------------------
# Ordering and determinism
# ---------------------------------------------------------------------------


def test_events_are_audited_chronologically_but_returned_in_input_order():
    events = [
        _event(600, "scale_down"),  # index 0, latest
        _event(0, "scale_up"),  # index 1, earliest
        _event(300, "scale_down"),  # index 2
    ]
    report = auditScaleEvents(events, cooldown_s=300)
    # Chronological: index 1 (0s) -> index 2 (300s) -> index 0 (600s).
    assert [event.index for event in report.events] == [0, 1, 2]
    assert [audit.index for audit in report.audits] == [0, 1, 2]
    assert report.audits[1].gap_s is None  # index 1 is the earliest
    assert report.audits[2].gap_s == 300
    assert report.audits[0].gap_s == 300
    assert report.compliant


def test_tied_timestamps_keep_input_order():
    events = [
        _event(0, "scale_up"),
        _event(0, "scale_down"),
        _event(0, "scale_up"),
    ]
    report = auditScaleEvents(events, cooldown_s=0)
    assert [audit.index for audit in report.audits] == [0, 1, 2]
    assert [audit.action for audit in report.audits] == ["scale_up", "scale_down", "scale_up"]


def test_findings_are_sorted_by_index_then_code():
    events = [
        _event(0, "scale_up"),
        _event(10, "scale_down"),
        _event(20, "scale_up"),
        _event(30, "scale_down"),
    ]
    report = auditScaleEvents(events, cooldown_s=300, thrash_window_s=600, thrash_min_switches=3)
    assert report.findings == tuple(sorted(report.findings))
    assert _codes(report) == [
        (1, FINDING_COOLDOWN_VIOLATION),
        (2, FINDING_COOLDOWN_VIOLATION),
        (2, FINDING_THRASH),
        (3, FINDING_COOLDOWN_VIOLATION),
        (3, FINDING_THRASH),
    ]


def test_report_is_deterministic_across_equivalent_iterables():
    events = [
        _event(0, "scale_up"),
        _event(60, "scale_down"),
        _event(120, "scale_up"),
        _event(180, "scale_down"),
        _event(240, "scale_up"),
    ]
    first = auditScaleEvents(events)
    assert first == auditScaleEvents(list(events))
    assert first == auditScaleEvents(tuple(events))
    assert first == auditScaleEvents(iter(events))
    assert first.to_dict() == auditScaleEvents(events).to_dict()
    assert first.to_json() == auditScaleEvents(events).to_json()


def test_report_to_json_matches_to_dict():
    report = auditScaleEvents([_event(0, "scale_up"), _event(60, "scale_down")])
    assert json.loads(report.to_json()) == report.to_dict()
    assert report.to_json() == json.dumps(report.to_dict(), sort_keys=True)


def test_report_to_dict_shape():
    report = auditScaleEvents([_event(0, "scale_up"), _event(60, "scale_down")])
    data = report.to_dict()
    assert set(data) == {
        "status",
        "compliant",
        "event_count",
        "violation_count",
        "thrash_count",
        "cooldown_s",
        "thrash_window_s",
        "thrash_min_switches",
        "events",
        "audits",
        "incidents",
        "findings",
    }
    assert data["status"] == AUDIT_VIOLATION
    assert data["compliant"] is False
    assert data["event_count"] == 2
    assert data["violation_count"] == 1
    assert data["findings"] == [{"index": 1, "code": FINDING_COOLDOWN_VIOLATION}]
    assert data["events"][0] == {
        "timestamp": _ts(0),
        "action": "scale_up",
        "host_pool": "default",
        "from_capacity": None,
        "to_capacity": None,
        "index": 0,
    }
    assert data["audits"][1]["violation"] is True
    assert data["thrash_count"] == 0


def test_report_accepts_explicit_cooldown_settings():
    report = auditScaleEvents([_event(0), _event(500)], cooldown_s=1000, thrash_window_s=50)
    assert report.cooldown_s == 1000.0
    assert report.thrash_window_s == 50.0
    assert report.thrash_min_switches == DEFAULT_THRASH_MIN_SWITCHES
    assert report.audits[1].violation is True  # 500 < 1000


def test_input_records_are_not_mutated():
    events = [
        {"timestamp": _ts(0), "action": "scale_up", "host_pool": "alpha"},
        {"timestamp": _ts(60), "action": "scale_down", "host_pool": "alpha"},
        {"timestamp": "not-a-timestamp", "action": "bogus"},
    ]
    snapshot = [dict(record) for record in events]
    with pytest.raises(ValueError):
        auditScaleEvents(events)
    assert events == snapshot


# ---------------------------------------------------------------------------
# Frozen dataclasses and aliases
# ---------------------------------------------------------------------------


def test_event_and_audit_and_incident_are_frozen():
    event = parseScaleEvent(_event(0, "scale_up"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.action = "scale_down"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        event.index = 5  # type: ignore[misc]

    report = auditScaleEvents([_event(0, "scale_up")])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.audits[0].violation = True  # type: ignore[misc]

    incident = ThrashIncident("default", 0, 3, 3, 300)
    with pytest.raises(dataclasses.FrozenInstanceError):
        incident.switches = 9  # type: ignore[misc]


def test_dataclass_types_are_exported():
    assert isinstance(parseScaleEvent(_event(0)), ScaleEvent)
    report = auditScaleEvents([_event(0)])
    assert isinstance(report, ScaleAuditReport)
    assert all(isinstance(audit, ScaleEventAudit) for audit in report.audits)
    assert isinstance(report.events, tuple)
    assert isinstance(report.audits, tuple)
    assert isinstance(report.incidents, tuple)
    assert isinstance(report.findings, tuple)


def test_snake_case_aliases_are_exported_and_equivalent():
    assert audit_scale_events is auditScaleEvents
    assert parse_scale_event is parseScaleEvent

    events = [_event(0), _event(60, "scale_down")]
    assert audit_scale_events(events) == auditScaleEvents(events)
    assert parse_scale_event(_event(0)) == parseScaleEvent(_event(0))


def test_event_to_dict_and_audit_to_dict():
    event = parseScaleEvent(_event(10, "scale_up", host_pool="alpha", from_capacity=2, to_capacity=3), index=4)
    assert event.to_dict() == {
        "timestamp": _ts(10),
        "action": "scale_up",
        "host_pool": "alpha",
        "from_capacity": 2,
        "to_capacity": 3,
        "index": 4,
    }
    report = auditScaleEvents([_event(0, "scale_up"), _event(60, "scale_down")])
    assert report.audits[1].to_dict() == {
        "index": 1,
        "timestamp": _ts(60),
        "action": "scale_down",
        "host_pool": "default",
        "gap_s": 60,
        "effective_cooldown_s": 300,
        "violation": True,
        "message": report.audits[1].message,
    }


def test_incident_to_dict_shape():
    incident = ThrashIncident(host_pool="alpha", start_index=1, end_index=4, switches=3, window_s=300)
    assert incident.to_dict() == {
        "host_pool": "alpha",
        "start_index": 1,
        "end_index": 4,
        "switches": 3,
        "window_s": 300,
    }


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "2026-01-01T00:00:00Z",
        b"bytes",
        bytearray(b"bytes"),
        42,
        4.5,
        [],
        (),
        ("2026-01-01T00:00:00Z", "scale_up"),
        {"timestamp": _ts(0), "action": "scale_up"}.items(),
    ],
)
def test_invalid_event_shapes_raise_value_error(raw):
    with pytest.raises(ValueError):
        parseScaleEvent(raw)


def test_missing_required_fields_raise_value_error():
    with pytest.raises(ValueError, match="timestamp"):
        parseScaleEvent({"action": "scale_up"})
    with pytest.raises(ValueError, match="action"):
        parseScaleEvent({"timestamp": _ts(0)})


@pytest.mark.parametrize("timestamp", [None, "", "   ", "not-a-date", 5, 5.0, True, [], {}])
def test_invalid_timestamps_raise_value_error(timestamp):
    with pytest.raises(ValueError):
        parseScaleEvent({"timestamp": timestamp, "action": "scale_up"})


@pytest.mark.parametrize("action", ["", "  ", "scale_sideways", "restart", 1, None, [], 3.0])
def test_invalid_actions_raise_value_error(action):
    with pytest.raises(ValueError):
        parseScaleEvent({"timestamp": _ts(0), "action": action})


@pytest.mark.parametrize("capacity", [-1, "4", 4.0, True, False, [4]])
def test_invalid_capacities_raise_value_error(capacity):
    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_up", from_capacity=capacity))
    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_up", to_capacity=capacity))


def test_invalid_host_pool_types_raise_value_error():
    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_up", host_pool=7))
    with pytest.raises(ValueError):
        parseScaleEvent(_event(0, "scale_up", host_pool=["alpha"]))
    with pytest.raises(ValueError):
        ScaleEvent(BASE, "scale_up", host_pool=7)
    with pytest.raises(ValueError):
        ScaleEvent(BASE, "scale_up", from_capacity=True)
    with pytest.raises(ValueError):
        ScaleEvent(BASE, "scale_up", index=-1)


@pytest.mark.parametrize("bad", ["events", b"events", bytearray(b"events"), {"timestamp": _ts(0)}, 5, 5.0])
def test_non_iterable_or_mapping_top_level_raises_type_error(bad):
    with pytest.raises(TypeError):
        auditScaleEvents(bad)


@pytest.mark.parametrize("bad", [True, "300", None, [], {}])
def test_non_numeric_cooldown_and_window_raise_type_error(bad):
    with pytest.raises(TypeError):
        auditScaleEvents([], cooldown_s=bad)
    with pytest.raises(TypeError):
        auditScaleEvents([], thrash_window_s=bad)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), float("-inf"), MAX_SECONDS + 1])
def test_out_of_range_cooldown_or_window_raise_value_error(bad):
    with pytest.raises(ValueError):
        auditScaleEvents([], cooldown_s=bad)
    with pytest.raises(ValueError):
        auditScaleEvents([], thrash_window_s=bad)


@pytest.mark.parametrize("bad", [True, "3", 3.0, None, []])
def test_non_integer_thrash_min_switches_raise_type_error(bad):
    with pytest.raises(TypeError):
        auditScaleEvents([], thrash_min_switches=bad)


@pytest.mark.parametrize("bad", [-1, 0, 1])
def test_thrash_min_switches_below_two_raise_value_error(bad):
    with pytest.raises(ValueError):
        auditScaleEvents([], thrash_min_switches=bad)


def test_boundary_cooldown_window_values_are_accepted():
    assert auditScaleEvents([], cooldown_s=0).compliant
    assert auditScaleEvents([], thrash_window_s=0).compliant
    assert auditScaleEvents([], cooldown_s=MAX_SECONDS).cooldown_s == float(MAX_SECONDS)
    assert auditScaleEvents([], thrash_window_s=MAX_SECONDS).thrash_window_s == float(MAX_SECONDS)


def test_error_messages_name_the_offending_event_index():
    with pytest.raises(ValueError, match=r"event\[1\]"):
        auditScaleEvents([_event(0, "scale_up"), {"action": "scale_up"}])


# ---------------------------------------------------------------------------
# Combined scenario
# ---------------------------------------------------------------------------


def test_fast_flapping_incident_reports_both_violations_and_thrash():
    events = [
        _event(0, "scale_up"),
        _event(30, "scale_down"),
        _event(60, "scale_up"),
        _event(90, "scale_down"),
        _event(120, "scale_up"),
    ]
    report = auditScaleEvents(events, cooldown_s=300, thrash_window_s=600, thrash_min_switches=3)
    assert report.status == AUDIT_VIOLATION
    assert report.violation_count == 4  # every event after the first violates cooldown
    assert report.thrash_count == 1
    assert report.incidents[0].switches == 4
    assert report.incidents[0].start_index == 0
    assert report.incidents[0].end_index == 4
    assert report.incidents[0].window_s == 120
    assert [index for index, code in report.findings if code == FINDING_THRASH] == [2, 3, 4]
    assert [audit.index for audit in report.cooldown_violations] == [1, 2, 3, 4]
    # The serialised report carries the incident and every finding.
    data = report.to_dict()
    assert data["incidents"] == [
        {"host_pool": "default", "start_index": 0, "end_index": 4, "switches": 4, "window_s": 120}
    ]
    assert data["violation_count"] == 4
    assert data["thrash_count"] == 1


def test_switch_clock_is_set_by_the_event_that_closed_the_reversal():
    # up@0 -> down@100 is the reversal; its timestamp (100) starts the clock, so the
    # next event at 400 sees an effective cooldown of 0 and is compliant (gap 300).
    events = [_event(0, "scale_up"), _event(100, "scale_down"), _event(400, "scale_up")]
    report = auditScaleEvents(events, cooldown_s=300)
    assert report.audits[1].violation is True  # gap 100 < 300
    assert report.audits[2].effective_cooldown_s == 0
    assert report.audits[2].violation is False

    # The same switch at 100 leaves an effective cooldown of 50 at 350; the 250s gap
    # still clears it.
    closer = auditScaleEvents(
        [_event(0, "scale_up"), _event(100, "scale_down"), _event(350, "scale_up")],
        cooldown_s=300,
    )
    assert closer.audits[2].effective_cooldown_s == 50
    assert closer.audits[2].violation is False


def test_incident_bearing_report_is_deterministic_under_json_round_trip():
    events = _alternating(0, 100, 4)
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    payload = json.loads(report.to_json())
    assert payload["incidents"][0]["switches"] == 3
    assert payload["status"] == AUDIT_VIOLATION
    # Only thrash findings exist: the cooldown is zero so no cooldown violation fires.
    assert {code for _, code in report.findings} == {FINDING_THRASH}
    assert report.to_json() == auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3).to_json()


def test_events_at_the_same_timestamp_do_not_confuse_incidents():
    events = [
        _event(0, "scale_up"),
        _event(0, "scale_down"),
        _event(0, "scale_up"),
        _event(0, "scale_down"),
    ]
    report = auditScaleEvents(events, cooldown_s=0, thrash_window_s=600, thrash_min_switches=3)
    # Three zero-gap reversals all fall inside the thrash window.
    assert report.thrash_count == 1
    assert report.incidents[0].switches == 3
    assert report.incidents[0].window_s == 0
    assert [index for index, code in report.findings if code == FINDING_THRASH] == [2, 3]
