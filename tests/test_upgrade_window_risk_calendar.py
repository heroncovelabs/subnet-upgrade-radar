import json
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.risk_scorer import score_upgrade_risk
from subnet_upgrade_radar.upgrade_window_risk_calendar import (
    DEFAULT_HIGH_RISK_SCORE,
    HIGH_RISK_SCORE,
    HIGH_RISK_SEVERITIES,
    MAX_NETUID,
    SEVERITIES,
    UpgradeRiskCalendar,
    UpgradeRiskWindow,
    buildUpgradeRiskCalendar,
    build_upgrade_risk_calendar,
)

T0 = datetime(2025, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


def _at(hours=0, minutes=0, seconds=0):
    return T0 + timedelta(hours=hours, minutes=minutes, seconds=seconds)


def _high(window_id, start_hours=0, length_hours=4, **extra):
    entry = {
        "window_id": window_id,
        "start": _at(start_hours),
        "end": _at(start_hours + length_hours),
    }
    entry.update(extra)
    return entry


# --------------------------------------------------------------------------- #
# UpgradeRiskWindow
# --------------------------------------------------------------------------- #


def test_window_coerces_timestamps_to_utc():
    window = UpgradeRiskWindow(
        window_id="w",
        start=datetime(2025, 3, 1, 14, 0, tzinfo=timezone(timedelta(hours=2))),
        end="2025-03-01T15:30:00Z",
    )
    assert window.start == _at(0)
    assert window.end == _at(3, 30)
    assert window.start.tzinfo == timezone.utc
    assert window.end.tzinfo == timezone.utc


def test_window_durations_seconds_and_hours():
    window = UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(2, 30))
    assert window.duration_seconds == 9000
    assert window.duration_hours == 2.5


def test_window_duration_handles_fractional_seconds():
    window = UpgradeRiskWindow(
        window_id="w",
        start=_at(0),
        end=_at(0, 0, 2) + timedelta(microseconds=250000),
    )
    assert window.duration_seconds == 2.25


def test_window_defaults():
    window = UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1))
    assert window.netuid is None
    assert window.subnet_name is None
    assert window.title is None
    assert window.version is None
    assert window.risk_score == 0
    assert window.severity == "low"
    assert window.high_risk is False
    assert window.is_high_risk is False
    assert window.lead_time_hours is None
    assert window.breaking_calls_count == 0
    assert window.storage_migrations == 0
    assert window.active_subnet_count == 0
    assert window.overlaps == ()


def test_window_rejects_end_before_start():
    with pytest.raises(ValueError, match="end must be after start"):
        UpgradeRiskWindow(window_id="w", start=_at(2), end=_at(1))


def test_window_rejects_empty_interval():
    with pytest.raises(ValueError, match="end must be after start"):
        UpgradeRiskWindow(window_id="w", start=_at(1), end=_at(1))


def test_window_rejects_naive_start():
    with pytest.raises(ValueError, match="timezone-aware"):
        UpgradeRiskWindow(window_id="w", start=datetime(2025, 3, 1, 12, 0), end=_at(1))


def test_window_rejects_naive_end():
    with pytest.raises(ValueError, match="timezone-aware"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end="2025-03-01T13:00:00")


def test_window_rejects_non_datetime_and_invalid_string():
    with pytest.raises(TypeError):
        UpgradeRiskWindow(window_id="w", start=12345, end=_at(1))
    with pytest.raises(ValueError):
        UpgradeRiskWindow(window_id="w", start="not-a-date", end=_at(1))


def test_window_is_frozen():
    window = UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1))
    with pytest.raises(AttributeError):
        window.high_risk = True  # type: ignore[misc]


def test_window_overlap_helper_uses_half_open_intervals():
    a = UpgradeRiskWindow(window_id="a", start=_at(0), end=_at(2))
    overlap = UpgradeRiskWindow(window_id="b", start=_at(1), end=_at(3))
    touching = UpgradeRiskWindow(window_id="c", start=_at(2), end=_at(4))
    disjoint = UpgradeRiskWindow(window_id="d", start=_at(5), end=_at(6))
    assert a.overlaps_window(overlap) and overlap.overlaps_window(a)
    assert not a.overlaps_window(touching)
    assert not a.overlaps_window(disjoint)
    assert a.overlaps_window(a)


def test_window_validates_its_fields_directly():
    with pytest.raises(ValueError, match="risk_score"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), risk_score=101)
    with pytest.raises(TypeError, match="risk_score"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), risk_score=10.5)
    with pytest.raises(ValueError, match="severity"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), severity="extreme")
    with pytest.raises(TypeError, match="high_risk"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), high_risk=1)
    with pytest.raises(ValueError, match="netuid"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), netuid=MAX_NETUID + 1)
    with pytest.raises(ValueError, match="window_id"):
        UpgradeRiskWindow(window_id="  ", start=_at(0), end=_at(1))
    with pytest.raises(ValueError, match="breaking_calls_count"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), breaking_calls_count=-1)


def test_window_overlaps_must_be_valid_ids():
    with pytest.raises(ValueError, match="overlap ids"):
        UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), overlaps=("",))
    window = UpgradeRiskWindow(window_id="w", start=_at(0), end=_at(1), overlaps=["x"])
    assert window.overlaps == ("x",)


def test_window_to_dict_is_json_serialisable():
    window = UpgradeRiskWindow(
        window_id="w",
        start=_at(0),
        end=_at(2),
        netuid=7,
        subnet_name="Alpha",
        title="Runtime 506",
        version="v1.2.3",
        risk_score=60,
        severity="high",
        high_risk=True,
        lead_time_hours=12.0,
        breaking_calls_count=3,
        storage_migrations=2,
        active_subnet_count=8,
        overlaps=("z", "y"),
    )
    data = window.to_dict()
    assert data["start"] == "2025-03-01T12:00:00Z"
    assert data["end"] == "2025-03-01T14:00:00Z"
    assert data["duration_seconds"] == 7200
    assert data["overlaps"] == ["z", "y"]
    assert data["netuid"] == 7
    assert data["severity"] == "high"
    assert json.loads(json.dumps(data)) == data


# --------------------------------------------------------------------------- #
# buildUpgradeRiskCalendar: happy paths
# --------------------------------------------------------------------------- #


def test_camel_and_snake_builders_agree():
    entries = [_high("a", 0, 2), _high("b", 3, 2)]
    assert buildUpgradeRiskCalendar(entries) == build_upgrade_risk_calendar(entries)


def test_empty_entries_yield_empty_calendar():
    calendar = buildUpgradeRiskCalendar([])
    assert isinstance(calendar, UpgradeRiskCalendar)
    assert calendar.windows == ()
    assert calendar.overlapping_high_risk == ()
    assert calendar.conflicts == ()
    assert calendar.window_count == 0
    assert calendar.has_overlaps is False
    assert calendar.has_high_risk_conflicts is False


def test_accepts_any_iterable_of_entries():
    entries = (_high("a", 0, 2), _high("b", 3, 2))
    from_tuple = buildUpgradeRiskCalendar(entries)
    from_generator = buildUpgradeRiskCalendar(e for e in entries)
    assert from_tuple == from_generator
    assert [w.window_id for w in from_generator.windows] == ["a", "b"]


def test_windows_sorted_by_start_then_end_then_id():
    entries = [
        _high("late", 10, 1),
        _high("same-start-long", 5, 3),
        _high("same-start-short-b", 5, 1),
        _high("same-start-short-a", 5, 1),
        _high("early", 0, 1),
    ]
    calendar = buildUpgradeRiskCalendar(entries)
    assert [w.window_id for w in calendar.windows] == [
        "early",
        "same-start-short-a",
        "same-start-short-b",
        "same-start-long",
        "late",
    ]


def test_windows_with_identical_timestamps_sorted_by_window_id():
    entries = [
        _high("zulu", 0, 2),
        _high("alpha", 0, 2),
        _high("mike", 0, 2),
    ]
    calendar = buildUpgradeRiskCalendar(entries)
    assert [w.window_id for w in calendar.windows] == ["alpha", "mike", "zulu"]


def test_input_order_does_not_change_calendar():
    entries = [
        _high("a", 0, 4, breaking_calls_count=8),
        _high("b", 2, 4, breaking_calls_count=8),
        _high("c", 20, 2),
    ]
    forward = buildUpgradeRiskCalendar(entries)
    backward = buildUpgradeRiskCalendar(list(reversed(entries)))
    assert forward == backward
    assert forward.to_json() == backward.to_json()


def test_entry_optional_fields_are_carried_through():
    entry = {
        "window_id": "runtime-506",
        "start": "2025-03-01T12:00:00Z",
        "end": "2025-03-01T14:00:00+00:00",
        "netuid": 64,
        "subnet_name": "Chutes",
        "title": "Finney 506 rollout",
        "version": "506",
        "risk_score": 0,
    }
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.window_id == "runtime-506"
    assert window.start == _at(0)
    assert window.end == _at(2)
    assert window.netuid == 64
    assert window.subnet_name == "Chutes"
    assert window.title == "Finney 506 rollout"
    assert window.version == "506"


def test_non_utc_inputs_normalised_to_utc():
    offset = timezone(timedelta(hours=-5))
    entry = {
        "window_id": "w",
        "start": datetime(2025, 3, 1, 7, 0, tzinfo=offset),
        "end": "2025-03-01T09:00:00-05:00",
    }
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.start == _at(0)
    assert window.end == _at(2)


def test_label_and_version_aliases():
    entry = _high("w", 0, 2, label="Alias title", spec_version="507")
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.title == "Alias title"
    assert window.version == "507"


def test_window_id_falls_back_to_id_alias():
    entry = _high("ignored", 0, 2)
    entry.pop("window_id")
    entry["id"] = "from-id-key"
    assert buildUpgradeRiskCalendar([entry]).windows[0].window_id == "from-id-key"


def test_explicit_window_id_and_id_must_agree():
    entry = _high("one", 0, 2, id="two")
    with pytest.raises(ValueError, match="conflicting"):
        buildUpgradeRiskCalendar([entry])


def test_derived_window_id_is_deterministic_and_distinct():
    first = _high("x", 0, 2)
    second = _high("x", 0, 2, netuid=1)
    del first["window_id"], second["window_id"]
    a1 = buildUpgradeRiskCalendar([first]).windows[0].window_id
    a2 = buildUpgradeRiskCalendar([dict(first)]).windows[0].window_id
    b = buildUpgradeRiskCalendar([second]).windows[0].window_id
    assert a1 == a2
    assert a1.startswith("window-")
    assert a1 != b


def test_object_style_entries_are_supported():
    class Entry:
        window_id = "obj-1"
        start = T0
        end = T0 + timedelta(hours=2)
        netuid = 9
        subnet_name = "Object subnet"
        title = None
        version = None
        risk_score = 80
        severity = None
        high_risk = None
        lead_time_hours = None
        breaking_calls_count = None
        storage_migrations = None
        active_subnet_count = None

    window = buildUpgradeRiskCalendar([Entry()]).windows[0]
    assert window.window_id == "obj-1"
    assert window.netuid == 9
    assert window.risk_score == 80
    assert window.severity == "critical"
    assert window.high_risk is True


def test_object_entries_without_optional_attributes_use_defaults():
    class BareEntry:
        start = T0
        end = T0 + timedelta(hours=1)

    window = buildUpgradeRiskCalendar([BareEntry()]).windows[0]
    assert window.window_id.startswith("window-")
    assert window.netuid is None
    assert window.risk_score == 0
    assert window.severity == "low"
    assert window.high_risk is False


def test_object_entry_without_end_raises_value_error():
    class StartOnly:
        start = T0

    with pytest.raises(ValueError, match="end"):
        buildUpgradeRiskCalendar([StartOnly()])


def test_whitespace_window_id_is_treated_as_absent():
    entry = _high("   ", 0, 2)
    entry["id"] = "real-id"
    assert buildUpgradeRiskCalendar([entry]).windows[0].window_id == "real-id"
    entry_only_blank = _high("   ", 0, 2)
    derived = buildUpgradeRiskCalendar([entry_only_blank]).windows[0].window_id
    assert derived.startswith("window-")


def test_blank_optional_text_fields_normalise_to_none():
    window = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, subnet_name="  ", title=" ", version="\t")]
    ).windows[0]
    assert window.subnet_name is None
    assert window.title is None
    assert window.version is None


def test_non_string_title_or_version_raises_type_error():
    with pytest.raises(TypeError, match="title"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, title=506)])
    with pytest.raises(TypeError, match="version"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, version=506)])


def test_conflicts_span_crosses_mixed_timezone_entries():
    offset = timezone(timedelta(hours=3))
    calendar = buildUpgradeRiskCalendar(
        [
            _high("a", 0, 4, risk_score=80),  # 12:00-16:00 UTC
            {
                "window_id": "b",
                "start": datetime(2025, 3, 1, 14, 0, tzinfo=offset),  # 11:00 UTC
                "end": datetime(2025, 3, 1, 18, 0, tzinfo=offset),  # 15:00 UTC
                "risk_score": 80,
            },
        ]
    )
    assert [w.window_id for w in calendar.windows] == ["b", "a"]
    assert calendar.conflicts == ((_at(0), _at(3)),)
    assert calendar.windows[0].overlaps == ("a",)
    assert calendar.windows[1].overlaps == ("b",)


def test_windows_sharing_one_endpoint_but_overlapping_elsewhere():
    # A ends when C starts, yet both A and C overlap B in the middle.
    calendar = buildUpgradeRiskCalendar(
        [
            _high("a", 0, 4, risk_score=80),
            _high("b", 1, 6, risk_score=80),
            _high("c", 4, 4, risk_score=80),
        ]
    )
    a, b, c = calendar.windows
    assert a.overlaps == ("b",)
    assert b.overlaps == ("a", "c")
    assert c.overlaps == ("b",)
    assert calendar.overlapping_ids == ("a", "b", "c")
    # A is [0,4] and B is [1,7]: shared [1,4]. B and C ([4,8]) share [4,7].
    # The two spans touch at 4 and merge into [1,7].
    assert calendar.conflicts == ((_at(1), _at(7)),)


def test_conflicts_are_deterministic_regardless_of_input_order():
    entries = [
        _high("a", 0, 4, risk_score=80),  # [0, 4]
        _high("b", 2, 4, risk_score=80),  # [2, 6]
        _high("c", 3, 5, risk_score=80),  # [3, 8]
    ]
    expected = buildUpgradeRiskCalendar(entries).conflicts
    for permutation in ([2, 1, 0], [1, 0, 2], [0, 2, 1]):
        reordered = [entries[i] for i in permutation]
        assert buildUpgradeRiskCalendar(reordered).conflicts == expected
    assert expected == ((_at(2), _at(6)),)


def test_lead_time_hours_float_is_preserved():
    window = buildUpgradeRiskCalendar([_high("w", 0, 2, lead_time_hours=36.5)]).windows[0]
    assert window.lead_time_hours == 36.5
    assert isinstance(window.lead_time_hours, float)


# --------------------------------------------------------------------------- #
# Risk scoring and high-risk flagging
# --------------------------------------------------------------------------- #


def test_risk_score_derived_from_risk_scorer_model():
    entry = _high(
        "w",
        0,
        2,
        breaking_calls_count=3,
        storage_migrations=2,
        active_subnet_count=12,
        lead_time_hours=30,
    )
    expected = score_upgrade_risk(
        {
            "breaking_calls_count": 3,
            "storage_migrations": 2,
            "lead_time_hours": 30,
            "active_subnet_count": 12,
        }
    )
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.risk_score == expected["score"]
    assert window.severity == expected["severity"]


def test_unknown_lead_time_contributes_no_points():
    entry = _high("w", 0, 2, breaking_calls_count=1)
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.risk_score == score_upgrade_risk(
        {
            "breaking_calls_count": 1,
            "storage_migrations": 0,
            "lead_time_hours": 10000,
            "active_subnet_count": 0,
        }
    )["score"]
    assert window.risk_score == 8
    assert window.severity == "low"
    assert window.high_risk is False


def test_counts_without_lead_time_score_only_the_counts():
    window = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, breaking_calls_count=3, storage_migrations=2)]
    ).windows[0]
    assert window.risk_score == 3 * 8 + 2 * 6  # 36
    assert window.severity == "medium"
    assert window.high_risk is False


def test_as_of_measures_lead_time_for_entries_without_lead_time():
    # Start is 30 hours after as_of: the 24-72h band yields 12 lead-time points.
    entry = _high("w", 30, 2, breaking_calls_count=1)
    window = buildUpgradeRiskCalendar([entry], as_of=T0).windows[0]
    assert window.risk_score == 20
    assert window.severity == "low"
    assert window.high_risk is False


def test_as_of_lead_time_tiers():
    # (hours after as_of, expected lead-time points from the risk model)
    cases = [(1, 20), (23.9, 20), (24, 12), (71.9, 12), (72, 6), (167.9, 6), (168, 0)]
    for hours, expected in cases:
        window = buildUpgradeRiskCalendar(
            [_high("w", hours, 1, breaking_calls_count=1)], as_of=T0
        ).windows[0]
        assert window.risk_score == 8 + expected, hours


def test_explicit_lead_time_overrides_as_of_distance():
    entry = _high("w", 30, 2, lead_time_hours=200)
    window = buildUpgradeRiskCalendar([entry], as_of=T0).windows[0]
    assert window.risk_score == 0


def test_explicit_risk_score_is_used_without_recomputing():
    entry = _high("w", 0, 2, risk_score=42, breaking_calls_count=50)
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.risk_score == 42
    assert window.severity == "medium"


def test_explicit_severity_without_inputs_keeps_tier_base_score():
    for tier, expected in [("low", 0), ("medium", 25), ("high", 50), ("critical", 75)]:
        window = buildUpgradeRiskCalendar([_high("w", 0, 2, severity=tier)]).windows[0]
        assert window.severity == tier
        assert window.risk_score == expected


def test_explicit_severity_with_score_is_not_rederived():
    window = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, risk_score=10, severity="Critical")]
    ).windows[0]
    assert window.severity == "critical"
    assert window.risk_score == 10


def test_explicit_severity_with_counts_still_scores_counts():
    window = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, severity="low", breaking_calls_count=4)]
    ).windows[0]
    assert window.severity == "low"
    # 4 breaking calls (4 * 8 = 32) and no injected lead time.
    assert window.risk_score == 32
    assert window.high_risk is False


def test_low_risk_window_not_flagged():
    window = buildUpgradeRiskCalendar([_high("w", 0, 2)]).windows[0]
    assert window.risk_score == 0
    assert window.severity == "low"
    assert window.high_risk is False


def test_low_risk_window_with_clear_lead_time_not_flagged():
    window = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, breaking_calls_count=1, lead_time_hours=200)]
    ).windows[0]
    assert window.risk_score == 8
    assert window.high_risk is False


def test_high_score_marks_window_high_risk():
    # Nine breaking calls reach the 40 point cap, and a 10 hour lead time adds
    # 20 points: 60 total, in the high tier.
    entry = _high("w", 0, 2, breaking_calls_count=9, lead_time_hours=10)
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    assert window.risk_score == 60
    assert window.severity == "high"
    assert window.high_risk is True


def test_threshold_boundary_score_is_high_risk():
    at_threshold = buildUpgradeRiskCalendar([_high("w", 0, 2, risk_score=50)]).windows[0]
    below = buildUpgradeRiskCalendar([_high("w", 0, 2, risk_score=49)]).windows[0]
    assert at_threshold.high_risk is True
    assert below.high_risk is False


def test_critical_score_marks_window_high_risk():
    entry = _high(
        "w",
        0,
        2,
        breaking_calls_count=10,
        storage_migrations=5,
        active_subnet_count=100,
        lead_time_hours=1,
    )
    window = buildUpgradeRiskCalendar([entry]).windows[0]
    # 40 + 25 + 15 + 20: capped at 100.
    assert window.risk_score == 100
    assert window.severity == "critical"
    assert window.high_risk is True


def test_severity_high_marks_window_high_risk_even_with_low_score():
    window = buildUpgradeRiskCalendar([_high("w", 0, 2, severity="high")]).windows[0]
    assert window.high_risk is True


def test_high_risk_flag_override_true_and_false():
    forced_on = buildUpgradeRiskCalendar([_high("w", 0, 2, high_risk=True)]).windows[0]
    forced_off = buildUpgradeRiskCalendar(
        [_high("w", 0, 2, risk_score=99, high_risk=False)]
    ).windows[0]
    assert forced_on.high_risk is True
    assert forced_off.high_risk is False


def test_custom_high_risk_threshold():
    entry = _high("w", 0, 2, risk_score=40)
    assert buildUpgradeRiskCalendar([entry]).windows[0].high_risk is False
    assert (
        buildUpgradeRiskCalendar([entry], high_risk_score=40).windows[0].high_risk is True
    )
    assert (
        buildUpgradeRiskCalendar([entry], high_risk_score=41).windows[0].high_risk is False
    )


def test_threshold_constants():
    assert HIGH_RISK_SCORE == DEFAULT_HIGH_RISK_SCORE == 50
    assert HIGH_RISK_SEVERITIES == ("high", "critical")
    assert SEVERITIES == ("low", "medium", "high", "critical")


# --------------------------------------------------------------------------- #
# Overlap detection
# --------------------------------------------------------------------------- #


def test_non_overlapping_windows_have_no_overlaps():
    calendar = buildUpgradeRiskCalendar(
        [_high("a", 0, 2, risk_score=90), _high("b", 3, 2, risk_score=90)]
    )
    assert all(w.overlaps == () for w in calendar.windows)
    assert calendar.overlapping_high_risk == ()
    assert calendar.conflicts == ()
    assert calendar.has_overlaps is False


def test_touching_windows_do_not_overlap():
    calendar = buildUpgradeRiskCalendar(
        [_high("a", 0, 2, risk_score=90), _high("b", 2, 2, risk_score=90)]
    )
    assert [w.overlaps for w in calendar.windows] == [(), ()]
    assert calendar.overlapping_high_risk == ()
    assert calendar.conflicts == ()


def test_partial_overlap_flags_high_risk_window_with_low_risk_neighbour():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("high", 0, 4, risk_score=90),
            _high("low", 2, 4, risk_score=10),
        ]
    )
    high, low = calendar.windows
    assert high.overlaps == ("low",)
    assert low.overlaps == ("high",)
    assert [w.window_id for w in calendar.overlapping_high_risk] == ["high"]
    assert calendar.overlapping_ids == ("high",)
    # A low-risk window never produces a high-risk conflict.
    assert calendar.conflicts == ()
    assert calendar.has_high_risk_conflicts is False


def test_low_risk_window_never_flagged_even_when_overlapping():
    calendar = buildUpgradeRiskCalendar(
        [_high("low-a", 0, 4, risk_score=10), _high("low-b", 1, 4, risk_score=20)]
    )
    assert calendar.overlapping_high_risk == ()
    assert calendar.windows[0].overlaps == ("low-b",)
    assert calendar.has_overlaps is False


def test_contained_window_overlaps_container():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("outer", 0, 10, risk_score=80),
            _high("inner", 2, 2, risk_score=80),
        ]
    )
    outer, inner = calendar.windows
    assert outer.overlaps == ("inner",)
    assert inner.overlaps == ("outer",)
    assert [w.window_id for w in calendar.overlapping_high_risk] == ["outer", "inner"]
    assert calendar.conflicts == ((_at(2), _at(4)),)


def test_identical_windows_overlap_fully():
    calendar = buildUpgradeRiskCalendar(
        [_high("a", 0, 2, risk_score=80), _high("b", 0, 2, risk_score=80)]
    )
    assert calendar.windows[0].overlaps == ("b",)
    assert calendar.windows[1].overlaps == ("a",)
    assert calendar.conflicts == ((_at(0), _at(2)),)


def test_conflict_span_is_intersection_of_two_high_risk_windows():
    calendar = buildUpgradeRiskCalendar(
        [_high("a", 0, 4, risk_score=80), _high("b", 2, 4, risk_score=80)]
    )
    assert calendar.conflicts == ((_at(2), _at(4)),)
    assert calendar.has_high_risk_conflicts is True


def test_overlap_ids_are_in_calendar_order():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("z", 0, 6, risk_score=80),
            _high("m", 1, 2, risk_score=80),
            _high("a", 1, 2, risk_score=80),
        ]
    )
    z = calendar.window_by_id("z")
    assert z is not None and z.overlaps == ("a", "m")


def test_three_high_risk_windows_merge_conflicting_spans():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("a", 0, 4, risk_score=80),  # [0, 4]
            _high("b", 2, 4, risk_score=80),  # [2, 6]
            _high("c", 5, 4, risk_score=80),  # [5, 9]
        ]
    )
    # [0,4] & [2,6] -> [2,4]; [2,6] & [5,9] -> [5,6]; disjoint after merge.
    assert calendar.conflicts == ((_at(2), _at(4)), (_at(5), _at(6)))


def test_touching_conflict_spans_are_merged():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("a", 0, 3, risk_score=80),  # [0, 3]
            _high("b", 2, 3, risk_score=80),  # [2, 5]
            _high("c", 4, 3, risk_score=80),  # [4, 7]
        ]
    )
    # Conflicts: [2,3] and [4,5] are separated by the [3,4] gap... verify span.
    assert calendar.conflicts == ((_at(2), _at(3)), (_at(4), _at(5)))


def test_adjacent_conflict_spans_merge_when_they_touch():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("a", 0, 2, risk_score=80),  # [0, 2]
            _high("b", 1, 2, risk_score=80),  # [1, 3] -> conflict [1, 2]
            _high("c", 2, 2, risk_score=80),  # [2, 4] -> conflicts [2, 3] with b and c, [2, 4]
            _high("d", 3, 2, risk_score=80),  # [3, 5] -> conflict [3, 4]
        ]
    )
    # The consecutive conflicts [1,2], [2,3], [3,4] touch, so they merge.
    assert calendar.conflicts == ((_at(1), _at(4)),)


def test_low_risk_window_between_high_risk_windows_breaks_conflicts():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("h1", 0, 3, risk_score=80),  # [0, 3]
            _high("low", 4, 2, risk_score=5),  # [4, 6]
            _high("h2", 5, 3, risk_score=80),  # [5, 8]
        ]
    )
    assert calendar.overlapping_ids == ("h2",)
    assert calendar.conflicts == ()


def test_low_risk_window_overlapping_high_risk_is_flagged_as_partner():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("h1", 0, 3, risk_score=80),  # [0, 3]
            _high("low", 2, 2, risk_score=5),  # [2, 4]
            _high("h2", 5, 3, risk_score=80),  # [5, 8]
        ]
    )
    assert calendar.overlapping_ids == ("h1",)
    assert calendar.windows[0].overlaps == ("low",)
    assert calendar.conflicts == ()


def test_window_overlapping_multiple_partners_lists_all():
    calendar = buildUpgradeRiskCalendar(
        [
            _high("hub", 2, 4, risk_score=80),  # [2, 6]
            _high("left", 0, 3, risk_score=10),  # [0, 3]
            _high("right", 5, 3, risk_score=10),  # [5, 8]
            _high("far", 20, 1, risk_score=10),
        ]
    )
    assert calendar.window_by_id("hub").overlaps == ("left", "right")
    assert calendar.window_by_id("left").overlaps == ("hub",)
    assert calendar.window_by_id("far").overlaps == ()
    assert calendar.overlapping_ids == ("hub",)


def test_window_by_id_returns_none_for_unknown():
    calendar = buildUpgradeRiskCalendar([_high("a", 0, 2)])
    assert calendar.window_by_id("missing") is None
    assert calendar.window_by_id("a").window_id == "a"


# --------------------------------------------------------------------------- #
# Validation / edge cases
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("missing", ["start", "end"])
def test_missing_required_timestamp_raises_value_error(missing):
    entry = _high("w", 0, 2)
    del entry[missing]
    with pytest.raises(ValueError, match=missing):
        buildUpgradeRiskCalendar([entry])


def test_none_timestamp_counts_as_missing():
    with pytest.raises(ValueError):
        buildUpgradeRiskCalendar([{"window_id": "w", "start": None, "end": _at(1)}])


def test_end_before_start_raises_value_error():
    with pytest.raises(ValueError, match="end must be after start"):
        buildUpgradeRiskCalendar([{"window_id": "w", "start": _at(2), "end": _at(1)}])


def test_end_equal_start_raises_value_error():
    with pytest.raises(ValueError, match="end must be after start"):
        buildUpgradeRiskCalendar([{"window_id": "w", "start": _at(1), "end": _at(1)}])


def test_naive_datetimes_raise_value_error():
    with pytest.raises(ValueError, match="timezone-aware"):
        buildUpgradeRiskCalendar(
            [{"window_id": "w", "start": datetime(2025, 3, 1, 12), "end": _at(1)}]
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        buildUpgradeRiskCalendar(
            [
                {
                    "window_id": "w",
                    "start": "2025-03-01T12:00:00",
                    "end": "2025-03-01T13:00:00",
                }
            ]
        )


def test_bad_timestamp_type_raises_type_error():
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar([{"window_id": "w", "start": 1700000000, "end": _at(1)}])


def test_unparseable_timestamp_string_raises_value_error():
    with pytest.raises(ValueError, match="invalid ISO-8601"):
        buildUpgradeRiskCalendar([{"window_id": "w", "start": "tomorrow", "end": _at(1)}])


def test_non_mapping_entry_raises_type_error():
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar([object()])
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar([None])


def test_entries_must_be_iterable_not_mapping_or_string():
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar({"start": _at(0), "end": _at(1)})
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar("not entries")
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar(123)


def test_duplicate_window_ids_rejected():
    with pytest.raises(ValueError, match="duplicate window_id"):
        buildUpgradeRiskCalendar([_high("same", 0, 2), _high("same", 5, 2)])


@pytest.mark.parametrize("bad", [-1, MAX_NETUID + 1, 70000])
def test_netuid_out_of_range_raises_value_error(bad):
    with pytest.raises(ValueError, match="netuid"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, netuid=bad)])


@pytest.mark.parametrize("bad", ["1", 1.5, True])
def test_netuid_wrong_type_raises_type_error(bad):
    with pytest.raises(TypeError, match="netuid"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, netuid=bad)])


def test_netuid_boundaries_accepted():
    calendar = buildUpgradeRiskCalendar(
        [_high("low", 0, 1, netuid=0), _high("high", 2, 1, netuid=MAX_NETUID)]
    )
    assert [w.netuid for w in calendar.windows] == [0, MAX_NETUID]


@pytest.mark.parametrize("bad", [-1, 101])
def test_risk_score_out_of_range_raises_value_error(bad):
    with pytest.raises(ValueError, match="risk_score"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, risk_score=bad)])


@pytest.mark.parametrize("bad", ["80", 80.0, True])
def test_risk_score_wrong_type_raises_type_error(bad):
    with pytest.raises(TypeError, match="risk_score"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, risk_score=bad)])


def test_risk_score_boundaries_accepted():
    calendar = buildUpgradeRiskCalendar(
        [_high("lo", 0, 1, risk_score=0), _high("hi", 2, 1, risk_score=100)]
    )
    assert [w.risk_score for w in calendar.windows] == [0, 100]


def test_severity_is_case_insensitive():
    window = buildUpgradeRiskCalendar([_high("w", 0, 2, severity="  HiGh ")]).windows[0]
    assert window.severity == "high"
    assert window.high_risk is True


def test_unknown_severity_raises_value_error():
    with pytest.raises(ValueError, match="severity"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, severity="extreme")])


def test_blank_severity_is_ignored():
    window = buildUpgradeRiskCalendar([_high("w", 0, 2, severity="   ")]).windows[0]
    assert window.severity == "low"


@pytest.mark.parametrize("bad", ["yes", 1])
def test_high_risk_wrong_type_raises_type_error(bad):
    with pytest.raises(TypeError, match="high_risk"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, high_risk=bad)])


@pytest.mark.parametrize("field", ["breaking_calls_count", "storage_migrations", "active_subnet_count"])
def test_negative_counts_raise_value_error(field):
    with pytest.raises(ValueError, match=field):
        buildUpgradeRiskCalendar([_high("w", 0, 2, **{field: -1})])


@pytest.mark.parametrize("field", ["breaking_calls_count", "storage_migrations", "active_subnet_count"])
@pytest.mark.parametrize("bad", [1.5, "3", True])
def test_count_wrong_type_raises_type_error(field, bad):
    with pytest.raises(TypeError, match=field):
        buildUpgradeRiskCalendar([_high("w", 0, 2, **{field: bad})])


@pytest.mark.parametrize("bad", [-1, -0.5, float("nan"), float("inf")])
def test_invalid_lead_time_raises_value_error(bad):
    with pytest.raises(ValueError, match="lead_time_hours"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, lead_time_hours=bad)])


def test_lead_time_too_large_raises_value_error():
    with pytest.raises(ValueError, match="lead_time_hours"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, lead_time_hours=10**9)])


@pytest.mark.parametrize("bad", ["12", True])
def test_lead_time_wrong_type_raises_type_error(bad):
    with pytest.raises(TypeError, match="lead_time_hours"):
        buildUpgradeRiskCalendar([_high("w", 0, 2, lead_time_hours=bad)])


def test_as_of_rejects_windows_in_the_past():
    with pytest.raises(ValueError, match="before the reference time"):
        buildUpgradeRiskCalendar([_high("w", 0, 2)], as_of=_at(1))


def test_as_of_accepts_window_starting_exactly_at_reference():
    calendar = buildUpgradeRiskCalendar([_high("w", 0, 2)], as_of=T0)
    assert calendar.as_of == T0
    assert calendar.windows[0].start == T0


def test_as_of_accepts_iso_string_and_normalises_to_utc():
    calendar = buildUpgradeRiskCalendar([_high("w", 5, 2)], as_of="2025-03-01T12:00:00Z")
    assert calendar.as_of == T0
    offset = timezone(timedelta(hours=2))
    calendar2 = buildUpgradeRiskCalendar(
        [_high("w", 5, 2)], as_of=datetime(2025, 3, 1, 14, 0, tzinfo=offset)
    )
    assert calendar2.as_of == T0


def test_as_of_rejects_naive_values():
    with pytest.raises(ValueError, match="timezone-aware"):
        buildUpgradeRiskCalendar([], as_of=datetime(2025, 3, 1, 12, 0))
    with pytest.raises(TypeError):
        buildUpgradeRiskCalendar([], as_of=123)


@pytest.mark.parametrize("bad", [-1, 101])
def test_high_risk_score_out_of_range(bad):
    with pytest.raises(ValueError, match="high_risk_score"):
        buildUpgradeRiskCalendar([], high_risk_score=bad)


@pytest.mark.parametrize("bad", [True, 50.0, "50"])
def test_high_risk_score_wrong_type(bad):
    with pytest.raises(TypeError, match="high_risk_score"):
        buildUpgradeRiskCalendar([], high_risk_score=bad)


def test_absurdly_distant_timestamp_rejected():
    with pytest.raises(ValueError, match="supported range"):
        buildUpgradeRiskCalendar(
            [{"window_id": "w", "start": "9999-12-31T23:00:00Z", "end": "9999-12-31T23:59:00Z"}]
        )


# --------------------------------------------------------------------------- #
# Serialisation and determinism
# --------------------------------------------------------------------------- #


def test_to_json_is_deterministic_and_complete():
    entries = [
        _high("b", 2, 4, netuid=2, risk_score=80, subnet_name="Beta"),
        _high("a", 0, 4, netuid=1, risk_score=80, subnet_name="Alpha"),
    ]
    calendar = buildUpgradeRiskCalendar(entries, as_of=T0)
    text = calendar.to_json()
    assert text.endswith("\n")
    assert text == buildUpgradeRiskCalendar(list(reversed(entries)), as_of=T0).to_json()
    parsed = json.loads(text)
    assert parsed["window_count"] == 2
    assert parsed["has_overlaps"] is True
    assert parsed["has_high_risk_conflicts"] is True
    assert parsed["as_of"] == "2025-03-01T12:00:00Z"
    assert parsed["high_risk_score"] == DEFAULT_HIGH_RISK_SCORE
    assert [w["window_id"] for w in parsed["windows"]] == ["a", "b"]
    assert [w["window_id"] for w in parsed["overlapping_high_risk"]] == ["a", "b"]
    assert parsed["high_risk_conflicts"] == [
        {
            "start": "2025-03-01T14:00:00Z",
            "end": "2025-03-01T16:00:00Z",
            "duration_seconds": 7200,
        }
    ]


def test_to_dict_is_json_serialisable_for_empty_calendar():
    data = buildUpgradeRiskCalendar([]).to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["as_of"] is None
    assert data["windows"] == []
    assert data["high_risk_conflicts"] == []
    assert data["has_overlaps"] is False


def test_calendar_and_windows_are_frozen():
    calendar = buildUpgradeRiskCalendar([_high("a", 0, 2)])
    with pytest.raises(AttributeError):
        calendar.windows = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        calendar.windows[0].high_risk = True  # type: ignore[misc]


def test_repeated_builds_are_equal():
    entries = [
        _high("a", 0, 5, breaking_calls_count=5),
        _high("b", 3, 5, breaking_calls_count=6),
        _high("c", 6, 2, breaking_calls_count=8),
    ]
    first = buildUpgradeRiskCalendar(entries)
    second = buildUpgradeRiskCalendar(entries)
    assert first == second
    assert first.to_dict() == second.to_dict()
