import json
from datetime import date, datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.weekly_digest_json_builder import (
    SCHEMA_VERSION,
    DigestError,
    DigestEvent,
    build_weekly_digest_json,
)

WEEK_START = date(2026, 12, 14)


def _ts(day, hour=12, minute=0, tz=timezone.utc):
    return datetime(2026, 12, day, hour, minute, tzinfo=tz)


def _event(subnet_id=1, category="hyperparameter", change="tempo 360 -> 720", evidence="block 0xabc", timestamp=None):
    return DigestEvent(
        subnet_id=subnet_id,
        category=category,
        change=change,
        evidence=evidence,
        timestamp=timestamp or _ts(15),
    )


def _events():
    return [
        _event(subnet_id=19, category="Weights", change="commit-reveal enabled", evidence="extrinsic 4521-3", timestamp=_ts(16, 9)),
        _event(subnet_id=1, category="hyperparameter", change="tempo 360 -> 720", evidence="block 0xabc", timestamp=_ts(15, 8)),
        _event(subnet_id=1, category="registration", change="burn raised", evidence="block 0xdef", timestamp=_ts(14, 0)),
        _event(subnet_id=19, category="hyperparameter", change="immunity 4096 -> 7200", evidence="block 0x123", timestamp=_ts(16, 9)),
    ]


def test_happy_path_full_structure():
    digest = build_weekly_digest_json(_events(), week_start=WEEK_START)
    assert digest == {
        "schema_version": SCHEMA_VERSION,
        "week_start": "2026-12-14",
        "week_end": "2026-12-21",
        "event_count": 4,
        "subnet_count": 2,
        "categories": {"hyperparameter": 2, "registration": 1, "weights": 1},
        "subnets": [
            {
                "subnet_id": 1,
                "event_count": 2,
                "events": [
                    {
                        "timestamp": "2026-12-14T00:00:00Z",
                        "category": "registration",
                        "change": "burn raised",
                        "evidence": "block 0xdef",
                    },
                    {
                        "timestamp": "2026-12-15T08:00:00Z",
                        "category": "hyperparameter",
                        "change": "tempo 360 -> 720",
                        "evidence": "block 0xabc",
                    },
                ],
            },
            {
                "subnet_id": 19,
                "event_count": 2,
                "events": [
                    {
                        "timestamp": "2026-12-16T09:00:00Z",
                        "category": "hyperparameter",
                        "change": "immunity 4096 -> 7200",
                        "evidence": "block 0x123",
                    },
                    {
                        "timestamp": "2026-12-16T09:00:00Z",
                        "category": "weights",
                        "change": "commit-reveal enabled",
                        "evidence": "extrinsic 4521-3",
                    },
                ],
            },
        ],
    }


def test_stable_key_ordering():
    digest = build_weekly_digest_json(_events(), week_start=WEEK_START)
    assert list(digest) == [
        "schema_version",
        "week_start",
        "week_end",
        "event_count",
        "subnet_count",
        "categories",
        "subnets",
    ]
    assert list(digest["subnets"][0]) == ["subnet_id", "event_count", "events"]
    assert list(digest["subnets"][0]["events"][0]) == ["timestamp", "category", "change", "evidence"]


def test_output_is_independent_of_input_order():
    events = _events()
    expected = json.dumps(build_weekly_digest_json(events, week_start=WEEK_START))
    assert json.dumps(build_weekly_digest_json(reversed(events), week_start=WEEK_START)) == expected
    assert json.dumps(build_weekly_digest_json(events[1:] + events[:1], week_start=WEEK_START)) == expected


def test_output_is_json_round_trippable():
    digest = build_weekly_digest_json(_events(), week_start=WEEK_START)
    assert json.loads(json.dumps(digest)) == digest


def test_empty_events():
    assert build_weekly_digest_json([], week_start=WEEK_START) == {
        "schema_version": SCHEMA_VERSION,
        "week_start": "2026-12-14",
        "week_end": "2026-12-21",
        "event_count": 0,
        "subnet_count": 0,
        "categories": {},
        "subnets": [],
    }


def test_accepts_generator():
    digest = build_weekly_digest_json((event for event in _events()), week_start=WEEK_START)
    assert digest["event_count"] == 4


def test_week_window_is_half_open():
    events = [
        _event(change="before", timestamp=_ts(13, 23, 59)),
        _event(change="start", timestamp=_ts(14, 0)),
        _event(change="last", timestamp=datetime(2026, 12, 20, 23, 59, 59, tzinfo=timezone.utc)),
        _event(change="end", timestamp=_ts(21, 0)),
    ]
    digest = build_weekly_digest_json(events, week_start=WEEK_START)
    assert [e["change"] for e in digest["subnets"][0]["events"]] == ["start", "last"]
    assert digest["event_count"] == 2


def test_week_end_crosses_year_boundary():
    event = _event(timestamp=datetime(2027, 1, 2, tzinfo=timezone.utc))
    digest = build_weekly_digest_json([event], week_start=date(2026, 12, 28))
    assert digest["week_start"] == "2026-12-28"
    assert digest["week_end"] == "2027-01-04"
    assert digest["event_count"] == 1


def test_non_utc_timestamps_are_normalized_to_utc():
    plus_two = timezone(timedelta(hours=2))
    # 01:00 at +02:00 on the 14th is 23:00 UTC on the 13th: outside the week.
    outside = _event(change="outside", timestamp=_ts(14, 1, tz=plus_two))
    inside = _event(change="inside", timestamp=_ts(15, 1, tz=plus_two))
    digest = build_weekly_digest_json([outside, inside], week_start=WEEK_START)
    assert digest["subnets"][0]["events"] == [
        {
            "timestamp": "2026-12-14T23:00:00Z",
            "category": "hyperparameter",
            "change": "inside",
            "evidence": "block 0xabc",
        }
    ]


def test_duplicate_events_are_collapsed():
    plus_one = timezone(timedelta(hours=1))
    a = _event(timestamp=_ts(15, 12))
    b = _event(category="  HyperParameter ", change=" tempo 360 -> 720 ", timestamp=_ts(15, 13, tz=plus_one))
    digest = build_weekly_digest_json([a, b, a], week_start=WEEK_START)
    assert digest["event_count"] == 1
    assert digest["categories"] == {"hyperparameter": 1}


def test_same_event_on_different_subnets_is_kept():
    digest = build_weekly_digest_json([_event(subnet_id=2), _event(subnet_id=0)], week_start=WEEK_START)
    assert [s["subnet_id"] for s in digest["subnets"]] == [0, 2]
    assert digest["categories"] == {"hyperparameter": 2}


def test_subnets_sorted_numerically():
    events = [_event(subnet_id=n) for n in (10, 2, 100, 1)]
    digest = build_weekly_digest_json(events, week_start=WEEK_START)
    assert [s["subnet_id"] for s in digest["subnets"]] == [1, 2, 10, 100]


def test_event_normalization():
    event = _event(category="  Weights\n", change=" x ", evidence="\tblock 1 ")
    assert event.category == "weights"
    assert event.change == "x"
    assert event.evidence == "block 1"


def test_timestamp_stored_in_utc():
    event = _event(timestamp=_ts(15, 5, tz=timezone(timedelta(hours=-5))))
    assert event.timestamp == _ts(15, 10)
    assert event.timestamp.tzinfo is timezone.utc


def test_subnet_id_bounds():
    assert _event(subnet_id=0).subnet_id == 0
    assert _event(subnet_id=65535).subnet_id == 65535


@pytest.mark.parametrize("subnet_id", [-1, 65536, True, 1.0, "1", None])
def test_invalid_subnet_id(subnet_id):
    with pytest.raises(DigestError, match="subnet_id"):
        _event(subnet_id=subnet_id)


@pytest.mark.parametrize("field", ["category", "change", "evidence"])
@pytest.mark.parametrize("value", ["", "   ", None, 3])
def test_invalid_text_fields(field, value):
    with pytest.raises(DigestError, match=field):
        _event(**{field: value})


@pytest.mark.parametrize("timestamp", [datetime(2026, 12, 15, 12), "2026-12-15T12:00:00Z", date(2026, 12, 15)])
def test_invalid_timestamp(timestamp):
    with pytest.raises(DigestError, match="timestamp"):
        DigestEvent(subnet_id=1, category="c", change="x", evidence="e", timestamp=timestamp)


@pytest.mark.parametrize("week_start", [datetime(2026, 12, 14, tzinfo=timezone.utc), "2026-12-14", None])
def test_invalid_week_start(week_start):
    with pytest.raises(DigestError, match="week_start"):
        build_weekly_digest_json([], week_start=week_start)


def test_week_start_is_keyword_only():
    with pytest.raises(TypeError):
        build_weekly_digest_json([], WEEK_START)


def test_rejects_non_digest_event():
    with pytest.raises(DigestError, match="DigestEvent"):
        build_weekly_digest_json([{"subnet_id": 1}], week_start=WEEK_START)


def test_digest_event_is_frozen():
    event = _event()
    with pytest.raises(AttributeError):
        event.subnet_id = 2


def test_digest_error_is_value_error():
    assert issubclass(DigestError, ValueError)
