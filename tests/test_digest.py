from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.digest import build_weekly_digest, render_digest_markdown

START = "2026-12-07T00:00:00Z"
END = "2026-12-13T23:59:59Z"

EVENTS = [
    {"timestamp_utc": "2026-12-07T00:00:00Z", "severity": "critical", "netuid": 19},
    {"timestamp_utc": "2026-12-09T12:30:00Z", "severity": "high", "netuid": 1},
    {"timestamp_utc": "2026-12-10T08:00:00Z", "severity": "LOW ", "netuid": 19},
    {"timestamp_utc": "2026-12-11T09:15:00+00:00", "severity": "medium"},
    {"timestamp_utc": "2026-12-13T23:59:59Z", "severity": "high", "netuid": 3},
    {"timestamp_utc": "2026-12-06T23:59:59Z", "severity": "critical", "netuid": 7},
    {"timestamp_utc": "2026-12-14T00:00:00Z", "severity": "low", "netuid": 2},
]


def _digest(events=EVENTS, start=START, end=END):
    return build_weekly_digest(events, window_start=start, window_end=end)


def test_happy_path_aggregates_events_in_window():
    assert _digest() == {
        "window_start": START,
        "window_end": END,
        "total_events": 5,
        "severity_counts": {"critical": 1, "high": 2, "medium": 1, "low": 1},
        "affected_netuids": [1, 3, 19],
        "netuids": [
            {
                "netuid": 1,
                "total_events": 1,
                "severity_counts": {"critical": 0, "high": 1, "medium": 0, "low": 0},
            },
            {
                "netuid": 3,
                "total_events": 1,
                "severity_counts": {"critical": 0, "high": 1, "medium": 0, "low": 0},
            },
            {
                "netuid": 19,
                "total_events": 2,
                "severity_counts": {"critical": 1, "high": 0, "medium": 0, "low": 1},
            },
        ],
    }


def test_window_bounds_are_inclusive():
    events = [
        {"timestamp_utc": START, "severity": "low", "netuid": 1},
        {"timestamp_utc": END, "severity": "low", "netuid": 2},
    ]
    assert _digest(events)["affected_netuids"] == [1, 2]


def test_events_just_outside_window_are_excluded():
    events = [
        {"timestamp_utc": "2026-12-06T23:59:59Z", "severity": "high", "netuid": 1},
        {"timestamp_utc": "2026-12-14T00:00:00Z", "severity": "high", "netuid": 2},
    ]
    digest = _digest(events)
    assert digest["total_events"] == 0
    assert digest["affected_netuids"] == []


def test_order_of_events_does_not_change_digest():
    assert _digest(list(reversed(EVENTS))) == _digest()
    assert _digest(iter(EVENTS)) == _digest()


def test_empty_events_yield_zero_counts():
    digest = _digest([])
    assert digest["total_events"] == 0
    assert digest["severity_counts"] == {"critical": 0, "high": 0, "medium": 0, "low": 0}
    assert digest["netuids"] == []


def test_datetime_inputs_and_offsets_are_normalized_to_utc():
    plus_two = timezone(timedelta(hours=2))
    events = [
        # 2026-12-07T00:30:00Z expressed in +02:00.
        {"timestamp_utc": "2026-12-07T02:30:00+02:00", "severity": "high", "netuid": 4},
        # 2026-12-06T23:00:00Z: outside the window despite the local date.
        {"timestamp_utc": datetime(2026, 12, 7, 1, 0, tzinfo=plus_two), "severity": "low", "netuid": 5},
        # Naive datetimes are treated as UTC.
        {"timestamp_utc": datetime(2026, 12, 8, 0, 0), "severity": "low", "netuid": 6},
    ]
    digest = build_weekly_digest(
        events,
        window_start=datetime(2026, 12, 7, tzinfo=timezone.utc),
        window_end=datetime(2026, 12, 9, 2, 0, tzinfo=plus_two),
    )
    assert digest["window_start"] == "2026-12-07T00:00:00Z"
    assert digest["window_end"] == "2026-12-09T00:00:00Z"
    assert digest["affected_netuids"] == [4, 6]


def test_event_without_netuid_counts_in_totals_only():
    digest = _digest([{"timestamp_utc": "2026-12-08T00:00:00Z", "severity": "medium", "netuid": None}])
    assert digest["total_events"] == 1
    assert digest["severity_counts"]["medium"] == 1
    assert digest["affected_netuids"] == []


def test_single_instant_window():
    events = [{"timestamp_utc": START, "severity": "critical", "netuid": 0}]
    assert _digest(events, START, START)["affected_netuids"] == [0]


def test_inverted_window_is_rejected():
    with pytest.raises(ValueError, match="window_start"):
        _digest([], END, START)


@pytest.mark.parametrize("bad", ["not-a-date", "", 1733500000, None])
def test_invalid_window_bound_is_rejected(bad):
    with pytest.raises(ValueError, match="window_end"):
        _digest([], START, bad)


@pytest.mark.parametrize(
    ("event", "match"),
    [
        ("not a mapping", "event #0 must be a mapping"),
        ({"severity": "low"}, "event #0 timestamp_utc"),
        ({"timestamp_utc": "yesterday", "severity": "low"}, "event #0 timestamp_utc"),
        ({"timestamp_utc": START}, "event #0 severity"),
        ({"timestamp_utc": START, "severity": "info"}, "event #0 severity"),
        ({"timestamp_utc": START, "severity": "low", "netuid": -1}, "event #0 netuid"),
        ({"timestamp_utc": START, "severity": "low", "netuid": 65536}, "event #0 netuid"),
        ({"timestamp_utc": START, "severity": "low", "netuid": True}, "event #0 netuid"),
        ({"timestamp_utc": START, "severity": "low", "netuid": "1"}, "event #0 netuid"),
    ],
)
def test_malformed_events_are_rejected(event, match):
    with pytest.raises(ValueError, match=match):
        _digest([event])


def test_malformed_event_outside_window_is_still_rejected():
    with pytest.raises(ValueError, match="severity"):
        _digest([{"timestamp_utc": "2020-01-01T00:00:00Z", "severity": "bogus"}])


def test_render_markdown_happy_path():
    assert render_digest_markdown(_digest()) == (
        "# Weekly Subnet Upgrade Digest\n"
        "\n"
        "Window: 2026-12-07T00:00:00Z to 2026-12-13T23:59:59Z\n"
        "\n"
        "## Severity summary\n"
        "\n"
        "| Severity | Count |\n"
        "| --- | ---: |\n"
        "| critical | 1 |\n"
        "| high | 2 |\n"
        "| medium | 1 |\n"
        "| low | 1 |\n"
        "| **total** | 5 |\n"
        "\n"
        "## Affected subnets\n"
        "\n"
        "| Netuid | Total | Critical | High | Medium | Low |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| 1 | 1 | 0 | 1 | 0 | 0 |\n"
        "| 3 | 1 | 0 | 1 | 0 | 0 |\n"
        "| 19 | 2 | 1 | 0 | 0 | 1 |\n"
    )


def test_render_markdown_without_affected_subnets():
    markdown = render_digest_markdown(_digest([]))
    assert "| **total** | 0 |\n" in markdown
    assert markdown.endswith("## Affected subnets\n\n_No subnets affected in this window._\n")
    assert "| Netuid |" not in markdown


def test_render_markdown_is_deterministic():
    assert render_digest_markdown(_digest()) == render_digest_markdown(_digest(list(reversed(EVENTS))))
