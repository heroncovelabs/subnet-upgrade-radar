import pytest

from subnet_upgrade_radar.single_flight_cache_hit_report import (
    SIGNATURE,
    analyze_single_flight_cache,
    render_markdown,
)


def _burst_trace():
    return [
        {"key": "subnet:7", "at_ms": 0},
        {"key": "subnet:7", "at_ms": 10},
        {"key": "subnet:7", "at_ms": 50},
        {"key": "subnet:7", "at_ms": 99},
        {"key": "subnet:7", "at_ms": 100},
        {"key": "subnet:7", "at_ms": 1099},
        {"key": "subnet:7", "at_ms": 1100},
        {"key": "subnet:7", "at_ms": 1150},
        {"key": "subnet:1", "at_ms": 5},
    ]


def test_burst_counts_hits_coalesced_and_db_reads():
    report = analyze_single_flight_cache(_burst_trace(), ttl_ms=1000, fetch_latency_ms=100)
    assert report["key_count"] == 2
    assert report["totals"] == {
        "requests": 9,
        "hits": 2,
        "coalesced": 4,
        "db_reads": 3,
        "max_coalesced_per_read": 3,
        "db_reads_without_cache": 9,
        "db_reads_cache_only": 7,
        "db_reads_saved": 6,
        "hit_rate": 0.222222,
        "coalescing_efficiency": 0.571429,
        "db_read_savings_ratio": 0.666667,
    }


def test_per_key_rows_sorted_by_key():
    report = analyze_single_flight_cache(_burst_trace(), ttl_ms=1000, fetch_latency_ms=100)
    assert [row["key"] for row in report["keys"]] == ["subnet:1", "subnet:7"]
    lone, busy = report["keys"]
    assert (lone["requests"], lone["hits"], lone["coalesced"], lone["db_reads"]) == (1, 0, 0, 1)
    assert lone["coalescing_efficiency"] == 0.0
    assert lone["db_read_savings_ratio"] == 0.0
    assert (busy["requests"], busy["hits"], busy["coalesced"], busy["db_reads"]) == (8, 2, 4, 2)
    assert busy["max_coalesced_per_read"] == 3


def test_completion_instant_is_hit_and_expiry_instant_is_miss():
    trace = [{"key": "k", "at_ms": t} for t in (0, 20, 69, 70)]
    report = analyze_single_flight_cache(trace, ttl_ms=50, fetch_latency_ms=20)
    totals = report["totals"]
    assert (totals["hits"], totals["coalesced"], totals["db_reads"]) == (2, 0, 2)


def test_zero_latency_never_coalesces():
    trace = [{"key": "k", "at_ms": 0}] * 5
    totals = analyze_single_flight_cache(trace, ttl_ms=10, fetch_latency_ms=0)["totals"]
    assert (totals["hits"], totals["coalesced"], totals["db_reads"]) == (4, 0, 1)
    assert totals["db_reads_cache_only"] == 1


def test_simultaneous_burst_is_fully_coalesced():
    trace = [{"key": "k", "at_ms": 500}] * 4
    totals = analyze_single_flight_cache(trace, ttl_ms=10, fetch_latency_ms=1)["totals"]
    assert (totals["hits"], totals["coalesced"], totals["db_reads"]) == (0, 3, 1)
    assert totals["coalescing_efficiency"] == 0.75
    assert totals["db_reads_cache_only"] == 4


def test_unsorted_input_is_replayed_in_time_order():
    ordered = _burst_trace()
    shuffled = list(reversed(ordered))
    expected = analyze_single_flight_cache(ordered, ttl_ms=1000, fetch_latency_ms=100)
    assert analyze_single_flight_cache(shuffled, ttl_ms=1000, fetch_latency_ms=100) == expected


def test_empty_trace_reports_zeroes():
    report = analyze_single_flight_cache([], ttl_ms=1, fetch_latency_ms=0)
    assert report["key_count"] == 0
    assert report["keys"] == []
    assert report["totals"]["requests"] == 0
    assert report["totals"]["hit_rate"] == 0.0
    assert "_No requests in trace._" in render_markdown(report)


def test_input_is_not_mutated():
    trace = _burst_trace()
    snapshot = [dict(request) for request in trace]
    analyze_single_flight_cache(trace, ttl_ms=1000, fetch_latency_ms=100)
    assert trace == snapshot


@pytest.mark.parametrize("ttl_ms", [0, -1, 1.5, True, "10", None])
def test_rejects_invalid_ttl(ttl_ms):
    with pytest.raises(ValueError, match="ttl_ms"):
        analyze_single_flight_cache([], ttl_ms=ttl_ms, fetch_latency_ms=0)


@pytest.mark.parametrize("latency", [-1, 2.0, False, "5", None])
def test_rejects_invalid_fetch_latency(latency):
    with pytest.raises(ValueError, match="fetch_latency_ms"):
        analyze_single_flight_cache([], ttl_ms=10, fetch_latency_ms=latency)


@pytest.mark.parametrize("requests", ["abc", b"abc", {"key": "k", "at_ms": 0}, None, 3])
def test_rejects_non_sequence_requests(requests):
    with pytest.raises(TypeError, match="requests must be a list"):
        analyze_single_flight_cache(requests, ttl_ms=10, fetch_latency_ms=0)


def test_rejects_non_mapping_request():
    with pytest.raises(TypeError, match="request 0 must be a mapping"):
        analyze_single_flight_cache([("k", 0)], ttl_ms=10, fetch_latency_ms=0)


@pytest.mark.parametrize(
    ("request_item", "message"),
    [
        ({"at_ms": 0}, "missing 'key'"),
        ({"key": "k"}, "missing 'at_ms'"),
        ({"key": "", "at_ms": 0}, "non-empty string"),
        ({"key": 7, "at_ms": 0}, "non-empty string"),
        ({"key": "k", "at_ms": -1}, "at_ms of request 0"),
        ({"key": "k", "at_ms": 1.0}, "at_ms of request 0"),
        ({"key": "k", "at_ms": True}, "at_ms of request 0"),
    ],
)
def test_rejects_malformed_request(request_item, message):
    with pytest.raises(ValueError, match=message):
        analyze_single_flight_cache([request_item], ttl_ms=10, fetch_latency_ms=0)


def test_markdown_render_is_deterministic_and_signed():
    report = analyze_single_flight_cache(_burst_trace(), ttl_ms=1000, fetch_latency_ms=100)
    markdown = render_markdown(report)
    assert markdown == render_markdown(analyze_single_flight_cache(_burst_trace(), ttl_ms=1000, fetch_latency_ms=100))
    assert markdown.startswith("# Single-flight cache hit report\n")
    assert "- Requests: 9 across 2 keys" in markdown
    assert "- DB reads: 3 (cache only: 7, no cache: 9)" in markdown
    assert "| subnet:7 | 8 | 2 | 4 | 2 | 0.25 | 0.666667 | 0.75 |" in markdown
    assert markdown.endswith(f"-- {SIGNATURE}\n")
    assert SIGNATURE == "The Ormas team"


def test_markdown_escapes_pipe_in_key():
    report = analyze_single_flight_cache([{"key": "a|b", "at_ms": 0}], ttl_ms=10, fetch_latency_ms=0)
    assert "| a\\|b | 1 | 0 | 0 | 1 |" in render_markdown(report)
