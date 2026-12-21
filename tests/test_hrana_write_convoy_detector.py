"""Deterministic unit tests for the Hrana write-lock convoy detector.

All fixtures are synthetic: a public repo replay log looks like any other
event mapping, and nothing here touches SQLite or a gateway. The Graded
checks only rely on the documented behaviour of the pure functions.
"""

import random

import pytest

from subnet_upgrade_radar.hrana_write_convoy_detector import (
    BEGIN_IMMEDIATE,
    DEFAULT_DETECTOR_CONFIG,
    DEFAULT_SIMULATION,
    GATEWAY_503,
    STATUS_HEALTHY,
    STATUS_INSUFFICIENT_DATA,
    STATUS_STALLED,
    BinStats,
    ConvoyDetectorConfig,
    ConvoyReport,
    ConvoySimulation,
    detect_write_convoy,
    render_markdown_report,
    simulate_convoy,
)


def stall_events(count=30, spacing=2.0, first=5.0, latency_ms=5000.0, window=180.0):
    """A textbook convoy: 503s spread across the window, waits pinned at the timeout."""
    times = [first + i * spacing for i in range(count)]
    return {
        GATEWAY_503: list(times),
        BEGIN_IMMEDIATE: [(t, latency_ms) for t in times],
    }


def healthy_events(count=30, window=180.0):
    """Fast, uncontended writes: no 503s and short lock waits."""
    step = window / max(count, 1)
    return {
        GATEWAY_503: [],
        BEGIN_IMMEDIATE: [(i * step, 12.0) for i in range(count)],
    }


# ---------------------------------------------------------------------------
# Empty and insufficient windows
# ---------------------------------------------------------------------------


def test_empty_event_mapping_is_insufficient_data():
    report = detect_write_convoy({})
    assert report.status == STATUS_INSUFFICIENT_DATA
    assert report.convoy_risk == "low"
    assert report.stall_probability == 0.0
    assert report.stalled is False
    assert report.stall_reasons == ("not_enough_503_events",)
    assert report.gateway_503_count == 0
    assert report.begin_immediate_count == 0
    assert report.mean_wait_ms == 0.0
    assert report.max_wait_ms == 0.0
    assert report.first_503_bin is None
    assert report.last_503_bin is None


def test_none_event_lists_are_treated_as_empty():
    report = detect_write_convoy({GATEWAY_503: None, BEGIN_IMMEDIATE: None})
    assert report.status == STATUS_INSUFFICIENT_DATA
    assert report.gateway_503_count == 0


def test_healthy_quiet_window_without_503s_is_insufficient_data():
    report = detect_write_convoy(healthy_events())
    assert report.status == STATUS_INSUFFICIENT_DATA
    assert report.convoy_risk == "low"
    assert report.begin_immediate_count == 30
    assert report.mean_wait_ms == pytest.approx(12.0)
    assert "latency_below_locked_threshold" in report.stall_reasons


def test_any_503_signal_is_enough_to_leave_insufficient_data():
    report = detect_write_convoy({GATEWAY_503: [1.0]})
    assert report.status == STATUS_HEALTHY
    assert report.convoy_risk == "low"
    assert "not_enough_503_events" in report.stall_reasons


def test_lock_pressure_without_503s_is_healthy_not_insufficient():
    report = detect_write_convoy({BEGIN_IMMEDIATE: [(1.0, 3000.0)]})
    assert report.status == STATUS_HEALTHY
    assert report.convoy_risk == "low"
    assert "not_enough_503_events" in report.stall_reasons


def test_fast_latency_without_503s_is_insufficient_data():
    report = detect_write_convoy({BEGIN_IMMEDIATE: [(i, 10.0) for i in range(10)]})
    assert report.status == STATUS_INSUFFICIENT_DATA
    assert report.stall_reasons == (
        "not_enough_503_events",
        "latency_below_locked_threshold",
    )


def test_window_shorter_than_one_bin_is_rejected():
    with pytest.raises(ValueError, match="shorter than one bin"):
        detect_write_convoy({}, window_seconds=0.5)


def test_excessive_bin_count_is_rejected():
    with pytest.raises(ValueError, match="too many bins"):
        detect_write_convoy({}, window_seconds=2_000_000.0)


# ---------------------------------------------------------------------------
# Stall classification
# ---------------------------------------------------------------------------


def test_textbook_convoy_is_stalled_with_high_risk_and_certainty():
    report = detect_write_convoy(stall_events())
    assert report.status == STATUS_STALLED
    assert report.stalled is True
    assert report.convoy_risk == "high"
    assert report.stall_probability == 1.0
    assert report.stall_reasons == ()
    assert report.gateway_503_count == 30
    assert report.begin_immediate_count == 30
    assert report.mean_wait_ms == pytest.approx(5000.0)
    assert report.max_wait_ms == pytest.approx(5000.0)
    assert report.timed_out_count == 30
    assert report.active_bins == 30
    assert report.first_503_bin == 5
    assert report.last_503_bin == 63


def test_stall_just_at_the_thresholds_is_stalled():
    events = {
        GATEWAY_503: [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        BEGIN_IMMEDIATE: [(t, 4000.0) for t in (10.0, 11.0, 12.0, 13.0, 14.0, 15.0)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_STALLED
    assert report.convoy_risk == "high"


def test_stall_requires_enough_503_events():
    events = {
        GATEWAY_503: [10.0, 11.0, 12.0],
        BEGIN_IMMEDIATE: [(t, 5000.0) for t in (10.0, 11.0, 12.0)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.status != STATUS_STALLED
    assert "not_enough_503_events" in report.stall_reasons


def test_stall_requires_sustained_burst_across_bins():
    # All 503s land in a single bin: a spike, not a convoy.
    times = [10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8]
    events = {
        GATEWAY_503: times,
        BEGIN_IMMEDIATE: [(t, 5000.0) for t in times],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.active_bins == 1
    assert "burst_too_sparse" in report.stall_reasons


def test_stall_requires_lock_bound_mean_latency():
    events = {
        GATEWAY_503: [5.0 + i * 2.0 for i in range(30)],
        BEGIN_IMMEDIATE: [(5.0 + i * 2.0, 40.0) for i in range(30)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.mean_wait_ms == pytest.approx(40.0)
    assert "latency_below_locked_threshold" in report.stall_reasons
    assert "peak_wait_below_threshold" in report.stall_reasons


def test_stall_requires_one_long_peak_wait():
    # Mean wait clears the locked threshold, but no single waiter approached
    # the gateway timeout: the lock is busy, not blocking.
    events = {
        GATEWAY_503: [5.0 + i * 2.0 for i in range(30)],
        BEGIN_IMMEDIATE: [(5.0 + i * 2.0, 600.0) for i in range(30)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.max_wait_ms == pytest.approx(600.0)
    assert "peak_wait_below_threshold" in report.stall_reasons


def test_stall_requires_wait_overlap_with_the_burst_span():
    # Long 503 burst, but almost no lock-bound waits: the queue drained
    # between 503s, so the wait overlap over the burst span is tiny.
    events = {
        GATEWAY_503: [5.0 + i * 2.0 for i in range(30)],
        BEGIN_IMMEDIATE: [(5.0, 4000.0), (60.0, 4000.0)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.wait_overlap_ratio < 0.25
    assert "wait_overlap_too_low" in report.stall_reasons


def test_isolated_waits_with_gaps_are_not_a_convoy():
    # High peak waits scattered far apart: the queues empty between samples.
    events = {
        GATEWAY_503: [1.0, 60.0, 120.0, 121.0, 122.0, 123.0],
        BEGIN_IMMEDIATE: [(t, 300.0) for t in (1.0, 60.0, 120.0, 121.0, 122.0, 123.0)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert "wait_overlap_too_low" in report.stall_reasons


def test_stall_without_any_latency_samples_is_healthy():
    events = {GATEWAY_503: [5.0 + i * 2.0 for i in range(30)]}
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.begin_immediate_count == 0
    assert "latency_below_locked_threshold" in report.stall_reasons
    assert "peak_wait_below_threshold" in report.stall_reasons


def test_status_and_risk_are_bounded_strings():
    report = detect_write_convoy(stall_events())
    assert report.status in {STATUS_STALLED, STATUS_HEALTHY, STATUS_INSUFFICIENT_DATA}
    assert report.convoy_risk in {"low", "elevated", "high"}
    assert 0.0 <= report.stall_probability <= 1.0


def test_non_stalled_report_never_claims_certainty():
    report = detect_write_convoy(
        {
            GATEWAY_503: [1.0, 2.0, 4.0],
            BEGIN_IMMEDIATE: [(2.0, 3000.0), (4.0, 4000.0)],
        }
    )
    assert report.status == STATUS_HEALTHY
    assert report.stall_probability < 1.0


def test_near_stall_window_is_graded_elevated_or_high():
    # Clears every criterion except the 503 count by one event.
    events = {
        GATEWAY_503: [10.0, 20.0, 30.0, 40.0, 50.0],
        BEGIN_IMMEDIATE: [(t, 5000.0) for t in (10.0, 20.0, 30.0, 40.0, 50.0)],
    }
    report = detect_write_convoy(events)
    assert report.status == STATUS_HEALTHY
    assert report.convoy_risk in {"elevated", "high"}
    assert report.stall_probability > 0.0


# ---------------------------------------------------------------------------
# Grid mechanics and determinism
# ---------------------------------------------------------------------------


def test_bins_cover_the_window_and_carry_counts():
    report = detect_write_convoy(stall_events(count=10), window_seconds=30.0)
    assert report.n_bins == 30
    assert len(report.bins) == 30
    assert [b.index for b in report.bins] == list(range(30))
    assert report.bins[0].start_seconds == 0.0
    assert report.bins[-1].start_seconds == 29.0
    assert isinstance(report.bins[0], BinStats)
    assert sum(b.gateway_503 for b in report.bins) == report.gateway_503_count
    assert sum(b.begin_immediate for b in report.bins) == report.begin_immediate_count
    first = report.bins[5]
    assert first.gateway_503 == 1
    assert first.begin_immediate == 1
    assert first.total_wait_ms == pytest.approx(5000.0)
    assert first.max_wait_ms == pytest.approx(5000.0)
    assert first.timed_out == 1


def test_events_outside_the_window_are_ignored():
    events = {
        GATEWAY_503: [-5.0, 0.0, 9.0, 10.0, 500.0],
        BEGIN_IMMEDIATE: [(-1.0, 9000.0), (0.0, 10.0), (10.0, 9000.0)],
    }
    report = detect_write_convoy(events, window_seconds=10.0)
    assert report.gateway_503_count == 2
    assert report.begin_immediate_count == 1
    assert report.first_503_bin == 0
    assert report.last_503_bin == 9


def test_sample_past_the_last_boundary_joins_the_last_bin():
    events = {
        GATEWAY_503: [0.0, 9.5],
        BEGIN_IMMEDIATE: [(9.5, 700.0)],
    }
    report = detect_write_convoy(events, window_seconds=10.0)
    assert report.gateway_503_count == 2
    assert report.begin_immediate_count == 1
    assert report.bins[-1].begin_immediate == 1
    assert report.bins[-1].gateway_503 == 1
    assert report.last_503_bin == 9


def test_right_hand_window_edge_is_excluded_half_open():
    events = {
        GATEWAY_503: [0.0, 10.0],
        BEGIN_IMMEDIATE: [(10.0, 700.0)],
    }
    report = detect_write_convoy(events, window_seconds=10.0)
    assert report.gateway_503_count == 1
    assert report.begin_immediate_count == 0
    assert report.first_503_bin == 0
    assert report.last_503_bin == 0


def test_start_seconds_shifts_every_timestamp():
    events = {
        GATEWAY_503: [100.0, 105.0],
        BEGIN_IMMEDIATE: [(100.0, 800.0)],
    }
    report = detect_write_convoy(events, start_seconds=100.0, window_seconds=20.0)
    assert report.gateway_503_count == 2
    assert report.begin_immediate_count == 1
    assert report.first_503_bin == 0
    assert report.last_503_bin == 5
    assert report.bins[0].start_seconds == 100.0
    assert report.bins[-1].start_seconds == 119.0


def test_timestamp_on_the_left_edge_is_included():
    events = {GATEWAY_503: [10.0], BEGIN_IMMEDIATE: [(10.0, 300.0)]}
    report = detect_write_convoy(events, start_seconds=10.0, window_seconds=10.0)
    assert report.gateway_503_count == 1
    assert report.begin_immediate_count == 1
    assert report.first_503_bin == 0
    assert report.bins[0].begin_immediate == 1


def test_report_is_identical_regardless_of_event_order():
    events = stall_events()
    base = detect_write_convoy(events)
    for seed in range(6):
        rng = random.Random(seed)
        gateways = list(events[GATEWAY_503])
        latencies = list(events[BEGIN_IMMEDIATE])
        rng.shuffle(gateways)
        rng.shuffle(latencies)
        report = detect_write_convoy({GATEWAY_503: gateways, BEGIN_IMMEDIATE: latencies})
        assert report == base
        assert render_markdown_report(report) == render_markdown_report(base)


def test_repeated_calls_produce_identical_reports():
    events = stall_events()
    assert detect_write_convoy(events) == detect_write_convoy(events)


def test_window_and_bin_geometry_is_reflected_in_report():
    report = detect_write_convoy({}, window_seconds=10.0,
                                 config=ConvoyDetectorConfig(bin_seconds=2.0))
    assert report.window_seconds == 10.0
    assert report.bin_seconds == 2.0
    assert report.n_bins == 5
    assert report.bins[-1].start_seconds == 8.0


def test_event_forms_are_equivalent():
    as_tuples = {"gateway_503": [1.0, 2.0], "begin_immediate": [(1.0, 300.0)]}
    as_mappings = {
        "gateway_503": [{"t": 1.0}, {"t": 2.0}],
        "begin_immediate": [{"t": 1.0, "latency_ms": 300.0}],
    }
    assert detect_write_convoy(as_tuples) == detect_write_convoy(as_mappings)


# ---------------------------------------------------------------------------
# Config validation and custom thresholds
# ---------------------------------------------------------------------------


def test_default_config_is_importable_and_frozen():
    assert isinstance(DEFAULT_DETECTOR_CONFIG, ConvoyDetectorConfig)
    assert DEFAULT_DETECTOR_CONFIG.bin_seconds == 1.0
    assert DEFAULT_DETECTOR_CONFIG.min_503_count == 6
    with pytest.raises(Exception):
        DEFAULT_DETECTOR_CONFIG.bin_seconds = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name, bad_value",
    [
        ("bin_seconds", 0.0),
        ("bin_seconds", -1.0),
        ("busy_timeout_ms", -1.0),
        ("locked_latency_ms", -1.0),
        ("peak_wait_ms", -1.0),
        ("min_503_count", -1),
        ("min_active_bins_503", -1),
        ("min_active_span_ratio", 1.5),
        ("min_wait_overlap_ratio", 1.5),
    ],
)
def test_config_rejects_out_of_range_values(field_name, bad_value):
    kwargs = {field_name: bad_value}
    with pytest.raises(ValueError):
        ConvoyDetectorConfig(**kwargs)


@pytest.mark.parametrize(
    "field_name, bad_value",
    [
        ("bin_seconds", "1"),
        ("min_503_count", 2.5),
        ("min_active_bins_503", True),
        ("min_active_span_ratio", True),
        ("busy_timeout_ms", float("nan")),
        ("locked_latency_ms", float("inf")),
        ("peak_wait_ms", float("-inf")),
    ],
)
def test_config_rejects_wrong_types_and_non_finite_values(field_name, bad_value):
    kwargs = {field_name: bad_value}
    with pytest.raises((TypeError, ValueError)):
        ConvoyDetectorConfig(**kwargs)


def test_custom_min_503_count_can_turn_a_window_into_a_stall():
    events = stall_events(count=6)
    assert detect_write_convoy(events).status == STATUS_STALLED
    strict = ConvoyDetectorConfig(min_503_count=10)
    assert detect_write_convoy(events, config=strict).status == STATUS_HEALTHY


def test_custom_locked_latency_gates_the_stall():
    events = stall_events(count=30, latency_ms=5000.0)
    permissive = ConvoyDetectorConfig(locked_latency_ms=9000.0, peak_wait_ms=9000.0)
    report = detect_write_convoy(events, config=permissive)
    assert report.status == STATUS_HEALTHY
    assert "latency_below_locked_threshold" in report.stall_reasons


def test_custom_overlap_ratio_can_clear_a_stall():
    # 30 503s but only 5 lock-bound samples: overlap lands strictly between
    # the default 0.25 and a stricter 0.5 threshold.
    events = {
        GATEWAY_503: [5.0 + i * 2.0 for i in range(30)],
        BEGIN_IMMEDIATE: [(5.0 + i * 2.0, 5000.0) for i in range(5)],
    }
    assert detect_write_convoy(events).status == STATUS_STALLED
    strict = ConvoyDetectorConfig(min_wait_overlap_ratio=0.5)
    report = detect_write_convoy(events, config=strict)
    assert report.status == STATUS_HEALTHY
    assert "wait_overlap_too_low" in report.stall_reasons


def test_config_must_be_a_convoy_detector_config():
    with pytest.raises(TypeError):
        detect_write_convoy({}, config=object())


def test_zero_thresholds_accept_a_quiet_window():
    cfg = ConvoyDetectorConfig(
        min_503_count=0,
        min_active_bins_503=0,
        min_active_span_ratio=0.0,
        min_wait_overlap_ratio=0.0,
        locked_latency_ms=0.0,
        peak_wait_ms=0.0,
    )
    report = detect_write_convoy({}, config=cfg)
    assert report.status == STATUS_STALLED


# ---------------------------------------------------------------------------
# Invalid input edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("events", [None, [], "gateway_503", 42])
def test_events_must_be_a_mapping(events):
    with pytest.raises(TypeError):
        detect_write_convoy(events)


@pytest.mark.parametrize("window", [0, -5.0, float("nan"), float("inf")])
def test_window_seconds_must_be_positive_and_finite(window):
    with pytest.raises(ValueError):
        detect_write_convoy({}, window_seconds=window)


@pytest.mark.parametrize("window", ["180", True, None])
def test_window_seconds_must_be_numeric(window):
    with pytest.raises(TypeError):
        detect_write_convoy({}, window_seconds=window)


def test_start_seconds_must_be_numeric_and_finite():
    with pytest.raises(TypeError):
        detect_write_convoy({}, start_seconds="0")
    with pytest.raises(ValueError):
        detect_write_convoy({}, start_seconds=float("nan"))


def test_event_lists_must_be_iterables():
    with pytest.raises(TypeError):
        detect_write_convoy({GATEWAY_503: "abc"})
    with pytest.raises(TypeError):
        detect_write_convoy({GATEWAY_503: 5})
    with pytest.raises(TypeError):
        detect_write_convoy({GATEWAY_503: {GATEWAY_503: 1}})


@pytest.mark.parametrize(
    "gateway_item", ["bad", None, True, [1.0], {"latency_ms": 1.0}, {"t": "x"}, {"t": float("inf")}]
)
def test_malformed_gateway_events_are_rejected(gateway_item):
    with pytest.raises((TypeError, ValueError)):
        detect_write_convoy({GATEWAY_503: [gateway_item]})


@pytest.mark.parametrize(
    "latency_item",
    [
        ("x", 1.0),
        (1.0,),
        (1.0, 2.0, 3.0),
        (1.0, "slow"),
        (1.0, -1.0),
        (1.0, float("nan")),
        {"t": 1.0},
        {"t": 1.0, "latency_ms": None},
        {"t": "x", "latency_ms": 5.0},
        None,
        3.0,
    ],
)
def test_malformed_latency_events_are_rejected(latency_item):
    with pytest.raises((TypeError, ValueError)):
        detect_write_convoy({BEGIN_IMMEDIATE: [latency_item]})


def test_zero_latency_is_valid_and_not_a_timeout():
    report = detect_write_convoy({BEGIN_IMMEDIATE: [(1.0, 0.0), (2.0, 0.0)]})
    assert report.begin_immediate_count == 2
    assert report.timed_out_count == 0
    assert report.mean_wait_ms == 0.0


def test_bool_timestamps_are_rejected():
    with pytest.raises(TypeError):
        detect_write_convoy({GATEWAY_503: [True]})


# ---------------------------------------------------------------------------
# Simulation replay
# ---------------------------------------------------------------------------


def test_simulation_replay_is_classified_stalled():
    sim = simulate_convoy()
    report = detect_write_convoy(
        sim["events"],
        start_seconds=sim["start_seconds"],
        window_seconds=sim["window_seconds"],
    )
    assert sim["dropped"] > 0
    assert report.status == STATUS_STALLED
    assert report.convoy_risk == "high"
    assert report.gateway_503_count == len(sim["events"][GATEWAY_503])
    assert report.begin_immediate_count == len(sim["events"][BEGIN_IMMEDIATE])


def test_simulation_replay_is_deterministic():
    assert simulate_convoy() == simulate_convoy(DEFAULT_SIMULATION)


def test_underloaded_simulation_drains_and_never_stalls():
    spec = ConvoySimulation(writer_service_ms=50.0, request_interval_ms=200.0)
    sim = simulate_convoy(spec)
    report = detect_write_convoy(
        sim["events"],
        start_seconds=sim["start_seconds"],
        window_seconds=sim["window_seconds"],
    )
    assert sim["dropped"] == 0
    assert report.status != STATUS_STALLED
    assert report.gateway_503_count == 0


def test_simulation_output_shape():
    sim = simulate_convoy()
    assert set(sim) == {"events", "start_seconds", "window_seconds", "bins", "dropped"}
    assert set(sim["events"]) == {GATEWAY_503, BEGIN_IMMEDIATE}
    assert sim["bins"] == DEFAULT_SIMULATION.run_segments
    assert sim["window_seconds"] == pytest.approx(
        DEFAULT_SIMULATION.run_segments * DEFAULT_SIMULATION.bin_ms / 1000.0
    )
    for event in sim["events"][GATEWAY_503]:
        assert set(event) == {"t", "latency_ms"}
    for event in sim["events"][BEGIN_IMMEDIATE]:
        assert set(event) == {"t", "latency_ms"}
        assert event["latency_ms"] > 0


def test_simulation_spec_must_be_a_convoy_simulation():
    with pytest.raises(TypeError):
        simulate_convoy(object())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"writer_service_ms": 0.0},
        {"gateway_timeout_ms": -1.0},
        {"request_interval_ms": 0.0},
        {"bin_ms": float("nan")},
        {"run_segments": -1},
        {"warmup_bins": 1.5},
    ],
)
def test_simulation_spec_validation(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ConvoySimulation(**kwargs)


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_markdown_report_contains_the_verdict_and_counts():
    report = detect_write_convoy(stall_events())
    text = render_markdown_report(report)
    assert text.startswith("### Write convoy verdict\n")
    assert text.endswith("\n")
    assert "- **Verdict:** STALLED" in text
    assert "- **Convoy risk:** high" in text
    assert "- **Stall probability:** 1.0000" in text
    assert "- **Gateway 503 events:** 30 across 30 of 180 bins" in text
    assert "- **BEGIN IMMEDIATE samples:** 30 (timed out: 30)" in text
    assert "- **Mean wait:** 5000.0 ms" in text
    assert "- **Wait overlap:** 100.00% of burst span (180.0 s window)" in text
    assert "- **Open checks:**" not in text
    assert "Contour (503 count per bin):" in text
    assert "005 5.0s 503=1 begin=1 wait_ms=5000.0" in text


def test_markdown_report_lists_open_checks_for_healthy_windows():
    report = detect_write_convoy(healthy_events())
    text = render_markdown_report(report)
    assert "- **Verdict:** INSUFFICIENT DATA" in text
    assert "- **Open checks:** not_enough_503_events, latency_below_locked_threshold" in text


def test_markdown_report_is_deterministic():
    report = detect_write_convoy(stall_events())
    assert render_markdown_report(report) == render_markdown_report(report)


def test_markdown_report_escapes_the_heading():
    report = detect_write_convoy(stall_events())
    text = render_markdown_report(report, heading="*convoy* #1 [live]")
    first_line = text.splitlines()[0]
    assert first_line == "### \\*convoy\\* \\#1 \\[live\\]"
    assert "*convoy* #1" not in text


def test_markdown_report_heading_is_single_line():
    report = detect_write_convoy(stall_events())
    text = render_markdown_report(report, heading="line one\nline two")
    assert text.splitlines()[0] == "### line one line two"


def test_markdown_report_blank_heading_falls_back_to_default():
    report = detect_write_convoy(stall_events())
    text = render_markdown_report(report, heading="   ")
    assert text.splitlines()[0] == "### Write convoy verdict"


def test_markdown_report_rejects_bad_arguments():
    report = detect_write_convoy(stall_events())
    with pytest.raises(TypeError):
        render_markdown_report("not a report")
    with pytest.raises(TypeError):
        render_markdown_report(report, heading=5)


def test_markdown_report_has_one_contour_line_per_bin():
    report = detect_write_convoy(stall_events(count=10), window_seconds=30.0)
    text = render_markdown_report(report)
    contour = [line for line in text.splitlines() if line[:3].isdigit()]
    assert len(contour) == report.n_bins


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


def test_stall_fraction_at_least_counts_each_sample():
    report = detect_write_convoy(stall_events(count=10))
    assert report.stall_fraction_at_least(5000.0) == 1.0
    assert report.stall_fraction_at_least(6000.0) == 0.0


def test_stall_fraction_at_least_handles_mixed_waits():
    events = {
        GATEWAY_503: [5.0, 6.0, 7.0, 8.0],
        BEGIN_IMMEDIATE: [(8.0, 200.0), (6.0, 4000.0), (5.0, 100.0), (7.0, 4500.0)],
    }
    report = detect_write_convoy(events)
    # Samples are stored sorted by (t, latency_ms), never in input order.
    assert report.latency_samples_ms == (100.0, 4000.0, 4500.0, 200.0)
    assert report.stall_fraction_at_least(4000.0) == 0.5
    assert report.stall_fraction_at_least(200.0) == 0.75
    assert report.stall_fraction_at_least(0.0) == 1.0


def test_latency_samples_exclude_out_of_window_events():
    events = {
        GATEWAY_503: [1.0],
        BEGIN_IMMEDIATE: [(-5.0, 9000.0), (1.0, 250.0), (999.0, 9000.0)],
    }
    report = detect_write_convoy(events, window_seconds=10.0)
    assert report.latency_samples_ms == (250.0,)
    assert report.begin_immediate_count == 1


def test_stall_fraction_at_least_is_zero_without_samples():
    report = detect_write_convoy({})
    assert report.stall_fraction_at_least(100.0) == 0.0


def test_stall_fraction_at_least_validates_its_argument():
    report = detect_write_convoy(stall_events())
    with pytest.raises(TypeError):
        report.stall_fraction_at_least("100")
    with pytest.raises(ValueError):
        report.stall_fraction_at_least(float("nan"))


def test_report_dataclasses_are_frozen():
    report = detect_write_convoy(stall_events())
    with pytest.raises(Exception):
        report.status = "healthy"  # type: ignore[misc]
    assert isinstance(report, ConvoyReport)
