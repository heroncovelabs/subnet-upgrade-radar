from decimal import Decimal

import pytest

from subnet_upgrade_radar.nitro_idle_duty_cycle_report import (
    SIGNATURE,
    AutoscalerSample,
    DutyCycleReport,
    analyze_duty_cycle,
    render_duty_cycle_markdown,
)

LOG = [
    {"timestamp_s": 0, "running_hosts": 4, "busy_hosts": 2},
    {"timestamp_s": 3600, "running_hosts": 4, "busy_hosts": 0},
    {"timestamp_s": 7200, "running_hosts": 0, "busy_hosts": 0},
]


def test_two_hour_log_totals_and_savings():
    report = analyze_duty_cycle(LOG, "1.50")
    assert report == DutyCycleReport(
        window_hours=Decimal("2.0000"),
        peak_busy_hosts=2,
        busy_host_hours=Decimal("2.0000"),
        running_host_hours=Decimal("8.0000"),
        idle_host_hours=Decimal("6.0000"),
        duty_cycle_pct=Decimal("25.00"),
        idle_waste_cost=Decimal("9.00"),
        min_hot_host_hours=Decimal("3.0000"),
        min_hot_cost=Decimal("4.50"),
        static_pool_size=2,
        static_pool_host_hours=Decimal("4.0000"),
        static_pool_cost=Decimal("6.00"),
        savings=Decimal("1.50"),
        savings_pct=Decimal("25.00"),
    )


def test_sample_order_and_sample_types_do_not_matter():
    shuffled = [LOG[2], AutoscalerSample(**LOG[0]), LOG[1]]
    assert analyze_duty_cycle(shuffled, 3) == analyze_duty_cycle(LOG, Decimal(3))


def test_input_is_not_mutated():
    log = [dict(sample) for sample in reversed(LOG)]
    snapshot = [dict(sample) for sample in log]
    analyze_duty_cycle(log, 1)
    assert log == snapshot


def test_end_s_extends_last_sample():
    report = analyze_duty_cycle([AutoscalerSample(0, 3, 1)], 2, end_s=1800)
    assert report.window_hours == Decimal("0.5000")
    assert report.busy_host_hours == Decimal("0.5000")
    assert report.running_host_hours == Decimal("1.5000")
    assert report.idle_waste_cost == Decimal("2.00")


def test_explicit_static_pool_size_and_bursts_above_pool():
    log = [
        AutoscalerSample(0, 5, 5),
        AutoscalerSample(3600, 3, 0),
        AutoscalerSample(7200, 0, 0),
    ]
    report = analyze_duty_cycle(log, 10, static_pool_size=3)
    assert report.static_pool_size == 3
    # Burst hour needs 5 hosts, quiet hour keeps the pool of 3 warm.
    assert report.static_pool_host_hours == Decimal("8.0000")
    assert report.min_hot_host_hours == Decimal("6.0000")
    assert report.savings == Decimal("20.00")
    assert report.savings_pct == Decimal("25.00")


def test_fully_idle_log_has_zero_duty_cycle_and_no_static_pool():
    log = [AutoscalerSample(0, 2, 0), AutoscalerSample(3600, 2, 0)]
    report = analyze_duty_cycle(log, 1)
    assert report.duty_cycle_pct == Decimal("0.00")
    assert report.peak_busy_hosts == 0
    assert report.static_pool_cost == Decimal("0.00")
    # min_hot=1 keeps one host hot, so it costs more than an empty pool.
    assert report.min_hot_cost == Decimal("1.00")
    assert report.savings == Decimal("-1.00")
    assert report.savings_pct is None


def test_nothing_running_reports_no_duty_cycle():
    log = [AutoscalerSample(0, 0, 0), AutoscalerSample(60, 0, 0)]
    report = analyze_duty_cycle(log, 0)
    assert report.duty_cycle_pct is None
    assert report.idle_host_hours == Decimal("0.0000")


def test_rounding_is_half_to_even():
    # 18 host-seconds at 1 per hour cost exactly 0.005, which rounds down to even.
    log = [AutoscalerSample(0, 18, 18), AutoscalerSample(1, 0, 0)]
    report = analyze_duty_cycle(log, "1")
    assert report.busy_host_hours == Decimal("0.0050")
    assert report.min_hot_cost == Decimal("0.00")
    # 54 host-seconds cost exactly 0.015, which rounds up to even.
    log = [AutoscalerSample(0, 54, 54), AutoscalerSample(1, 0, 0)]
    assert analyze_duty_cycle(log, "1").min_hot_cost == Decimal("0.02")


def test_one_third_duty_cycle_is_quantized():
    log = [AutoscalerSample(0, 3, 1), AutoscalerSample(3600, 0, 0)]
    report = analyze_duty_cycle(log, 1)
    assert report.duty_cycle_pct == Decimal("33.33")


@pytest.mark.parametrize(
    "samples, kwargs, error",
    [
        ([], {}, ValueError),
        ([AutoscalerSample(0, 1, 1)], {}, ValueError),
        ([AutoscalerSample(0, 1, 1), AutoscalerSample(0, 2, 1)], {}, ValueError),
        ([AutoscalerSample(5, 1, 1)], {"end_s": 5}, ValueError),
        ([AutoscalerSample(0, 1, 1)], {"end_s": 10, "static_pool_size": -1}, ValueError),
        ([AutoscalerSample(0, 1, 1)], {"end_s": 10.0}, TypeError),
        ([AutoscalerSample(0, 1, 1)], {"end_s": 10, "static_pool_size": True}, TypeError),
        ([{"timestamp_s": 0, "running_hosts": 1}], {"end_s": 10}, ValueError),
        ([(0, 1, 1)], {"end_s": 10}, TypeError),
        ({"timestamp_s": 0}, {}, TypeError),
        ("public repo", {}, TypeError),
    ],
)
def test_invalid_logs_are_rejected(samples, kwargs, error):
    with pytest.raises(error):
        analyze_duty_cycle(samples, 1, **kwargs)


@pytest.mark.parametrize(
    "rate, error",
    [
        (1.5, TypeError),
        (True, TypeError),
        (None, TypeError),
        ("-1", ValueError),
        ("abc", ValueError),
        ("NaN", ValueError),
        (Decimal("Infinity"), ValueError),
        (-2, ValueError),
    ],
)
def test_invalid_rates_are_rejected(rate, error):
    with pytest.raises(error):
        analyze_duty_cycle(LOG, rate)


@pytest.mark.parametrize(
    "fields, error",
    [
        ((0, 1, 2), ValueError),
        ((-1, 1, 1), ValueError),
        ((0, -1, 0), ValueError),
        ((0, 1.0, 1), TypeError),
        ((False, 1, 1), TypeError),
        (("0", 1, 1), TypeError),
    ],
)
def test_invalid_samples_are_rejected(fields, error):
    with pytest.raises(error):
        AutoscalerSample(*fields)


def test_markdown_report_is_graded_and_signed():
    text = render_duty_cycle_markdown(analyze_duty_cycle(LOG, "1.50"))
    assert text.startswith("## Graded report: Nitro idle duty cycle\n")
    assert "| Duty cycle | 25.00% |" in text
    assert "| Idle waste cost | 9.00 |" in text
    assert "| Static warm pool (2) cost | 6.00 |" in text
    assert "| Savings of min_hot=1 | 1.50 (25.00%) |" in text
    assert text.endswith(f"-- {SIGNATURE}\n")
    assert SIGNATURE == "The Ormas team"


def test_markdown_reports_missing_percentages_as_na():
    log = [AutoscalerSample(0, 0, 0), AutoscalerSample(60, 0, 0)]
    text = render_duty_cycle_markdown(analyze_duty_cycle(log, 1), title="private repo pool")
    assert "## Graded report: private repo pool" in text
    assert "| Duty cycle | n/a |" in text
    assert "| Savings of min_hot=1 | -0.02 (n/a) |" in text


def test_markdown_rejects_non_reports():
    with pytest.raises(TypeError):
        render_duty_cycle_markdown({"busy_host_hours": 1})


def test_output_is_deterministic():
    first = render_duty_cycle_markdown(analyze_duty_cycle(LOG, "2"))
    second = render_duty_cycle_markdown(analyze_duty_cycle(list(reversed(LOG)), "2"))
    assert first == second
