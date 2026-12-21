from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext

import pytest

from subnet_upgrade_radar.feeder_cap_pacing_calculator import (
    STATUS_AT_RISK,
    STATUS_EXHAUSTED,
    STATUS_ON_PACE,
    STATUS_OVER_PACE,
    STATUSES,
    calculate_cap_pacing,
    et_day_bounds,
    et_utc_offset,
)

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))
EDT = timezone(timedelta(hours=-4))


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- ET offsets and day bounds ---------------------------------------------


def test_offset_is_est_in_winter_and_edt_in_summer():
    assert et_utc_offset(_utc(2026, 1, 15, 12)) == timedelta(hours=-5)
    assert et_utc_offset(_utc(2026, 7, 15, 12)) == timedelta(hours=-4)


def test_offset_switches_at_spring_forward_instant():
    # 2026-03-08 is the second Sunday of March; 02:00 EST == 07:00 UTC.
    assert et_utc_offset(_utc(2026, 3, 8, 6, 59, 59)) == timedelta(hours=-5)
    assert et_utc_offset(_utc(2026, 3, 8, 7)) == timedelta(hours=-4)


def test_offset_switches_at_fall_back_instant():
    # 2026-11-01 is the first Sunday of November; 02:00 EDT == 06:00 UTC.
    assert et_utc_offset(_utc(2026, 11, 1, 5, 59, 59)) == timedelta(hours=-4)
    assert et_utc_offset(_utc(2026, 11, 1, 6)) == timedelta(hours=-5)


def test_day_bounds_on_regular_winter_day():
    start, reset = et_day_bounds(datetime(2026, 12, 21, 15, 30, tzinfo=EST))
    assert start == _utc(2026, 12, 21, 5)
    assert reset == _utc(2026, 12, 22, 5)


def test_day_bounds_use_et_date_not_utc_date():
    # 02:00 UTC on 2026-07-16 is still 22:00 EDT on 2026-07-15.
    start, reset = et_day_bounds(_utc(2026, 7, 16, 2))
    assert start == _utc(2026, 7, 15, 4)
    assert reset == _utc(2026, 7, 16, 4)


def test_spring_forward_day_is_23_hours():
    start, reset = et_day_bounds(_utc(2026, 3, 8, 12))
    assert start == _utc(2026, 3, 8, 5)
    assert reset == _utc(2026, 3, 9, 4)
    assert reset - start == timedelta(hours=23)


def test_fall_back_day_is_25_hours():
    start, reset = et_day_bounds(_utc(2026, 11, 1, 12))
    assert start == _utc(2026, 11, 1, 4)
    assert reset == _utc(2026, 11, 2, 5)
    assert reset - start == timedelta(hours=25)


def test_exact_midnight_starts_a_new_day():
    start, reset = et_day_bounds(_utc(2026, 12, 21, 5))
    assert start == _utc(2026, 12, 21, 5)
    assert reset == _utc(2026, 12, 22, 5)


# --- pacing ----------------------------------------------------------------


def test_on_pace_report_fields():
    # 06:00 EST: 6h elapsed, 18h remaining, 20/h burn -> 480 projected.
    report = calculate_cap_pacing(1000, 100, 20, datetime(2026, 12, 21, 6, tzinfo=EST))
    assert report.status == STATUS_ON_PACE
    assert report.daily_cap == Decimal("1000")
    assert report.committed == Decimal("120")
    assert report.remaining_budget == Decimal("880")
    assert report.hours_elapsed == Decimal("6")
    assert report.hours_remaining == Decimal("18")
    assert report.burn_rate_per_hour == Decimal("20")
    assert report.allowed_rate_per_hour == Decimal("48.888889")
    assert report.projected_spend == Decimal("480")
    assert report.projected_overrun == Decimal("0")
    assert report.day_start == _utc(2026, 12, 21, 5)
    assert report.reset_at == _utc(2026, 12, 22, 5)


def test_reserved_spend_counts_toward_burn_rate():
    now = datetime(2026, 12, 21, 12, tzinfo=EST)
    settled_only = calculate_cap_pacing(1000, 400, 0, now)
    with_reserved = calculate_cap_pacing(1000, 400, 150, now)
    assert settled_only.status == STATUS_ON_PACE
    assert with_reserved.status == STATUS_OVER_PACE
    assert with_reserved.burn_rate_per_hour == Decimal("45.833333")
    assert with_reserved.projected_spend == Decimal("1100")
    assert with_reserved.projected_overrun == Decimal("100")


def test_at_risk_when_projection_reaches_warn_ratio():
    now = datetime(2026, 12, 21, 12, tzinfo=EST)
    assert calculate_cap_pacing(1000, 450, 0, now).status == STATUS_AT_RISK
    assert calculate_cap_pacing(1000, 449, 0, now).status == STATUS_ON_PACE


def test_projection_exactly_at_cap_is_at_risk_not_over():
    report = calculate_cap_pacing(1000, 500, 0, datetime(2026, 12, 21, 12, tzinfo=EST))
    assert report.projected_spend == Decimal("1000")
    assert report.status == STATUS_AT_RISK


def test_custom_warn_ratio():
    now = datetime(2026, 12, 21, 12, tzinfo=EST)
    assert calculate_cap_pacing(1000, 300, 0, now, warn_ratio="0.5").status == STATUS_AT_RISK
    assert calculate_cap_pacing(1000, 450, 0, now, warn_ratio=1).status == STATUS_ON_PACE


def test_exhausted_when_committed_reaches_cap():
    report = calculate_cap_pacing(1000, 700, 300, datetime(2026, 12, 21, 9, tzinfo=EST))
    assert report.status == STATUS_EXHAUSTED
    assert report.remaining_budget == Decimal("0")
    assert report.allowed_rate_per_hour == Decimal("0")


def test_exhausted_takes_precedence_over_over_pace():
    report = calculate_cap_pacing(100, 150, 0, datetime(2026, 12, 21, 1, tzinfo=EST))
    assert report.status == STATUS_EXHAUSTED
    assert report.projected_overrun > 0


def test_exact_midnight_has_no_burn_rate():
    report = calculate_cap_pacing(1000, 0, 25, datetime(2026, 12, 21, tzinfo=EST))
    assert report.hours_elapsed == Decimal("0")
    assert report.hours_remaining == Decimal("24")
    assert report.burn_rate_per_hour is None
    assert report.projected_spend == Decimal("25")
    assert report.status == STATUS_ON_PACE


def test_spring_forward_day_uses_23_hour_window():
    # 12:00 EDT on 2026-03-08: 11h elapsed, 12h remaining.
    report = calculate_cap_pacing(1000, 440, 0, datetime(2026, 3, 8, 12, tzinfo=EDT))
    assert report.hours_elapsed == Decimal("11")
    assert report.hours_remaining == Decimal("12")
    assert report.projected_spend == Decimal("920")
    assert report.status == STATUS_AT_RISK


def test_fall_back_day_uses_25_hour_window():
    # 12:00 EST on 2026-11-01: 13h elapsed, 12h remaining.
    report = calculate_cap_pacing(1000, 520, 0, datetime(2026, 11, 1, 12, tzinfo=EST))
    assert report.hours_elapsed == Decimal("13")
    assert report.hours_remaining == Decimal("12")
    assert report.projected_spend == Decimal("1000")


def test_same_instant_in_any_zone_gives_same_report():
    local = calculate_cap_pacing(500, 50, 10, datetime(2026, 7, 15, 9, 30, tzinfo=EDT))
    utc = calculate_cap_pacing(500, 50, 10, _utc(2026, 7, 15, 13, 30))
    assert local == utc


def test_fractional_hours_and_rounding_are_exact():
    report = calculate_cap_pacing(
        "100.5", Decimal("1.25"), "0.75", datetime(2026, 12, 21, 0, 20, tzinfo=EST)
    )
    assert report.hours_elapsed == Decimal("0.333333")
    assert report.hours_remaining == Decimal("23.666667")
    assert report.burn_rate_per_hour == Decimal("6")
    assert report.projected_spend == Decimal("144")
    assert report.status == STATUS_OVER_PACE


def test_results_ignore_caller_decimal_context():
    now = datetime(2026, 12, 21, 7, tzinfo=EST)
    baseline = calculate_cap_pacing(1000, "123.456789", 1, now)
    with localcontext() as ctx:
        ctx.prec = 3
        assert calculate_cap_pacing(1000, "123.456789", 1, now) == baseline


def test_report_is_immutable():
    report = calculate_cap_pacing(1000, 1, 1, datetime(2026, 12, 21, 7, tzinfo=EST))
    with pytest.raises(FrozenInstanceError):
        report.status = STATUS_EXHAUSTED  # type: ignore[misc]


def test_statuses_ordered_most_urgent_first():
    assert STATUSES == (STATUS_EXHAUSTED, STATUS_OVER_PACE, STATUS_AT_RISK, STATUS_ON_PACE)


# --- invalid input -----------------------------------------------------------

NOW = datetime(2026, 12, 21, 12, tzinfo=EST)


@pytest.mark.parametrize("value", [1.5, True, None, [1]])
def test_rejects_non_decimal_amount_types(value):
    with pytest.raises(TypeError):
        calculate_cap_pacing(value, 0, 0, NOW)
    with pytest.raises(TypeError):
        calculate_cap_pacing(100, value, 0, NOW)
    with pytest.raises(TypeError):
        calculate_cap_pacing(100, 0, value, NOW)


@pytest.mark.parametrize("value", ["abc", "", "NaN", "Infinity", "-1", Decimal("-0.01")])
def test_rejects_malformed_negative_or_non_finite_amounts(value):
    with pytest.raises(ValueError):
        calculate_cap_pacing(100, value, 0, NOW)


def test_rejects_zero_cap():
    with pytest.raises(ValueError, match="daily_cap must be positive"):
        calculate_cap_pacing(0, 0, 0, NOW)


@pytest.mark.parametrize("ratio", [0, "1.01", "-0.5"])
def test_rejects_warn_ratio_out_of_range(ratio):
    with pytest.raises(ValueError):
        calculate_cap_pacing(100, 0, 0, NOW, warn_ratio=ratio)


def test_rejects_naive_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        calculate_cap_pacing(100, 0, 0, datetime(2026, 12, 21, 12))


def test_rejects_non_datetime_now():
    with pytest.raises(TypeError):
        calculate_cap_pacing(100, 0, 0, "2026-12-21T12:00:00-05:00")  # type: ignore[arg-type]


def test_rejects_dates_before_current_dst_rules():
    with pytest.raises(ValueError, match="2007"):
        et_utc_offset(_utc(2006, 12, 31, 12))
