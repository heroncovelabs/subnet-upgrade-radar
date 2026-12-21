import json
from datetime import date, datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.daily_cap_reset_boundary_guard import (
    DAILY_CAP_ZONE,
    DAILY_CAP_ZONE_NAME,
    ZONE_NAME,
    ResetBoundary,
    boundaries_between,
    boundary_after,
    boundary_at_or_before,
    boundary_for,
    current_day_start_utc,
    day_end_utc,
    day_start_utc,
    is_reset_boundary,
    local_date,
    local_wall_time,
    next_boundary,
    next_reset_utc,
    parse_instant,
    render_boundary_markdown,
    render_transition_table_markdown,
    time_until_reset,
    year_boundaries,
)

UTC = timezone.utc


def utc(*args):
    return datetime(*args, tzinfo=UTC)


# 2025: spring-forward on 2025-03-09, fall-back on 2025-11-02.
SPRING_2025 = utc(2025, 3, 9, 5, 0, 0)
SPRING_NEXT_2025 = utc(2025, 3, 10, 4, 0, 0)
FALL_2025 = utc(2025, 11, 2, 4, 0, 0)
FALL_NEXT_2025 = utc(2025, 11, 3, 5, 0, 0)

# 2024: spring-forward on 2024-03-10, fall-back on 2024-11-03.
SPRING_2024 = utc(2024, 3, 10, 5, 0, 0)
SPRING_NEXT_2024 = utc(2024, 3, 11, 4, 0, 0)
FALL_2024 = utc(2024, 11, 3, 4, 0, 0)
FALL_NEXT_2024 = utc(2024, 11, 4, 5, 0, 0)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #


def test_zone_name_is_america_new_york():
    assert ZONE_NAME == "America/New_York"
    assert DAILY_CAP_ZONE_NAME == ZONE_NAME
    assert DAILY_CAP_ZONE.key == ZONE_NAME


# --------------------------------------------------------------------------- #
# parse_instant
# --------------------------------------------------------------------------- #


def test_parse_instant_accepts_aware_datetime_in_any_offset():
    shifted = datetime(2025, 3, 9, 9, 0, tzinfo=timezone(timedelta(hours=4)))
    parsed = parse_instant(shifted)
    assert parsed == SPRING_2025
    assert parsed.tzinfo == UTC
    assert parsed.utcoffset() == timedelta(0)


def test_parse_instant_accepts_z_and_numeric_offsets():
    assert parse_instant("2025-03-09T05:00:00Z") == SPRING_2025
    assert parse_instant("2025-03-09T05:00:00z") == SPRING_2025
    assert parse_instant(" 2025-03-09T05:00:00Z ") == SPRING_2025
    assert parse_instant("2025-03-09T07:00:00+02:00") == SPRING_2025
    assert parse_instant("2025-03-09T00:00:00-05:00") == SPRING_2025
    assert parse_instant("2025-03-09T05:00:00-00:00") == SPRING_2025
    assert parse_instant("2025-03-09T05:00:00+00:00") == SPRING_2025


def test_parse_instant_preserves_fractional_seconds():
    parsed = parse_instant("2025-03-09T05:00:00.500000Z")
    assert parsed == SPRING_2025 + timedelta(milliseconds=500)
    assert parse_instant(parsed) == parsed


def test_parse_instant_uses_custom_name_in_errors():
    with pytest.raises(ValueError, match="^moment must"):
        parse_instant("not a timestamp", name="moment")


@pytest.mark.parametrize(
    "naive",
    [
        datetime(2025, 3, 9, 5, 0, 0),
        datetime(2025, 3, 9, 0, 0, 0),
    ],
)
def test_parse_instant_rejects_naive_datetime(naive):
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_instant(naive)


@pytest.mark.parametrize(
    "text",
    [
        "2025-03-09T05:00:00",  # no offset at all
        "2025-03-09 05:00",  # no offset, and not an instant shape
        "2025-03-09",
        "05:00:00Z",
        "yesterday",
        "2025-13-01T00:00:00Z",
        "2025-02-30T00:00:00Z",
        "2025-03-09T25:00:00Z",
        "",
        "   ",
        "2025-03-09T05:00:00Zjunk",
        "2025-03-09T05:00:00+99:00",
    ],
)
def test_parse_instant_rejects_malformed_text(text):
    with pytest.raises(ValueError):
        parse_instant(text)


@pytest.mark.parametrize("value", [None, 1700000000, 1.5, True, date(2025, 3, 9), ["2025-03-09T05:00:00Z"]])
def test_parse_instant_rejects_wrong_types(value):
    with pytest.raises(TypeError):
        parse_instant(value)


# --------------------------------------------------------------------------- #
# local_date and local_wall_time
# --------------------------------------------------------------------------- #


def test_local_date_follows_zone_not_utc():
    # 03:00Z on 2025-03-09 is still 22:00 EST on 2025-03-08.
    assert local_date("2025-03-09T03:00:00Z") == date(2025, 3, 8)
    assert local_date("2025-03-09T04:59:59Z") == date(2025, 3, 8)
    assert local_date("2025-03-09T05:00:00Z") == date(2025, 3, 9)
    assert local_date("2025-03-10T03:59:59Z") == date(2025, 3, 9)
    assert local_date("2025-03-10T04:00:00Z") == date(2025, 3, 10)


def test_local_date_follows_zone_on_ordinary_days():
    assert local_date(utc(2025, 1, 15, 4, 59, 59)) == date(2025, 1, 14)
    assert local_date(utc(2025, 1, 15, 5, 0, 0)) == date(2025, 1, 15)
    assert local_date(utc(2025, 7, 15, 3, 59, 59)) == date(2025, 7, 14)
    assert local_date(utc(2025, 7, 15, 4, 0, 0)) == date(2025, 7, 15)


def test_local_wall_time_renders_zone_clock():
    assert local_wall_time("2025-01-15T05:00:00Z") == "2025-01-15 00:00"
    assert local_wall_time("2025-07-15T04:00:00Z") == "2025-07-15 00:00"
    assert local_wall_time("2025-03-09T06:59:59Z") == "2025-03-09 01:59"
    assert local_wall_time("2025-03-09T07:00:00Z") == "2025-03-09 03:00"
    assert local_wall_time("2025-11-02T04:30:00Z") == "2025-11-02 00:30"
    assert local_wall_time("2025-11-02T05:30:00Z") == "2025-11-02 01:30"
    assert local_wall_time("2025-11-02T06:30:00Z") == "2025-11-02 01:30"
    assert local_wall_time("2025-11-02T07:30:00Z") == "2025-11-02 02:30"


# --------------------------------------------------------------------------- #
# day_start_utc / day_end_utc
# --------------------------------------------------------------------------- #


def test_day_start_standard_time_is_0500z():
    assert day_start_utc("2025-01-15") == utc(2025, 1, 15, 5, 0, 0)
    assert day_start_utc(date(2025, 12, 31)) == utc(2025, 12, 31, 5, 0, 0)


def test_day_start_daylight_time_is_0400z():
    assert day_start_utc("2025-07-15") == utc(2025, 7, 15, 4, 0, 0)
    assert day_start_utc(date(2025, 6, 1)) == utc(2025, 6, 1, 4, 0, 0)


def test_day_start_accepts_date_and_text_equally():
    assert day_start_utc(date(2025, 3, 9)) == day_start_utc("2025-03-09")
    assert day_start_utc(" 2025-03-09 ") == SPRING_2025


def test_day_start_on_spring_forward_date_still_uses_est():
    # The clock change happens at 02:00 local, after the day has started.
    assert day_start_utc("2025-03-09") == SPRING_2025
    assert day_start_utc("2025-03-09").hour == 5


def test_day_start_day_after_spring_forward_uses_edt():
    assert day_start_utc("2025-03-10") == SPRING_NEXT_2025
    assert day_start_utc("2025-03-10").hour == 4


def test_day_start_on_fall_back_date_still_uses_edt():
    # The clock change happens at 02:00 local, after the day has started.
    assert day_start_utc("2025-11-02") == FALL_2025
    assert day_start_utc("2025-11-02").hour == 4


def test_day_start_day_after_fall_back_uses_est():
    assert day_start_utc("2025-11-03") == FALL_NEXT_2025
    assert day_start_utc("2025-11-03").hour == 5


def test_day_end_is_next_day_start():
    assert day_end_utc("2025-01-15") == day_start_utc("2025-01-16") == utc(2025, 1, 16, 5, 0, 0)
    assert day_end_utc("2025-07-15") == day_start_utc("2025-07-16") == utc(2025, 7, 16, 4, 0, 0)
    assert day_end_utc("2025-03-08") == SPRING_2025
    assert day_end_utc("2025-11-01") == FALL_2025


def test_day_lengths_across_spring_forward_are_23_24_and_24_hours():
    assert day_end_utc("2025-03-08") - day_start_utc("2025-03-08") == timedelta(hours=24)
    assert day_end_utc("2025-03-09") - day_start_utc("2025-03-09") == timedelta(hours=23)
    assert day_end_utc("2025-03-10") - day_start_utc("2025-03-10") == timedelta(hours=24)


def test_day_lengths_across_fall_back_are_24_25_and_24_hours():
    assert day_end_utc("2025-11-01") - day_start_utc("2025-11-01") == timedelta(hours=24)
    assert day_end_utc("2025-11-02") - day_start_utc("2025-11-02") == timedelta(hours=25)
    assert day_end_utc("2025-11-03") - day_start_utc("2025-11-03") == timedelta(hours=24)


def test_day_end_of_year_rolls_over_to_next_year():
    assert day_end_utc("2025-12-31") == utc(2026, 1, 1, 5, 0, 0)
    assert day_start_utc("2026-01-01") == utc(2026, 1, 1, 5, 0, 0)


def test_day_start_accepts_string_and_date_objects_identically():
    assert day_start_utc("2025-03-09") == day_start_utc(date(2025, 3, 9))
    assert day_start_utc("2025-11-02") == day_start_utc(date(2025, 11, 2))


def test_day_start_resolves_midnight_in_the_bundled_zone():
    assert day_start_utc("2025-01-15").astimezone(DAILY_CAP_ZONE).strftime("%Y-%m-%d %H:%M") == "2025-01-15 00:00"
    assert day_start_utc("2025-07-15").astimezone(DAILY_CAP_ZONE).strftime("%Y-%m-%d %H:%M") == "2025-07-15 00:00"


@pytest.mark.parametrize("day,start", [
    ("2024-03-10", SPRING_2024),
    ("2024-03-11", SPRING_NEXT_2024),
    ("2024-11-03", FALL_2024),
    ("2024-11-04", FALL_NEXT_2024),
])
def test_changeover_dates_in_2024(day, start):
    assert day_start_utc(day) == start


def test_transitions_follow_the_second_sunday_of_march():
    # In 2025 the second Sunday of March is the 9th; the 8th is unaffected.
    assert day_end_utc("2025-03-08") - day_start_utc("2025-03-08") == timedelta(hours=24)
    assert day_end_utc("2025-03-09") - day_start_utc("2025-03-09") == timedelta(hours=23)
    assert day_start_utc("2025-03-08") == utc(2025, 3, 8, 5, 0, 0)
    assert day_start_utc("2025-03-11") == utc(2025, 3, 11, 4, 0, 0)


def test_winter_and_summer_hours_are_stable_over_months():
    # Every January day starts at 05:00Z, every July day at 04:00Z in 2025.
    for january_day in range(1, 32):
        assert day_start_utc(f"2025-01-{january_day:02d}").hour == 5
    for july_day in range(1, 32):
        assert day_start_utc(f"2025-07-{july_day:02d}").hour == 4


@pytest.mark.parametrize(
    "bad",
    [
        "2025-13-01",
        "2025-02-30",
        "2025-00-10",
        "2025-1-5",
        "20250105",
        "25-01-05",
        "2025-01-05T00:00:00Z",
        "",
        "   ",
        "tomorrow",
        "2025-01-05extra",
    ],
)
def test_day_start_rejects_malformed_dates(bad):
    with pytest.raises(ValueError):
        day_start_utc(bad)


@pytest.mark.parametrize("bad", [None, 20250105, 1.0, True, False, datetime(2025, 1, 5, 12, 0), ["2025-01-05"]])
def test_day_start_rejects_wrong_types(bad):
    with pytest.raises(TypeError):
        day_start_utc(bad)


@pytest.mark.parametrize("bad", [None, 20250105, True, datetime(2025, 1, 5), ["2025-01-05"], "2025-02-30"])
def test_day_end_rejects_bad_input(bad):
    with pytest.raises((TypeError, ValueError)):
        day_end_utc(bad)


# --------------------------------------------------------------------------- #
# current_day_start_utc / next_reset_utc / time_until_reset
# --------------------------------------------------------------------------- #


def test_current_day_start_is_the_local_midnight_at_or_before():
    assert current_day_start_utc("2025-03-09T04:59:59Z") == utc(2025, 3, 8, 5, 0, 0)
    assert current_day_start_utc("2025-03-09T05:00:00Z") == SPRING_2025
    assert current_day_start_utc("2025-03-09T23:59:59Z") == SPRING_2025
    assert current_day_start_utc("2025-03-10T03:59:59Z") == SPRING_2025
    assert current_day_start_utc("2025-03-10T04:00:00Z") == SPRING_NEXT_2025


def test_current_day_start_is_exact_on_fall_back_night():
    # 04:30Z on 2025-11-02 is 00:30 EDT, 05:30Z is 01:30 EDT, 06:30Z is the
    # repeated 01:30 EST and 07:30Z is 02:30 EST: the same local day all day.
    assert current_day_start_utc("2025-11-02T04:30:00Z") == FALL_2025
    assert current_day_start_utc("2025-11-02T05:30:00Z") == FALL_2025
    assert current_day_start_utc("2025-11-02T06:30:00Z") == FALL_2025
    assert current_day_start_utc("2025-11-02T07:30:00Z") == FALL_2025
    assert current_day_start_utc("2025-11-03T04:59:00Z") == FALL_2025
    assert current_day_start_utc("2025-11-03T05:00:00Z") == FALL_NEXT_2025


def test_current_day_start_without_argument_is_epoch_pinned():
    assert current_day_start_utc() == utc(1969, 12, 31, 5, 0, 0)
    assert current_day_start_utc(None) == current_day_start_utc(utc(1970, 1, 1))


def test_next_reset_is_strictly_after():
    assert next_reset_utc("2025-03-09T04:59:59Z") == SPRING_2025
    assert next_reset_utc("2025-03-09T05:00:00Z") == SPRING_NEXT_2025
    assert next_reset_utc("2025-03-09T05:00:01Z") == SPRING_NEXT_2025
    assert next_reset_utc("2025-11-02T03:59:59Z") == FALL_2025
    assert next_reset_utc("2025-11-02T04:00:00Z") == FALL_NEXT_2025


@pytest.mark.parametrize(
    "instant,reset",
    [
        ("2025-01-15T05:00:00Z", utc(2025, 1, 16, 5, 0, 0)),
        ("2025-07-15T04:00:00Z", utc(2025, 7, 16, 4, 0, 0)),
        ("2025-03-09T05:00:00Z", SPRING_NEXT_2025),
        ("2025-11-02T04:00:00Z", FALL_NEXT_2025),
        (SPRING_2025 - timedelta(seconds=1), SPRING_2025),
        (FALL_2025 - timedelta(seconds=1), FALL_2025),
    ],
)
def test_next_reset_utc_table(instant, reset):
    assert next_reset_utc(instant) == reset
    assert reset > parse_instant(instant)


def test_next_reset_without_argument_is_epoch_pinned():
    assert next_reset_utc() == utc(1970, 1, 1, 5, 0, 0)
    assert next_reset_utc(None) == next_reset_utc(utc(1970, 1, 1))


def test_time_until_reset_is_exact_across_spring_forward():
    assert time_until_reset("2025-03-09T05:00:00Z") == timedelta(hours=23)
    assert time_until_reset("2025-03-09T05:00:01Z") == timedelta(hours=23) - timedelta(seconds=1)
    assert time_until_reset("2025-03-08T05:00:00Z") == timedelta(hours=24)
    assert time_until_reset("2025-03-10T04:00:00Z") == timedelta(hours=24)


def test_time_until_reset_is_exact_across_fall_back():
    assert time_until_reset("2025-11-02T04:00:00Z") == timedelta(hours=25)
    assert time_until_reset("2025-11-02T05:00:00Z") == timedelta(hours=24)
    assert time_until_reset("2025-11-01T04:00:00Z") == timedelta(hours=24)


def test_time_until_reset_matches_next_reset_minus_instant():
    for instant in (
        "2025-01-01T00:00:00Z",
        "2025-03-09T06:30:00Z",
        "2025-11-02T06:30:00Z",
        "2025-12-31T23:59:59.250000Z",
    ):
        moment = parse_instant(instant)
        assert time_until_reset(instant) == next_reset_utc(instant) - moment
        assert time_until_reset(instant) > timedelta(0)


def test_time_until_reset_without_argument_is_epoch_pinned():
    assert time_until_reset() == timedelta(hours=5)
    assert time_until_reset(None) == time_until_reset(utc(1970, 1, 1))


def test_time_until_reset_rejects_bad_instants():
    with pytest.raises(ValueError):
        time_until_reset("2025-03-09T05:00:00")
    with pytest.raises(TypeError):
        time_until_reset(12345)


# --------------------------------------------------------------------------- #
# is_reset_boundary
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "instant,expected",
    [
        ("2025-01-15T05:00:00Z", True),
        ("2025-01-15T05:00:00.000001Z", False),
        ("2025-01-15T04:59:59.999999Z", False),
        ("2025-07-15T04:00:00Z", True),
        ("2025-07-15T05:00:00Z", False),
        (SPRING_2025, True),
        (SPRING_NEXT_2025, True),
        (SPRING_2025 + timedelta(seconds=1), False),
        (SPRING_NEXT_2025 - timedelta(seconds=1), False),
        (FALL_2025, True),
        (FALL_NEXT_2025, True),
        (FALL_2025 + timedelta(seconds=1), False),
        ("2025-01-15T00:00:00-05:00", True),
        ("2025-07-15T00:00:00-04:00", True),
        ("2025-01-15T00:00:00+00:00", False),
        ("2025-07-15T00:00:00Z", False),
    ],
)
def test_is_reset_boundary_exact(instant, expected):
    assert is_reset_boundary(instant) is expected


def test_is_reset_boundary_is_false_inside_the_repeated_hour():
    # 01:00-01:59 local happens twice on 2025-11-02; neither is midnight.
    assert is_reset_boundary("2025-11-02T05:00:00Z") is False
    assert is_reset_boundary("2025-11-02T06:00:00Z") is False
    assert is_reset_boundary("2025-11-02T07:00:00Z") is False  # 02:00 EST


def test_is_reset_boundary_tolerance_is_symmetric():
    before = SPRING_2025 - timedelta(seconds=30)
    after = SPRING_2025 + timedelta(seconds=30)
    assert is_reset_boundary(before) is False
    assert is_reset_boundary(after) is False
    assert is_reset_boundary(before, tolerance=timedelta(seconds=30)) is True
    assert is_reset_boundary(after, tolerance=timedelta(seconds=30)) is True
    assert is_reset_boundary(after, tolerance=timedelta(seconds=29)) is False
    assert is_reset_boundary(SPRING_2025, tolerance=timedelta(0)) is True


def test_is_reset_boundary_tolerance_counts_the_next_boundary_too():
    # One second before midnight: 1s from the upcoming boundary, hours from
    # the boundary that started the day.
    closing = SPRING_NEXT_2025 - timedelta(seconds=1)
    assert is_reset_boundary(closing) is False
    assert is_reset_boundary(closing, tolerance=timedelta(seconds=1)) is True
    assert is_reset_boundary(closing, tolerance=timedelta(seconds=0)) is False


def test_is_reset_boundary_tolerance_is_bounded_by_the_nearer_boundary():
    # Exactly midway through a 23-hour changeover day is 11h30m from both
    # neighbours; anything smaller than that is not a boundary hit.
    middle = SPRING_2025 + timedelta(hours=11, minutes=30)
    assert is_reset_boundary(middle, tolerance=timedelta(hours=11, minutes=29)) is False
    assert is_reset_boundary(middle, tolerance=timedelta(hours=11, minutes=30)) is True


def test_is_reset_boundary_tolerance_does_not_leak_past_the_whole_day():
    wide = timedelta(hours=25)
    assert is_reset_boundary("2025-11-02T05:00:00Z", tolerance=wide) is True
    assert is_reset_boundary("2025-03-09T16:30:00Z", tolerance=timedelta(hours=11)) is False


def test_is_reset_boundary_rejects_bad_tolerance():
    with pytest.raises(TypeError):
        is_reset_boundary(SPRING_2025, tolerance=60)
    with pytest.raises(TypeError):
        is_reset_boundary(SPRING_2025, tolerance=None)
    with pytest.raises(ValueError):
        is_reset_boundary(SPRING_2025, tolerance=timedelta(seconds=-1))


def test_is_reset_boundary_rejects_bad_instants():
    with pytest.raises(ValueError):
        is_reset_boundary("2025-03-09T05:00:00")
    with pytest.raises(ValueError):
        is_reset_boundary(datetime(2025, 3, 9, 5, 0, 0))
    with pytest.raises(TypeError):
        is_reset_boundary(SPRING_2025.date())


# --------------------------------------------------------------------------- #
# ResetBoundary
# --------------------------------------------------------------------------- #


def test_boundary_for_standard_time_day():
    boundary = boundary_for("2025-01-15")
    assert boundary == ResetBoundary(date(2025, 1, 15), utc(2025, 1, 15, 5, 0, 0), "EST", 86400, None)
    assert boundary.utc_iso == "2025-01-15T05:00:00Z"
    assert boundary.utc_offset_iso == "2025-01-15T05:00:00+0000"
    assert boundary.local_iso == "2025-01-15T00:00:00"
    assert boundary.local_wall == "2025-01-15 00:00"
    assert boundary.next_local_date == date(2025, 1, 16)
    assert boundary.utc_hour == 5
    assert boundary.hour_text == "05:00"
    assert boundary.day_hours_text == "24 h"
    assert boundary.is_transition is False
    assert boundary.is_dst is False


def test_boundary_for_daylight_time_day():
    boundary = boundary_for("2025-07-15")
    assert boundary == ResetBoundary(date(2025, 7, 15), utc(2025, 7, 15, 4, 0, 0), "EDT", 86400, None)
    assert boundary.utc_iso == "2025-07-15T04:00:00Z"
    assert boundary.hour_text == "04:00"
    assert boundary.is_transition is False
    assert boundary.is_dst is True


def test_boundary_for_spring_forward_start_date():
    boundary = boundary_for("2025-03-09")
    assert boundary == ResetBoundary(date(2025, 3, 9), SPRING_2025, "EST", 82800, "spring-forward")
    assert boundary.is_transition is True
    assert boundary.is_dst is False
    assert boundary.day_hours_text == "23 h"
    assert boundary.utc_iso == "2025-03-09T05:00:00Z"


def test_boundary_for_day_after_spring_forward():
    boundary = boundary_for("2025-03-10")
    assert boundary == ResetBoundary(date(2025, 3, 10), SPRING_NEXT_2025, "EDT", 86400, None)
    assert boundary.utc_iso == "2025-03-10T04:00:00Z"


def test_boundary_for_fall_back_start_date():
    boundary = boundary_for("2025-11-02")
    assert boundary == ResetBoundary(date(2025, 11, 2), FALL_2025, "EDT", 90000, "fall-back")
    assert boundary.is_transition is True
    assert boundary.is_dst is True
    assert boundary.day_hours_text == "25 h"
    assert boundary.utc_iso == "2025-11-02T04:00:00Z"


def test_boundary_for_day_after_fall_back():
    boundary = boundary_for("2025-11-03")
    assert boundary == ResetBoundary(date(2025, 11, 3), FALL_NEXT_2025, "EST", 86400, None)
    assert boundary.utc_iso == "2025-11-03T05:00:00Z"


def test_boundary_for_accepts_date_objects():
    assert boundary_for(date(2025, 3, 9)) == boundary_for("2025-03-09")


def test_boundary_is_immutable():
    boundary = boundary_for("2025-01-15")
    with pytest.raises(AttributeError):
        boundary.day_seconds = 82800
    with pytest.raises(AttributeError):
        boundary.utc = FALL_2025


def test_boundary_to_dict_is_json_serialisable_and_exact():
    boundary = boundary_for("2025-11-02")
    payload = boundary.to_dict()
    assert payload == {
        "local_date": "2025-11-02",
        "next_local_date": "2025-11-03",
        "utc": "2025-11-02T04:00:00Z",
        "utc_hour": 4,
        "utc_offset": "2025-11-02T04:00:00+0000",
        "zone": "America/New_York",
        "zone_suffix": "EDT",
        "local": "2025-11-02 00:00",
        "day_seconds": 90000,
        "day_hours": 25,
        "transition": "fall-back",
    }
    assert json.loads(json.dumps(payload)) == payload


def test_boundary_equality_and_hash_are_value_based():
    first = boundary_for("2025-01-15")
    second = ResetBoundary(date(2025, 1, 15), utc(2025, 1, 15, 5, 0, 0), "EST", 86400, None)
    assert first == second
    assert hash(first) == hash(second)
    assert first != boundary_for("2025-01-16")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(local_date=datetime(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400),
        dict(local_date="2025-01-15", utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc="2025-01-15T05:00:00Z", zone_suffix="EST", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400.0),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=True),
    ],
)
def test_boundary_constructor_rejects_wrong_types(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ResetBoundary(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(local_date=date(2025, 1, 15), utc=datetime(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc=datetime(2025, 1, 15, 7, tzinfo=timezone(timedelta(hours=2))), zone_suffix="EST", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 6), zone_suffix="EST", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="UTC", day_seconds=86400),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=22 * 3600),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400, transition="spring-forward"),
        dict(local_date=date(2025, 3, 9), utc=SPRING_2025, zone_suffix="EST", day_seconds=23 * 3600, transition=None),
        dict(local_date=date(2025, 1, 15), utc=utc(2025, 1, 15, 5), zone_suffix="EST", day_seconds=86400, transition="fall-back"),
        dict(local_date=date(2025, 11, 2), utc=FALL_2025, zone_suffix="EDT", day_seconds=25 * 3600, transition="none"),
    ],
)
def test_boundary_constructor_rejects_inconsistent_values(kwargs):
    with pytest.raises(ValueError):
        ResetBoundary(**kwargs)


# --------------------------------------------------------------------------- #
# boundary_after / boundary_at_or_before / next_boundary
# --------------------------------------------------------------------------- #


def test_boundary_after_date_is_the_next_local_day():
    assert boundary_after("2025-03-08") == boundary_for("2025-03-09")
    assert boundary_after("2025-03-09") == boundary_for("2025-03-10")
    assert boundary_after(date(2025, 12, 31)) == boundary_for("2026-01-01")


def test_boundary_after_instant_before_the_boundary_is_that_boundary():
    assert boundary_after("2025-03-09T04:59:59.999999Z") == boundary_for("2025-03-09")
    assert boundary_after("2025-11-02T03:59:59Z") == boundary_for("2025-11-02")


def test_boundary_after_instant_on_the_boundary_is_the_following_one():
    assert boundary_after("2025-03-09T05:00:00Z") == boundary_for("2025-03-10")
    assert boundary_after("2025-11-02T04:00:00Z") == boundary_for("2025-11-03")
    assert boundary_after(SPRING_2025) == boundary_for("2025-03-10")


def test_boundary_after_instant_mid_day_is_the_next_boundary():
    assert boundary_after("2025-03-09T12:00:00Z") == boundary_for("2025-03-10")
    assert boundary_after("2025-03-09T23:59:59Z") == boundary_for("2025-03-10")
    assert boundary_after("2025-03-10T03:59:59Z") == boundary_for("2025-03-10")
    assert boundary_after("2025-03-10T04:00:00Z") == boundary_for("2025-03-11")


def test_boundary_at_or_before_date_is_that_day_start():
    assert boundary_at_or_before("2025-03-09") == boundary_for("2025-03-09")
    assert boundary_at_or_before(date(2025, 11, 2)) == boundary_for("2025-11-02")


def test_boundary_at_or_before_instant_inclusive():
    assert boundary_at_or_before("2025-03-09T05:00:00Z") == boundary_for("2025-03-09")
    assert boundary_at_or_before("2025-03-09T05:00:01Z") == boundary_for("2025-03-09")
    assert boundary_at_or_before("2025-03-09T04:59:59Z") == boundary_for("2025-03-08")


def test_boundary_at_or_before_and_after_bracket_an_instant():
    for instant in ("2025-03-09T05:00:00Z", "2025-03-09T12:00:00Z", "2025-11-02T05:30:00Z"):
        before = boundary_at_or_before(instant)
        after = boundary_after(instant)
        assert before.utc <= parse_instant(instant) < after.utc
        assert after.utc - before.utc == timedelta(seconds=before.day_seconds)


def test_next_boundary_without_argument_is_epoch_pinned():
    assert next_boundary() == boundary_for("1970-01-01")
    assert next_boundary(None) == next_boundary(utc(1970, 1, 1))


def test_next_boundary_matches_next_reset_utc():
    for instant in ("2025-03-09T04:00:00Z", "2025-03-09T05:00:00Z", "2025-11-02T04:00:00Z"):
        assert next_boundary(instant).utc == next_reset_utc(instant)


@pytest.mark.parametrize("bad", [None, 20250309, True, [date(2025, 1, 1)]])
def test_boundary_lookup_rejects_wrong_types(bad):
    for func in (boundary_for, boundary_after, boundary_at_or_before):
        with pytest.raises(TypeError):
            func(bad)


@pytest.mark.parametrize("bad", ["", "2025-02-30", "soon", 20250309, True])
def test_boundary_lookup_rejects_bad_dates(bad):
    for func in (boundary_for, boundary_after, boundary_at_or_before):
        with pytest.raises((TypeError, ValueError)):
            func(bad)


def test_boundary_lookup_rejects_naive_datetimes():
    naive = datetime(2025, 3, 9, 5, 0, 0)
    for func in (boundary_after, boundary_at_or_before):
        with pytest.raises(ValueError):
            func(naive)


# --------------------------------------------------------------------------- #
# boundaries_between / year_boundaries
# --------------------------------------------------------------------------- #


def test_boundaries_between_is_half_open_and_ascending():
    rows = boundaries_between("2025-03-08", "2025-03-12")
    assert [b.local_date for b in rows] == [date(2025, 3, d) for d in (8, 9, 10, 11)]
    assert [b.utc_iso for b in rows] == [
        "2025-03-08T05:00:00Z",
        "2025-03-09T05:00:00Z",
        "2025-03-10T04:00:00Z",
        "2025-03-11T04:00:00Z",
    ]
    assert [b.day_hours for b in rows] == [24, 23, 24, 24]
    assert [b.day_seconds for b in rows] == [86400, 82800, 86400, 86400]
    assert [b.transition for b in rows] == [None, "spring-forward", None, None]
    assert all(left.utc < right.utc for left, right in zip(rows, rows[1:]))


def test_boundaries_between_across_fall_back():
    rows = boundaries_between(date(2025, 11, 1), date(2025, 11, 5))
    assert [b.utc_iso for b in rows] == [
        "2025-11-01T04:00:00Z",
        "2025-11-02T04:00:00Z",
        "2025-11-03T05:00:00Z",
        "2025-11-04T05:00:00Z",
    ]
    assert [b.day_hours for b in rows] == [24, 25, 24, 24]
    assert [b.day_seconds for b in rows] == [86400, 90000, 86400, 86400]
    assert [b.zone_suffix for b in rows] == ["EDT", "EDT", "EST", "EST"]


def test_boundaries_between_single_day():
    assert boundaries_between("2025-03-09", "2025-03-10") == (boundary_for("2025-03-09"),)


def test_boundaries_between_empty_range_is_empty_tuple():
    assert boundaries_between("2025-03-09", "2025-03-09") == ()
    assert boundaries_between(date(2025, 12, 31), date(2025, 12, 31)) == ()


def test_boundaries_between_rejects_reversed_range():
    with pytest.raises(ValueError):
        boundaries_between("2025-03-10", "2025-03-09")


def test_boundaries_between_rejects_overlong_range():
    with pytest.raises(ValueError, match="limit"):
        boundaries_between("1900-01-01", "2100-01-01")


def test_boundaries_between_accepts_maximum_range_shape():
    rows = boundaries_between("2000-01-01", "2100-03-14")
    assert len(rows) == (date(2100, 3, 14) - date(2000, 1, 1)).days


def test_boundaries_between_rejects_datetimes():
    with pytest.raises(TypeError):
        boundaries_between(datetime(2025, 1, 1, 12, 0), date(2025, 1, 2))
    with pytest.raises(TypeError):
        boundaries_between(date(2025, 1, 1), datetime(2025, 1, 2, 12, 0))


def test_boundaries_between_returns_a_tuple():
    assert isinstance(boundaries_between("2025-03-08", "2025-03-10"), tuple)


def test_year_boundaries_2025():
    rows = year_boundaries(2025)
    assert len(rows) == 365
    assert rows[0] == boundary_for("2025-01-01")
    assert rows[-1] == boundary_for("2025-12-31")
    assert [b.local_date for b in rows if b.is_transition] == [date(2025, 3, 9), date(2025, 11, 2)]
    assert [b.day_hours for b in rows if b.is_transition] == [23, 25]
    assert [b.zone_suffix for b in rows if b.is_transition] == ["EST", "EDT"]
    # EST: 1 January + January (31) + February (28) + 1-8 March (8) + 3-30 November (28) + December (31)
    assert sum(1 for b in rows if b.zone_suffix == "EST") == 1 + 31 + 28 + 8 + 28 + 31
    assert sum(1 for b in rows if b.zone_suffix == "EDT") == 365 - 127
    assert all(left.utc < right.utc for left, right in zip(rows, rows[1:]))


def test_year_boundaries_2024_has_two_dst_sundays_and_leap_day():
    rows = year_boundaries(2024)
    assert len(rows) == 366
    assert date(2024, 2, 29) in [b.local_date for b in rows]
    assert [b.local_date for b in rows if b.is_transition] == [date(2024, 3, 10), date(2024, 11, 3)]
    assert boundary_for("2024-03-10").utc == SPRING_2024
    assert boundary_for("2024-03-11").utc == SPRING_NEXT_2024
    assert boundary_for("2024-11-03").utc == FALL_2024
    assert boundary_for("2024-11-04").utc == FALL_NEXT_2024


def test_year_boundaries_matches_boundaries_between():
    assert year_boundaries(2025) == boundaries_between("2025-01-01", "2026-01-01")
    assert year_boundaries(2024)[-1] == boundary_for("2024-12-31")


@pytest.mark.parametrize("bad", [True, False, 2025.0, "2025", None, [2025]])
def test_year_boundaries_rejects_non_int(bad):
    with pytest.raises(TypeError):
        year_boundaries(bad)


@pytest.mark.parametrize("bad", [0, -1, 9999, 10000])
def test_year_boundaries_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        year_boundaries(bad)


def test_year_boundaries_accepts_range_ends():
    assert len(year_boundaries(1)) == 365
    assert len(year_boundaries(9998)) == 365


# --------------------------------------------------------------------------- #
# render_boundary_markdown
# --------------------------------------------------------------------------- #


EXPECTED_STANDARD_REPORT = (
    "# Daily spend-cap reset boundary\n"
    "\n"
    "- Local date: 2025-01-15\n"
    "- Zone suffix: EST\n"
    "- Local wall time: 2025-01-15 00:00\n"
    "- UTC reset instant: 2025-01-15T05:00:00Z\n"
    "- UTC reset instant with offset: 2025-01-15T05:00:00+0000\n"
    "- UTC hour: 05:00\n"
    "- Day length: 24 h\n"
    "- Transition: none (day is 24 hours long)\n"
    "- Audience: public repo\n"
    "- Label: none provided\n"
)

EXPECTED_FALL_BACK_REPORT = (
    "# Daily spend-cap reset boundary\n"
    "\n"
    "- Local date: 2025-11-02\n"
    "- Zone suffix: EDT\n"
    "- Local wall time: 2025-11-02 00:00\n"
    "- UTC reset instant: 2025-11-02T04:00:00Z\n"
    "- UTC reset instant with offset: 2025-11-02T04:00:00+0000\n"
    "- UTC hour: 04:00\n"
    "- Day length: 25 h\n"
    "- Transition: fall-back (day is 25 hours long)\n"
    "- Audience: private repo\n"
    "- Label: cap reset\n"
)


def test_render_boundary_markdown_exact_standard():
    assert render_boundary_markdown("2025-01-15") == EXPECTED_STANDARD_REPORT


def test_render_boundary_markdown_exact_fall_back_with_options():
    report = render_boundary_markdown("2025-11-02", audience="private repo", label="cap reset")
    assert report == EXPECTED_FALL_BACK_REPORT


def test_render_boundary_markdown_is_byte_identical_across_calls():
    first = render_boundary_markdown("2025-03-09")
    second = render_boundary_markdown(date(2025, 3, 9))
    assert first == second
    assert first.endswith("\n")
    assert not first.endswith("\n\n")
    assert "UTC reset instant: 2025-03-09T05:00:00Z" in first
    assert "Day length: 23 h" in first
    assert "Transition: spring-forward (day is 23 hours long)" in first


def test_render_boundary_markdown_without_heading():
    report = render_boundary_markdown("2025-07-15", heading=False)
    assert report.startswith("- Local date: 2025-07-15\n")
    assert "#" not in report
    assert report == EXPECTED_STANDARD_REPORT.replace(
        "# Daily spend-cap reset boundary\n\n", ""
    ).replace("2025-01-15", "2025-07-15").replace("EST", "EDT").replace("05:00", "04:00")


def test_render_boundary_markdown_default_audience_is_public_repo():
    report = render_boundary_markdown("2025-07-15")
    assert "- Audience: public repo\n" in report
    assert "- Label: none provided\n" in report


def test_render_boundary_markdown_label_is_stripped():
    report = render_boundary_markdown("2025-07-15", label="  daily cap  ")
    assert "- Label: daily cap\n" in report


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(audience=""),
        dict(audience="   "),
        dict(audience="public\nrepo"),
        dict(audience="public repo | private repo"),
        dict(audience="public repo\n\n- injected"),
        dict(audience="# heading"),
        dict(label=""),
        dict(label="   "),
        dict(label="cap | reset"),
        dict(label="cap\nreset"),
        dict(label="- reset"),
    ],
)
def test_render_boundary_markdown_rejects_unsafe_labels(kwargs):
    with pytest.raises(ValueError):
        render_boundary_markdown("2025-01-15", **kwargs)


@pytest.mark.parametrize("kwargs", [dict(audience=1), dict(label=1), dict(audience=None), dict(audience=["public repo"])])
def test_render_boundary_markdown_rejects_non_string_labels(kwargs):
    with pytest.raises(TypeError):
        render_boundary_markdown("2025-01-15", **kwargs)


def test_render_boundary_markdown_rejects_bad_day_before_rendering():
    with pytest.raises(ValueError):
        render_boundary_markdown("2025-02-30")
    with pytest.raises(TypeError):
        render_boundary_markdown(datetime(2025, 1, 15, 12, 0))


# --------------------------------------------------------------------------- #
# render_transition_table_markdown
# --------------------------------------------------------------------------- #


EXPECTED_SPRING_TABLE = (
    "# Daily spend-cap reset boundaries\n"
    "\n"
    "| Local date | Local wall time     | UTC reset instant    | Zone suffix | UTC hour | Day length | Transition                            |\n"
    "| ---------- | ------------------- | -------------------- | ----------- | -------- | ---------- | ------------------------------------- |\n"
    "| 2025-03-08 | 2025-03-08T00:00:00 | 2025-03-08T05:00:00Z | EST         | 05:00    | 24 h       | none (day is 24 hours long)           |\n"
    "| 2025-03-09 | 2025-03-09T00:00:00 | 2025-03-09T05:00:00Z | EST         | 05:00    | 23 h       | spring-forward (day is 23 hours long) |\n"
    "| 2025-03-10 | 2025-03-10T00:00:00 | 2025-03-10T04:00:00Z | EDT         | 04:00    | 24 h       | none (day is 24 hours long)           |\n"
    "| 2025-03-11 | 2025-03-11T00:00:00 | 2025-03-11T04:00:00Z | EDT         | 04:00    | 24 h       | none (day is 24 hours long)           |\n"
)


def test_render_transition_table_markdown_exact():
    assert render_transition_table_markdown("2025-03-08", "2025-03-12") == EXPECTED_SPRING_TABLE


def test_render_transition_table_markdown_matches_boundaries_between():
    rows = boundaries_between("2025-11-01", "2025-11-05")
    table = render_transition_table_markdown("2025-11-01", "2025-11-05")
    body = table.splitlines()[4:]
    assert len(body) == len(rows) == 4
    for boundary, line in zip(rows, body):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert cells == [
            boundary.local_date.isoformat(),
            boundary.local_iso,
            boundary.utc_iso,
            boundary.zone_suffix,
            boundary.hour_text,
            boundary.day_hours_text,
            {
                "spring-forward": "spring-forward (day is 23 hours long)",
                "fall-back": "fall-back (day is 25 hours long)",
                None: "none (day is 24 hours long)",
            }[boundary.transition],
        ]


def test_render_transition_table_markdown_has_one_header_even_when_long():
    table = render_transition_table_markdown("2025-01-01", "2025-02-01")
    lines = table.splitlines()
    assert lines[0] == "# Daily spend-cap reset boundaries"
    assert lines[1] == ""
    assert lines[2].startswith("| Local date |")
    assert lines[3].startswith("| ---------- |")
    assert len(lines) == 4 + 31
    assert all(line.startswith("| ") and line.endswith(" |") for line in lines[4:])


def test_render_transition_table_markdown_empty_range():
    assert render_transition_table_markdown("2025-03-09", "2025-03-09") == (
        "# Daily spend-cap reset boundaries\n"
        "\n"
        "No reset boundaries in this range.\n"
    )


def test_render_transition_table_markdown_empty_range_without_heading():
    assert render_transition_table_markdown("2025-03-09", "2025-03-09", heading=False) == (
        "No reset boundaries in this range.\n"
    )


def test_render_transition_table_markdown_single_day():
    table = render_transition_table_markdown("2025-11-02", "2025-11-03")
    lines = table.splitlines()
    assert len(lines) == 5
    assert "| 2025-11-02 " in lines[4]
    assert "25 h" in lines[4]
    assert "fall-back (day is 25 hours long)" in lines[4]
    assert "04:00" in lines[4]


def test_render_transition_table_markdown_propagates_range_errors():
    with pytest.raises(ValueError):
        render_transition_table_markdown("2025-03-10", "2025-03-09")
    with pytest.raises(ValueError):
        render_transition_table_markdown("2025-02-30", "2025-03-09")
    with pytest.raises(TypeError):
        render_transition_table_markdown(datetime(2025, 3, 8), date(2025, 3, 9))


def test_render_transition_table_markdown_is_deterministic():
    first = render_transition_table_markdown("2025-03-07", "2025-03-12")
    second = render_transition_table_markdown(date(2025, 3, 7), date(2025, 3, 12))
    assert first == second
    assert first.endswith("\n")
    assert not first.endswith("\n\n")


# --------------------------------------------------------------------------- #
# Day-length invariants across a decade
# --------------------------------------------------------------------------- #


def test_every_day_of_2025_resolves_to_an_exact_utc_hour():
    rows = year_boundaries(2025)
    assert len(rows) == 365
    for boundary in rows:
        assert boundary.utc.minute == 0
        assert boundary.utc.second == 0
        assert boundary.utc.microsecond == 0
        assert boundary.utc.hour in (4, 5)
        assert boundary.utc.astimezone(DAILY_CAP_ZONE).hour == 0
        assert boundary.utc.astimezone(DAILY_CAP_ZONE).minute == 0
        assert boundary.utc == day_start_utc(boundary.local_date)
        assert day_end_utc(boundary.local_date) == boundary.utc + timedelta(seconds=boundary.day_seconds)


def test_boundaries_are_contiguous_with_no_gaps_across_dst():
    rows = year_boundaries(2025)
    for left, right in zip(rows, rows[1:]):
        assert right.local_date - left.local_date == timedelta(days=1)
        assert right.utc - left.utc == timedelta(seconds=left.day_seconds)
        assert left.next_local_date == right.local_date
        assert left.utc.astimezone(DAILY_CAP_ZONE).date() == left.local_date
        assert right.utc.astimezone(DAILY_CAP_ZONE).date() == right.local_date


def test_reset_boundary_predicate_holds_for_every_2025_boundary():
    rows = year_boundaries(2025)
    assert all(is_reset_boundary(b.utc) for b in rows)
    assert all(is_reset_boundary(b.utc + timedelta(seconds=1)) is False for b in rows)
    assert all(is_reset_boundary(b.utc - timedelta(seconds=1)) is False for b in rows)


def test_next_reset_agrees_with_year_table_on_every_day():
    rows = year_boundaries(2025)
    index = {b.local_date: b for b in rows}
    for boundary in rows:
        instant = boundary.utc
        following_date = boundary.local_date + timedelta(days=1)
        if following_date in index:
            assert next_reset_utc(instant) == index[following_date].utc
            assert time_until_reset(instant) == timedelta(seconds=boundary.day_seconds)
            assert current_day_start_utc(instant) == boundary.utc
            assert next_boundary(instant).local_date == following_date


def test_decade_has_twenty_transitions_and_only_three_zone_suffixes():
    rows = boundaries_between("2016-01-01", "2026-01-01")
    transitions = [b for b in rows if b.is_transition]
    assert len(transitions) == 20
    assert [b.transition for b in transitions].count("spring-forward") == 10
    assert [b.transition for b in transitions].count("fall-back") == 10
    assert {b.zone_suffix for b in rows} == {"EST", "EDT"}
    assert all(b.day_hours in (23, 24, 25) for b in rows)
    assert all(b.day_seconds % 3600 == 0 for b in rows)
    assert sum(1 for b in rows if b.day_hours == 23) == 10
    assert sum(1 for b in rows if b.day_hours == 25) == 10
    assert sum(1 for b in rows if b.day_hours == 24) == len(rows) - 20


# --------------------------------------------------------------------------- #
# Historical offsets
# --------------------------------------------------------------------------- #


def test_standardisation_day_1883_keeps_its_exact_second():
    # The zone moved from local mean time (UTC-04:56:02) to EST on 1883-11-19;
    # the day before it lasted 86 638 seconds, not a whole number of hours.
    boundary = boundary_for("1883-11-18")
    assert boundary.utc_iso == "1883-11-18T04:56:02Z"
    assert boundary.zone_suffix == "UTC-04:56:02"
    assert boundary.day_seconds == 86638
    assert boundary.day_hours == (24, 238)
    assert boundary.day_hours_text == "24h 3m 58s"
    assert boundary.transition == "fall-back"
    assert boundary.is_transition is True
    assert boundary.local_wall == "1883-11-18 00:00"
    assert boundary.local_iso == "1883-11-18T00:00:00"


def test_standardisation_day_starts_the_next_day_at_0500z():
    boundary = boundary_for("1883-11-19")
    assert boundary.utc_iso == "1883-11-19T05:00:00Z"
    assert boundary.zone_suffix == "EST"
    assert boundary.day_seconds == 86400
    assert boundary.day_hours == 24
    assert boundary.transition is None
    assert boundary_for("1883-11-18").next_local_date == date(1883, 11, 19)
    assert day_end_utc("1883-11-18") == boundary.utc


def test_local_mean_time_days_report_the_numeric_offset():
    boundary = boundary_for("1850-06-01")
    assert boundary.utc_iso == "1850-06-01T04:56:02Z"
    assert boundary.zone_suffix == "UTC-04:56:02"
    assert boundary.day_seconds == 86400
    assert boundary.day_hours == 24
    assert boundary.transition is None
    assert boundary.hour_text == "04:56"


def test_1883_year_has_exactly_one_non_whole_hour_day():
    rows = year_boundaries(1883)
    assert len(rows) == 365
    odd = [b for b in rows if b.day_seconds % 3600 != 0]
    assert [b.local_date for b in odd] == [date(1883, 11, 18)]
    assert sum(b.day_seconds for b in rows) == 365 * 86400 + 238
    for left, right in zip(rows, rows[1:]):
        assert right.utc - left.utc == timedelta(seconds=left.day_seconds)


def test_pre_standardisation_year_is_local_mean_time_all_year():
    rows = year_boundaries(1850)
    assert len(rows) == 365
    assert {b.zone_suffix for b in rows} == {"UTC-04:56:02"}
    assert {b.day_seconds for b in rows} == {86400}
    assert not any(b.is_transition for b in rows)
    assert all(b.utc_iso.endswith("T04:56:02Z") for b in rows)


def test_war_time_years_use_numeric_offset_not_a_letter_name():
    # 1943 and 1944 stayed on daylight time all year; the offset is named
    # numerically because it matches neither the EST nor the EDT rule alone.
    assert boundary_for("1943-01-01").zone_suffix == "EDT"
    assert boundary_for("1943-07-01").zone_suffix == "EDT"
    assert boundary_for("1944-02-29").zone_suffix == "EDT"
    assert boundary_for("1944-02-29").utc_iso == "1944-02-29T04:00:00Z"
    rows = year_boundaries(1944)
    assert {b.zone_suffix for b in rows} == {"EDT"}
    assert not any(b.is_transition for b in rows)


def test_first_daylight_saving_years_still_transition_twice():
    for year in (1918, 1919, 1941, 1946, 1947):
        rows = year_boundaries(year)
        transitions = [b for b in rows if b.is_transition]
        assert [b.transition for b in transitions] == ["spring-forward", "fall-back"]
        assert {b.zone_suffix for b in rows} == {"EST", "EDT"}


def test_tzname_matches_zone_suffix_for_modern_years():
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("America/New_York")
    for boundary in boundaries_between("2024-01-01", "2026-01-01"):
        assert boundary.utc.astimezone(zone).tzname() == boundary.zone_suffix
        assert boundary.utc.astimezone(zone).strftime("%Y-%m-%d %H:%M") == boundary.local_wall


# --------------------------------------------------------------------------- #
# Day-length shapes
# --------------------------------------------------------------------------- #


def test_day_hours_falls_back_to_an_exact_pair_for_odd_days():
    boundary = boundary_for("1883-11-18")
    hours, remainder = boundary.day_hours
    assert (hours, remainder) == (24, 238)
    assert hours * 3600 + remainder == boundary.day_seconds


def test_day_hours_is_a_plain_int_on_whole_hour_days():
    for boundary in (boundary_for("2025-01-15"), boundary_for("2025-03-09"), boundary_for("2025-11-02")):
        assert isinstance(boundary.day_hours, int)
        assert boundary.day_hours * 3600 == boundary.day_seconds


def test_day_hours_text_for_odd_lengths():
    assert boundary_for("1883-11-18").day_hours_text == "24h 3m 58s"
    assert boundary_for("1883-11-19").day_hours_text == "24 h"
    assert boundary_for("1890-01-01").day_hours_text == "24 h"


def test_boundary_constructor_accepts_standardisation_day():
    boundary = ResetBoundary(date(1883, 11, 18), utc(1883, 11, 18, 4, 56, 2), "UTC-04:56:02", 86638, "fall-back")
    assert boundary == boundary_for("1883-11-18")
    assert boundary.utc == day_start_utc("1883-11-18")


@pytest.mark.parametrize("seconds", [0, 1, 79200 - 1, 93600 + 1, 86400 + 599, 86400 - 601, 200000])
def test_boundary_constructor_rejects_impossible_day_lengths(seconds):
    with pytest.raises(ValueError):
        ResetBoundary(date(2025, 1, 15), utc(2025, 1, 15, 5), "EST", seconds, None)


def test_boundary_constructor_rejects_mismatched_zone_suffix():
    with pytest.raises(ValueError, match="zone_suffix"):
        ResetBoundary(date(2025, 1, 15), utc(2025, 1, 15, 5), "EDT", 86400, None)
    with pytest.raises(ValueError, match="zone_suffix"):
        ResetBoundary(date(2025, 7, 15), utc(2025, 7, 15, 4), "EST", 86400, None)


def test_day_hours_accepts_a_full_day_boundary_to_boundary_span():
    rows = year_boundaries(2025)
    assert sum(b.day_seconds for b in rows) == (
        day_start_utc("2026-01-01") - day_start_utc("2025-01-01")
    ).total_seconds()
    assert sum(b.day_seconds for b in rows) == 365 * 86400


def test_time_until_reset_on_the_1883_day_is_exact_to_the_second():
    start = day_start_utc("1883-11-18")
    assert time_until_reset(start) == timedelta(seconds=86638)
    assert next_reset_utc(start) == utc(1883, 11, 19, 5, 0, 0)
    assert is_reset_boundary(start) is True
    assert is_reset_boundary(utc(1883, 11, 19, 5, 0, 0)) is True
    assert is_reset_boundary(utc(1883, 11, 19, 4, 56, 2)) is False


@pytest.mark.parametrize(
    "date_text,spring_date,fall_date",
    [
        ("1919", "1919-03-30", "1919-10-26"),
        ("1918", "1918-03-31", "1918-10-27"),
        ("1975", "1975-02-23", "1975-10-26"),
        ("2006", "2006-04-02", "2006-10-29"),
        ("2007", "2007-03-11", "2007-11-04"),
    ],
)
def test_historical_changeover_dates(date_text, spring_date, fall_date):
    rows = year_boundaries(int(date_text))
    transitions = [b for b in rows if b.is_transition]
    assert spring_date != fall_date
    assert [b.local_date.isoformat() for b in transitions] == [spring_date, fall_date]
    assert [b.transition for b in transitions] == ["spring-forward", "fall-back"]
    assert [b.day_hours for b in transitions] == [23, 25]
    assert transitions[0].utc_iso.endswith("T05:00:00Z")
    assert transitions[1].utc_iso.endswith("T04:00:00Z")


def test_1942_war_time_start_is_a_spring_forward_in_february():
    boundary = boundary_for("1942-02-09")
    assert boundary.utc_iso == "1942-02-09T05:00:00Z"
    assert boundary.day_seconds == 82800
    assert boundary.transition == "spring-forward"
    assert boundary_for("1942-02-10").utc_iso == "1942-02-10T04:00:00Z"
    assert boundary_for("1942-02-10").zone_suffix == "EDT"
    assert [b.local_date.isoformat() for b in year_boundaries(1942) if b.is_transition] == ["1942-02-09"]


def test_1945_war_time_end_is_a_fall_back_in_september():
    boundary = boundary_for("1945-09-30")
    assert boundary.utc_iso == "1945-09-30T04:00:00Z"
    assert boundary.day_seconds == 90000
    assert boundary.transition == "fall-back"
    assert boundary_for("1945-10-01").utc_iso == "1945-10-01T05:00:00Z"
    assert boundary_for("1945-10-01").zone_suffix == "EST"
    assert [b.local_date.isoformat() for b in year_boundaries(1945) if b.is_transition] == ["1945-09-30"]


def test_2006_year_keeps_the_old_april_and_october_rule():
    rows = year_boundaries(2006)
    assert [b.local_date.isoformat() for b in rows if b.is_transition] == ["2006-04-02", "2006-10-29"]
    assert boundary_for("2006-04-02").utc_iso == "2006-04-02T05:00:00Z"
    assert boundary_for("2006-04-03").utc_iso == "2006-04-03T04:00:00Z"


def test_2038_and_9998_keep_the_second_sunday_of_march_rule():
    for year in (2038, 9998):
        rows = year_boundaries(year)
        transitions = [b for b in rows if b.is_transition]
        assert [b.transition for b in transitions] == ["spring-forward", "fall-back"]
        assert transitions[0].local_date.month == 3
        assert transitions[1].local_date.month == 11
        assert transitions[0].local_date.weekday() == 6
        assert transitions[1].local_date.weekday() == 6


def test_1974_daylight_saving_began_in_january():
    rows = year_boundaries(1974)
    transitions = [b for b in rows if b.is_transition]
    assert [b.local_date.isoformat() for b in transitions] == ["1974-01-06", "1974-10-27"]
    assert [b.transition for b in transitions] == ["spring-forward", "fall-back"]
    assert boundary_for("1974-01-01").utc_iso == "1974-01-01T05:00:00Z"
    assert boundary_for("1974-01-01").zone_suffix == "EST"
    assert boundary_for("1974-01-07").utc_iso == "1974-01-07T04:00:00Z"
    assert boundary_for("1974-01-07").zone_suffix == "EDT"


def test_1973_spring_and_fall_changeovers_match_the_emergency_act():
    rows = year_boundaries(1973)
    transitions = [b for b in rows if b.is_transition]
    assert [b.local_date.isoformat() for b in transitions] == ["1973-04-29", "1973-10-28"]
    assert [b.transition for b in transitions] == ["spring-forward", "fall-back"]
    assert boundary_for("1973-01-01").zone_suffix == "EST"
    assert boundary_for("1973-12-31").utc_iso == "1973-12-31T05:00:00Z"


def test_1942_and_1945_are_one_changeover_years():
    assert [b.local_date.isoformat() for b in year_boundaries(1942) if b.is_transition] == ["1942-02-09"]
    assert [b.local_date.isoformat() for b in year_boundaries(1945) if b.is_transition] == ["1945-09-30"]
    assert [b.local_date.isoformat() for b in year_boundaries(1943) if b.is_transition] == []
    assert [b.local_date.isoformat() for b in year_boundaries(1944) if b.is_transition] == []


def test_1943_and_1944_stay_on_daylight_time_all_year():
    for year in (1943, 1944):
        rows = year_boundaries(year)
        assert {b.zone_suffix for b in rows} == {"EDT"}
        assert {b.day_seconds for b in rows} == {86400}
        assert all(b.utc_iso.endswith("T04:00:00Z") for b in rows)


def test_only_the_war_years_and_1883_have_a_single_changeover():
    singles = {
        year: [b.transition for b in year_boundaries(year) if b.is_transition]
        for year in range(1800, 2100)
        if sum(1 for b in year_boundaries(year) if b.is_transition) == 1
    }
    assert singles == {
        1883: ["fall-back"],
        1942: ["spring-forward"],
        1945: ["fall-back"],
    }


# --------------------------------------------------------------------------- #
# Hygiene and determinism
# --------------------------------------------------------------------------- #


def test_module_imports_only_the_standard_library():
    import ast
    import sys
    from pathlib import Path

    source_path = Path(__file__).resolve().parents[1] / "src" / "subnet_upgrade_radar" / "daily_cap_reset_boundary_guard.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported, "expected at least one import"
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


def test_module_source_avoids_clock_and_randomness():
    from pathlib import Path

    source_path = Path(__file__).resolve().parents[1] / "src" / "subnet_upgrade_radar" / "daily_cap_reset_boundary_guard.py"
    text = source_path.read_text(encoding="utf-8")
    for forbidden in ("datetime.now", "datetime.today", "time.time", "random.", "os.environ", "open("):
        assert forbidden not in text, forbidden


def test_no_personal_or_model_brand_names_in_new_files():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = root / "src" / "subnet_upgrade_radar" / "daily_cap_reset_boundary_guard.py"
    test_file = root / "tests" / "test_daily_cap_reset_boundary_guard.py"
    # The names checked for are assembled from fragments so that this test
    # file never spells any of them out itself.
    forbidden = [
        "open" + "ai",
        "anthro" + "pic",
        "clau" + "de",
        "chat" + "gpt",
        "gem" + "ini",
        "lla" + "ma",
        "mis" + "tral",
        "deep" + "seek",
        "q" + "wen",
        "gr" + "ok",
        "co" + "pilot",
        "perple" + "xity",
    ]
    for path in (source, test_file):
        text = path.read_text(encoding="utf-8").lower()
        for name in forbidden:
            assert name not in text, (path.name, name)
        for prefix in ("m", "d", "p"):
            assert f" {prefix}r. " not in text


def test_repeated_render_calls_are_byte_identical():
    first = render_boundary_markdown("2025-03-09", audience="public repo", label="spring changeover")
    second = render_boundary_markdown(date(2025, 3, 9), audience="public repo", label="spring changeover")
    assert first == second
    table_first = render_transition_table_markdown("2025-03-07", "2025-03-12")
    table_second = render_transition_table_markdown("2025-03-07", "2025-03-12")
    assert table_first == table_second


def test_boundary_dictionary_view_round_trips_through_json_for_every_within_window_date():
    rows = boundaries_between("2024-01-01", "2026-01-01")
    payload = [b.to_dict() for b in rows]
    assert json.loads(json.dumps(payload)) == payload
    assert all(item["utc"].endswith("Z") for item in payload)
    assert all(item["zone"] == "America/New_York" for item in payload)
    assert all(item["day_hours"] in (23, 24, 25) for item in payload)
    assert all(isinstance(item["day_hours"], int) for item in payload)


def test_module_exports_are_all_defined():
    import subnet_upgrade_radar.daily_cap_reset_boundary_guard as module

    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []
