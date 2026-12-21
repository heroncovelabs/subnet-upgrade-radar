from decimal import Decimal

import pytest

from subnet_upgrade_radar.aws_budget_runway_estimator import (
    InstanceGroup,
    estimate_runway,
    parse_group,
)

G = [{"name": "web", "count": 4, "hourly_rate": "0.50", "duty_cycle": "0.5"}]


def test_basic_projection():
    # June: 30 days; day 11 hour 0 -> 20 days left = 480h; burn = 1.00/h
    r = estimate_runway("100", 2025, 6, 11, 0, G)
    assert r.remaining_hours == 480
    assert r.hourly_burn == Decimal("1")
    assert r.projected_remaining_cost == Decimal("480.00")
    assert r.projected_month_end_cost == Decimal("580.00")
    assert r.budget is None and not r.over_budget


def test_hour_offset_and_leap_february():
    r = estimate_runway(0, 2024, 2, 29, 12, G)
    assert r.remaining_hours == 12
    r2 = estimate_runway(0, 2025, 2, 28, 0, G)
    assert r2.remaining_hours == 24


def test_default_duty_cycle_and_group_object():
    g = InstanceGroup("a", 2, Decimal("1.5"))
    r = estimate_runway(0, 2025, 6, 30, 0, [g])
    assert r.projected_month_end_cost == Decimal("72.00")


def test_multiple_groups_and_zero_count():
    groups = G + [{"count": 0, "hourly_rate": 9}, {"count": 1, "hourly_rate": 2}]
    r = estimate_runway(0, 2025, 6, 30, 0, groups)
    assert r.hourly_burn == Decimal("3")


def test_budget_runway_and_exhaustion():
    r = estimate_runway("100", 2025, 6, 11, 0, G, budget="300")
    assert r.over_budget
    assert r.remaining_budget == Decimal("200.00")
    assert r.runway_hours == Decimal("200.00")
    # elapsed 240h + 200h = 440h -> day 19
    assert r.exhaustion_day == 19


def test_within_budget():
    r = estimate_runway("100", 2025, 6, 11, 0, G, budget="1000")
    assert not r.over_budget
    assert r.exhaustion_day is None
    assert r.runway_hours == Decimal("900.00")


def test_budget_already_spent():
    r = estimate_runway("500", 2025, 6, 5, 3, G, budget="400")
    assert r.over_budget and r.runway_hours == 0
    assert r.exhaustion_day == 5
    assert r.remaining_budget == Decimal("-100.00")


def test_zero_burn_has_no_runway():
    r = estimate_runway(10, 2025, 6, 5, 0, [], budget=100)
    assert r.runway_hours is None and not r.over_budget


def test_deterministic_and_to_dict():
    a = estimate_runway("1.005", 2025, 6, 1, 0, G, budget=5000).to_dict()
    b = estimate_runway("1.005", 2025, 6, 1, 0, G, budget=5000).to_dict()
    assert a == b
    assert a["mtd_cost"] == "1.01"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(mtd_cost=-1),
        dict(mtd_cost="abc"),
        dict(mtd_cost=True),
        dict(mtd_cost="NaN"),
        dict(month=13),
        dict(day=31),
        dict(hour=24),
        dict(budget=-1),
    ],
)
def test_validation(kwargs):
    args = dict(mtd_cost=1, year=2025, month=6, day=10, hour=0, groups=G)
    args.update(kwargs)
    with pytest.raises(ValueError):
        estimate_runway(**args)


@pytest.mark.parametrize(
    "raw",
    [
        {"count": -1, "hourly_rate": 1},
        {"count": 1.5, "hourly_rate": 1},
        {"count": 1, "hourly_rate": -1},
        {"count": 1, "hourly_rate": 1, "duty_cycle": 1.1},
        {"count": 1, "hourly_rate": 1, "duty_cycle": -0.1},
        {"count": 1},
    ],
)
def test_parse_group_rejects(raw):
    with pytest.raises(ValueError):
        parse_group(raw)
