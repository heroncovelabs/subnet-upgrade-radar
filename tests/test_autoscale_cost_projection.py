from decimal import Decimal

import pytest

from subnet_upgrade_radar.autoscale_cost_projection import (
    HOURS_PER_WINDOW,
    hosts_needed,
    project_costs,
    project_window,
)

KW = dict(capacity_per_host=100, hourly_cost="2", static_min_hot=4, max_hosts=10)


def test_hosts_needed_clamps():
    d = Decimal
    assert hosts_needed(d(0), d(100), 1, 10) == 1
    assert hosts_needed(d(101), d(100), 1, 10) == 2
    assert hosts_needed(d(5000), d(100), 1, 10) == 10
    assert hosts_needed(d(50), d(100), 4, 10) == 4


def test_idle_window_savings():
    w = project_window([0] * HOURS_PER_WINDOW, **KW)
    assert w.static_host_hours == 4 * 720
    assert w.demand_host_hours == 720
    assert w.static_cost == Decimal(5760)
    assert w.demand_cost == Decimal(1440)
    assert w.savings == Decimal(4320)
    assert w.savings_pct == Decimal("75.00")


def test_busy_window_no_savings():
    w = project_window([1000] * 10, **KW)
    assert w.static_host_hours == w.demand_host_hours == 100
    assert w.savings == 0 and w.savings_pct == 0


def test_zero_cost_pct_zero():
    w = project_window([0, 0], **{**KW, "hourly_cost": 0})
    assert w.savings_pct == 0


def test_multiple_windows_and_totals():
    report = project_costs([0] * 720 + [0] * 10, **KW)
    assert len(report.windows) == 2
    assert [w.hours for w in report.windows] == [720, 10]
    assert [w.window_index for w in report.windows] == [0, 1]
    assert report.total_static_cost == Decimal(5760 + 80)
    assert report.total_demand_cost == Decimal(1440 + 20)
    assert report.total_savings == Decimal(4380)
    assert report.total_savings_pct == Decimal("75.00")


def test_deterministic():
    data = [i % 450 for i in range(1500)]
    assert project_costs(data, **KW) == project_costs(data, **KW)


@pytest.mark.parametrize(
    "override",
    [
        {"capacity_per_host": 0},
        {"capacity_per_host": True},
        {"capacity_per_host": "abc"},
        {"capacity_per_host": float("inf")},
        {"hourly_cost": -1},
        {"hourly_cost": None},
        {"static_min_hot": 0},
        {"static_min_hot": 1.5},
        {"max_hosts": 0},
        {"static_min_hot": 11},
    ],
)
def test_invalid_config(override):
    with pytest.raises(ValueError):
        project_window([1, 2], **{**KW, **override})


@pytest.mark.parametrize("demand", [[], "abc", [-1], [True], [float("nan")], [None], [0] * 721])
def test_invalid_window_demand(demand):
    with pytest.raises(ValueError):
        project_window(demand, **KW)


@pytest.mark.parametrize("demand", [[], "abc", None, [-5]])
def test_invalid_projection_demand(demand):
    with pytest.raises(ValueError):
        project_costs(demand, **KW)
