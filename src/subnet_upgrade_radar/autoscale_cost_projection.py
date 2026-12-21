"""Compute host autoscale cost projector.

Compares a static min-hot fleet (always keeps ``static_min_hot`` hosts running)
against a demand-driven schedule with ``min_hot=1`` over 30-day windows of
hourly demand. Demand is expressed in work units per hour; each host serves
``capacity_per_host`` units per hour at ``hourly_cost`` per host. Both
schedules scale up past their minimum when demand needs more hosts.

All money math uses ``Decimal`` and results are deterministic. Invalid input
raises ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

__all__ = [
    "HOURS_PER_WINDOW",
    "WindowProjection",
    "ProjectionReport",
    "hosts_needed",
    "project_window",
    "project_costs",
]

HOURS_PER_WINDOW = 30 * 24
_ZERO = Decimal(0)


@dataclass(frozen=True)
class WindowProjection:
    """Cost comparison for one 30-day window."""

    window_index: int
    hours: int
    static_host_hours: int
    demand_host_hours: int
    static_cost: Decimal
    demand_cost: Decimal
    savings: Decimal
    savings_pct: Decimal


@dataclass(frozen=True)
class ProjectionReport:
    """Projection across all windows."""

    windows: tuple[WindowProjection, ...]
    total_static_cost: Decimal
    total_demand_cost: Decimal
    total_savings: Decimal
    total_savings_pct: Decimal


def _to_decimal(value: Any, name: str, *, positive: bool) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{name} must be a number")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0 or (positive and amount == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return amount


def _to_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def hosts_needed(demand: Decimal, capacity_per_host: Decimal, min_hot: int, max_hosts: int) -> int:
    """Return hosts running for one hour: ceil(demand / capacity) clamped to [min_hot, max_hosts]."""
    needed = int((demand / capacity_per_host).to_integral_value(rounding="ROUND_CEILING"))
    return min(max(needed, min_hot), max_hosts)


def _pct(part: Decimal, whole: Decimal) -> Decimal:
    if whole == 0:
        return _ZERO
    return (part * 100 / whole).quantize(Decimal("0.01"))


def project_window(
    hourly_demand: Sequence[Any],
    *,
    capacity_per_host: Any,
    hourly_cost: Any,
    static_min_hot: int,
    max_hosts: int,
    window_index: int = 0,
) -> WindowProjection:
    """Project static versus demand-driven (min_hot=1) cost for one window."""
    capacity = _to_decimal(capacity_per_host, "capacity_per_host", positive=True)
    cost = _to_decimal(hourly_cost, "hourly_cost", positive=False)
    static_hot = _to_int(static_min_hot, "static_min_hot", 1)
    cap = _to_int(max_hosts, "max_hosts", 1)
    if static_hot > cap:
        raise ValueError("static_min_hot must not exceed max_hosts")
    if isinstance(hourly_demand, (str, bytes)) or not isinstance(hourly_demand, Sequence):
        raise ValueError("hourly_demand must be a sequence")
    if not hourly_demand:
        raise ValueError("hourly_demand must not be empty")
    if len(hourly_demand) > HOURS_PER_WINDOW:
        raise ValueError(f"hourly_demand must have at most {HOURS_PER_WINDOW} hours")
    static_hours = 0
    demand_hours = 0
    for i, raw in enumerate(hourly_demand):
        d = _to_decimal(raw, f"hourly_demand[{i}]", positive=False)
        static_hours += hosts_needed(d, capacity, static_hot, cap)
        demand_hours += hosts_needed(d, capacity, 1, cap)
    static_cost = cost * static_hours
    demand_cost = cost * demand_hours
    savings = static_cost - demand_cost
    return WindowProjection(
        window_index=window_index,
        hours=len(hourly_demand),
        static_host_hours=static_hours,
        demand_host_hours=demand_hours,
        static_cost=static_cost,
        demand_cost=demand_cost,
        savings=savings,
        savings_pct=_pct(savings, static_cost),
    )


def project_costs(
    hourly_demand: Sequence[Any],
    *,
    capacity_per_host: Any,
    hourly_cost: Any,
    static_min_hot: int,
    max_hosts: int,
) -> ProjectionReport:
    """Split demand into consecutive 720-hour windows and project each one."""
    if isinstance(hourly_demand, (str, bytes)) or not isinstance(hourly_demand, Sequence):
        raise ValueError("hourly_demand must be a sequence")
    if not hourly_demand:
        raise ValueError("hourly_demand must not be empty")
    windows = tuple(
        project_window(
            hourly_demand[start : start + HOURS_PER_WINDOW],
            capacity_per_host=capacity_per_host,
            hourly_cost=hourly_cost,
            static_min_hot=static_min_hot,
            max_hosts=max_hosts,
            window_index=idx,
        )
        for idx, start in enumerate(range(0, len(hourly_demand), HOURS_PER_WINDOW))
    )
    static_total = sum((w.static_cost for w in windows), _ZERO)
    demand_total = sum((w.demand_cost for w in windows), _ZERO)
    saved = static_total - demand_total
    return ProjectionReport(
        windows=windows,
        total_static_cost=static_total,
        total_demand_cost=demand_total,
        total_savings=saved,
        total_savings_pct=_pct(saved, static_total),
    )
