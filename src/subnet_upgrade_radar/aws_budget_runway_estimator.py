"""Monthly cloud compute runway estimator (stdlib only, deterministic).

Projects end-of-month spend from month-to-date (MTD) cost, active instance
counts and the autoscaler duty cycle. Money is handled with ``Decimal``.
No network or filesystem I/O is performed.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterable, Mapping, Optional

HOURS_PER_DAY = 24
_CENT = Decimal("0.01")


@dataclass(frozen=True)
class InstanceGroup:
    """A fleet of identical instances.

    ``duty_cycle`` is the fraction (0..1) of remaining hours the autoscaler
    keeps ``count`` instances running.
    """

    name: str
    count: int
    hourly_rate: Decimal
    duty_cycle: Decimal = Decimal(1)


@dataclass(frozen=True)
class RunwayEstimate:
    mtd_cost: Decimal
    remaining_hours: Decimal
    hourly_burn: Decimal
    projected_remaining_cost: Decimal
    projected_month_end_cost: Decimal
    budget: Optional[Decimal]
    remaining_budget: Optional[Decimal]
    over_budget: bool
    runway_hours: Optional[Decimal]
    exhaustion_day: Optional[int]

    def to_dict(self) -> dict:
        out: dict = {}
        for k, v in self.__dict__.items():
            out[k] = str(v) if isinstance(v, Decimal) else v
        return out


def _dec(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must be a number")
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise ValueError(f"{field} must be a number") from None
    if not d.is_finite():
        raise ValueError(f"{field} must be finite")
    return d


def _money(d: Decimal) -> Decimal:
    return d.quantize(_CENT, rounding=ROUND_HALF_UP)


def parse_group(raw: Mapping[str, Any]) -> InstanceGroup:
    count = raw.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    rate = _dec(raw.get("hourly_rate"), "hourly_rate")
    if rate < 0:
        raise ValueError("hourly_rate must be >= 0")
    duty = _dec(raw.get("duty_cycle", 1), "duty_cycle")
    if duty < 0 or duty > 1:
        raise ValueError("duty_cycle must be between 0 and 1")
    return InstanceGroup(str(raw.get("name", "")), count, rate, duty)


def estimate_runway(
    mtd_cost: Any,
    year: int,
    month: int,
    day: int,
    hour: int,
    groups: Iterable[Any],
    budget: Any = None,
) -> RunwayEstimate:
    """Project end-of-month spend.

    ``day``/``hour`` give the current point in the month (hour 0-23 elapsed
    within ``day``). Remaining hours = total month hours - elapsed hours.
    """
    mtd = _dec(mtd_cost, "mtd_cost")
    if mtd < 0:
        raise ValueError("mtd_cost must be >= 0")
    if not 1 <= month <= 12:
        raise ValueError("month must be 1-12")
    dim = calendar.monthrange(year, month)[1]
    if not 1 <= day <= dim:
        raise ValueError("day out of range for month")
    if not 0 <= hour <= 23:
        raise ValueError("hour must be 0-23")
    bud = None
    if budget is not None:
        bud = _dec(budget, "budget")
        if bud < 0:
            raise ValueError("budget must be >= 0")

    parsed = [g if isinstance(g, InstanceGroup) else parse_group(g) for g in groups]
    remaining = Decimal((dim - day + 1) * HOURS_PER_DAY - hour)
    burn = sum((g.count * g.hourly_rate * g.duty_cycle for g in parsed), Decimal(0))
    proj_rem = burn * remaining
    total = mtd + proj_rem

    remaining_budget = runway = None
    exhaustion_day = None
    over = False
    if bud is not None:
        remaining_budget = bud - mtd
        over = total > bud
        if remaining_budget <= 0:
            runway = Decimal(0)
            exhaustion_day = day
        elif burn > 0:
            runway = remaining_budget / burn
            if over:
                elapsed = (day - 1) * HOURS_PER_DAY + hour
                hit = elapsed + int(runway)
                exhaustion_day = min(dim, hit // HOURS_PER_DAY + 1)

    return RunwayEstimate(
        mtd_cost=_money(mtd),
        remaining_hours=remaining,
        hourly_burn=burn.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP),
        projected_remaining_cost=_money(proj_rem),
        projected_month_end_cost=_money(total),
        budget=None if bud is None else _money(bud),
        remaining_budget=None if remaining_budget is None else _money(remaining_budget),
        over_budget=over,
        runway_hours=None if runway is None else runway.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        exhaustion_day=exhaustion_day,
    )
