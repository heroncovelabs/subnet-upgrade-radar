"""Daily spend-cap pacing against the midnight Eastern Time reset (stdlib only).

A feeder's daily spend cap resets at midnight US Eastern Time (ET).  Spend
committed so far in the current ET day is the *settled* amount (charges that
have cleared) plus the *reserved* amount (charges held for in-flight work).
:func:`calculate_cap_pacing` divides that committed spend by the hours elapsed
since the last ET midnight to get a burn rate, projects the burn rate over the
hours remaining before the next ET midnight, and compares the projection with
the cap.

Statuses, from most to least urgent:

* ``"exhausted"`` -- committed spend already reaches or exceeds the cap;
* ``"over_pace"`` -- the projected spend at reset exceeds the cap;
* ``"at_risk"`` -- the projection is within the cap but at or above
  ``warn_ratio`` of it (default :data:`DEFAULT_WARN_RATIO`);
* ``"on_pace"`` -- the projection is below ``warn_ratio`` of the cap.

ET offsets follow the US daylight-saving rules in force since 2007: EDT
(UTC-4) from 02:00 local time on the second Sunday of March until 02:00 local
time on the first Sunday of November, EST (UTC-5) otherwise.  The rules are
computed directly, so results never depend on the host's time zone database.
ET days are 23 or 25 hours long on transition days and the hour counts
reflect that.

Amounts are ``int``, ``Decimal`` or decimal ``str`` values (``float`` and
``bool`` are rejected).  All arithmetic is exact :class:`~fractions.Fraction`
math and every reported number is rounded half-to-even to
:data:`DECIMAL_PLACES` places, so results are deterministic and independent of
the caller's Decimal context.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Union

__all__ = [
    "DECIMAL_PLACES",
    "DEFAULT_WARN_RATIO",
    "STATUSES",
    "STATUS_AT_RISK",
    "STATUS_EXHAUSTED",
    "STATUS_ON_PACE",
    "STATUS_OVER_PACE",
    "CapPacingReport",
    "calculate_cap_pacing",
    "et_day_bounds",
    "et_utc_offset",
]

Amount = Union[int, Decimal, str]

STATUS_EXHAUSTED = "exhausted"
STATUS_OVER_PACE = "over_pace"
STATUS_AT_RISK = "at_risk"
STATUS_ON_PACE = "on_pace"

STATUSES = (STATUS_EXHAUSTED, STATUS_OVER_PACE, STATUS_AT_RISK, STATUS_ON_PACE)
"""Pacing statuses, from most to least urgent."""

DEFAULT_WARN_RATIO = Decimal("0.9")
"""Fraction of the cap at which a within-cap projection becomes ``at_risk``."""

DECIMAL_PLACES = 6
"""Decimal places kept on every reported amount, rate and hour count."""

_FIRST_SUPPORTED_YEAR = 2007
_EST = timedelta(hours=-5)
_EDT = timedelta(hours=-4)
_SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class CapPacingReport:
    """Pacing of committed spend against a daily cap for one ET day.

    Attributes:
        daily_cap: The daily spend cap.
        settled: Spend that has cleared today.
        reserved: Spend held for in-flight work today.
        committed: ``settled + reserved``.
        remaining_budget: ``cap - committed``, floored at zero.
        hours_elapsed: Hours since the last ET midnight.
        hours_remaining: Hours until the next ET midnight reset.
        burn_rate_per_hour: ``committed / hours_elapsed``, or ``None`` exactly
            at midnight when no time has elapsed.
        allowed_rate_per_hour: ``remaining_budget / hours_remaining``, the
            hourly spend that would land exactly on the cap at reset.
        projected_spend: ``committed + burn_rate * hours_remaining``; equal to
            ``committed`` when the burn rate is undefined.
        projected_overrun: ``projected_spend - cap``, floored at zero.
        status: One of :data:`STATUSES`.
        day_start: The last ET midnight, as an aware UTC datetime.
        reset_at: The next ET midnight, as an aware UTC datetime.
    """

    daily_cap: Decimal
    settled: Decimal
    reserved: Decimal
    committed: Decimal
    remaining_budget: Decimal
    hours_elapsed: Decimal
    hours_remaining: Decimal
    burn_rate_per_hour: Decimal | None
    allowed_rate_per_hour: Decimal
    projected_spend: Decimal
    projected_overrun: Decimal
    status: str
    day_start: datetime
    reset_at: datetime


def _nth_sunday(year: int, month: int, n: int) -> date:
    """Return the ``n``-th Sunday of ``month`` in ``year``."""
    first = date(year, month, 1)
    offset = (6 - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _dst_window_utc(year: int) -> tuple[datetime, datetime]:
    """Return the UTC instants at which EDT starts and ends in ``year``."""
    start_local = datetime.combine(_nth_sunday(year, 3, 2), time(2))
    end_local = datetime.combine(_nth_sunday(year, 11, 1), time(2))
    start = (start_local - _EST).replace(tzinfo=timezone.utc)
    end = (end_local - _EDT).replace(tzinfo=timezone.utc)
    return start, end


def _require_aware(moment: datetime, name: str) -> datetime:
    """Validate an aware datetime and return it converted to UTC."""
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    utc = moment.astimezone(timezone.utc)
    if utc.year < _FIRST_SUPPORTED_YEAR:
        raise ValueError(f"{name} must be in {_FIRST_SUPPORTED_YEAR} or later")
    return utc


def et_utc_offset(moment: datetime) -> timedelta:
    """Return the ET UTC offset (EST ``-5h`` or EDT ``-4h``) at an aware instant."""
    utc = _require_aware(moment, "moment")
    start, end = _dst_window_utc(utc.year)
    return _EDT if start <= utc < end else _EST


def _midnight_utc(day: date) -> datetime:
    """Return ET midnight starting ``day`` as an aware UTC datetime.

    Transitions happen at 02:00 local time, so midnight on a transition day
    still carries the previous day's offset.
    """
    start, end = _dst_window_utc(day.year)
    is_dst = start.date() < day <= end.date()
    offset = _EDT if is_dst else _EST
    return (datetime.combine(day, time()) - offset).replace(tzinfo=timezone.utc)


def et_day_bounds(moment: datetime) -> tuple[datetime, datetime]:
    """Return ``(day_start, reset_at)``: the ET midnights around ``moment``, in UTC."""
    utc = _require_aware(moment, "moment")
    local_day = (utc + et_utc_offset(utc)).date()
    return _midnight_utc(local_day), _midnight_utc(local_day + timedelta(days=1))


def _amount(value: Amount, name: str) -> Fraction:
    """Coerce an ``int``, ``Decimal`` or decimal ``str`` to a non-negative Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, Decimal, str)):
        raise TypeError(f"{name} must be an int, Decimal or str, got {type(value).__name__}")
    try:
        number = Decimal(value) if not isinstance(value, Decimal) else value
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return Fraction(number)


def _hours(delta: timedelta) -> Fraction:
    """Return a timedelta as an exact number of hours."""
    microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return Fraction(microseconds, _SECONDS_PER_HOUR * 1_000_000)


def _round(value: Fraction) -> Decimal:
    """Round an exact Fraction half-to-even to :data:`DECIMAL_PLACES` places."""
    scaled = round(value * 10**DECIMAL_PLACES)
    return Decimal(f"{scaled}E-{DECIMAL_PLACES}")


def calculate_cap_pacing(
    daily_cap: Amount,
    settled: Amount,
    reserved: Amount,
    now: datetime,
    *,
    warn_ratio: Amount = DEFAULT_WARN_RATIO,
) -> CapPacingReport:
    """Compare today's settled-plus-reserved burn rate with the daily cap.

    Args:
        daily_cap: Daily spend cap; must be strictly positive.
        settled: Spend cleared since the last ET midnight; non-negative.
        reserved: Spend held for in-flight work; non-negative.
        now: Current instant as a timezone-aware datetime (any zone).
        warn_ratio: Fraction of the cap, in ``(0, 1]``, at or above which a
            within-cap projection is reported as ``"at_risk"``.

    Returns:
        A :class:`CapPacingReport` for the ET day containing ``now``.

    Raises:
        TypeError: for amounts that are not ``int``, ``Decimal`` or ``str``
            (including ``bool`` and ``float``) or a non-datetime ``now``.
        ValueError: for malformed, non-finite or negative amounts, a zero
            cap, a ``warn_ratio`` outside ``(0, 1]``, a naive ``now`` or a
            ``now`` before 2007.
    """
    cap = _amount(daily_cap, "daily_cap")
    if cap == 0:
        raise ValueError("daily_cap must be positive")
    settled_amount = _amount(settled, "settled")
    reserved_amount = _amount(reserved, "reserved")
    ratio = _amount(warn_ratio, "warn_ratio")
    if not 0 < ratio <= 1:
        raise ValueError(f"warn_ratio must be in (0, 1], got {warn_ratio!r}")

    utc_now = _require_aware(now, "now")
    day_start, reset_at = et_day_bounds(utc_now)
    elapsed = _hours(utc_now - day_start)
    remaining = _hours(reset_at - utc_now)

    committed = settled_amount + reserved_amount
    budget = max(cap - committed, Fraction(0))
    burn_rate = committed / elapsed if elapsed else None
    projected = committed + (burn_rate * remaining if burn_rate is not None else 0)

    if committed >= cap:
        status = STATUS_EXHAUSTED
    elif projected > cap:
        status = STATUS_OVER_PACE
    elif projected >= ratio * cap:
        status = STATUS_AT_RISK
    else:
        status = STATUS_ON_PACE

    return CapPacingReport(
        daily_cap=_round(cap),
        settled=_round(settled_amount),
        reserved=_round(reserved_amount),
        committed=_round(committed),
        remaining_budget=_round(budget),
        hours_elapsed=_round(elapsed),
        hours_remaining=_round(remaining),
        burn_rate_per_hour=None if burn_rate is None else _round(burn_rate),
        allowed_rate_per_hour=_round(budget / remaining),
        projected_spend=_round(projected),
        projected_overrun=_round(max(projected - cap, Fraction(0))),
        status=status,
        day_start=day_start,
        reset_at=reset_at,
    )
