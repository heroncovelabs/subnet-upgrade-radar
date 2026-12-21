"""America/New_York daily spend-cap reset boundaries, resolved to exact UTC instants.

A daily spend cap is charged against a local calendar day in the
``America/New_York`` zone. The cap resets when that calendar day rolls over,
at the first instant of the next local day, which is local midnight. That
instant is reported in UTC, and it is not always ``05:00Z``:

* on a standard-time (EST, UTC-05:00) day the day starts at ``05:00Z``;
* on a daylight-time (EDT, UTC-04:00) day the day starts at ``04:00Z``;
* on the two daylight-saving changeover dates the day lasts 23 or 25 hours,
  so the boundary at the start of the changeover date follows the previous
  day's offset and the boundary at the end of it follows the new offset.

Before the zone's clocks were standardised in 1883 it ran on local mean time,
which was not a whole number of hours west of Greenwich; those older dates
keep their exact minute-and-second instants and report the numeric offset
instead of a letter name.

The helper is pure standard library. It never reads the clock, the
environment or any file, and it never depends on the host timezone setting:
the zone is the IANA ``America/New_York`` database that ships with Python,
resolved through ``zoneinfo``. The same inputs always produce the same
instants, on a public repo CI runner or on a private repo machine.

Public surface
--------------

* :data:`ZONE_NAME` and :data:`DAILY_CAP_ZONE` name the zone whose midnights
  define the reset boundary.
* :func:`parse_instant` coerces an aware ``datetime`` or an ISO-8601 string
  to a UTC ``datetime``; naive values are rejected.
* :func:`local_date` and :func:`local_wall_time` read an instant in the zone.
* :func:`day_start_utc` and :func:`day_end_utc` give the UTC instant a local
  calendar day starts and ends; the end is the start of the next local day,
  so ``day_end_utc(day) == day_start_utc(day + 1 day)`` always holds.
* :func:`current_day_start_utc`, :func:`next_reset_utc` and
  :func:`time_until_reset` answer "when does the cap reset?" for an instant.
* :func:`is_reset_boundary` checks whether an instant is exactly a reset
  boundary, or within a tolerance of one.
* :class:`ResetBoundary` carries one boundary with its exact UTC instant, the
  local dates it separates, its zone suffix, the length of the local day it
  starts and both wall-clock forms.
* :func:`boundary_for`, :func:`boundary_after`, :func:`boundary_at_or_before`
  and :func:`next_boundary` return the boundary objects behind the functions
  above.
* :func:`boundaries_between` and :func:`year_boundaries` list every boundary
  in a range, in ascending order.
* :func:`render_boundary_markdown` and :func:`render_transition_table_markdown`
  render deterministic Markdown for a public repo runbook or a private repo
  spend report.

A missing instant argument is pinned to ``1970-01-01T00:00:00Z`` rather than
read from the clock, so every result is reproducible.

Invalid input raises ``ValueError`` for a bad value (naive datetime, malformed
text, impossible calendar date, reversed range) and ``TypeError`` for a value
of the wrong type (``bool`` or ``datetime`` where a date is expected, a
non-string label).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

__all__ = [
    "DAILY_CAP_ZONE",
    "DAILY_CAP_ZONE_NAME",
    "ZONE_NAME",
    "ResetBoundary",
    "boundaries_between",
    "boundary_after",
    "boundary_at_or_before",
    "boundary_for",
    "current_day_start_utc",
    "day_end_utc",
    "day_start_utc",
    "is_reset_boundary",
    "local_date",
    "local_wall_time",
    "next_boundary",
    "next_reset_utc",
    "parse_instant",
    "render_boundary_markdown",
    "render_transition_table_markdown",
    "time_until_reset",
    "year_boundaries",
]

#: IANA zone whose local midnights define the daily spend-cap reset.
ZONE_NAME = "America/New_York"
#: Short alias of :data:`ZONE_NAME`.
DAILY_CAP_ZONE_NAME = ZONE_NAME

_UTC = timezone.utc
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=_UTC)
_UTC_INSTANT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_UTC_OFFSET_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
_LOCAL_WALL_FORMAT = "%Y-%m-%d %H:%M"
_LOCAL_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S"
#: Zone suffixes by offset, used once daylight saving applies.
_OFFSET_LABELS = {-5 * 3600: "EST", -4 * 3600: "EDT"}
#: The offset and suffix the zone carries before daylight saving existed.
_FIRST_STANDARD = (timedelta(hours=-5), "EST")
#: The whole-hour local day lengths daylight saving produces, keyed by hours,
#: with the changeover name. Any other length is a one-off offset change and
#: carries ``None``.
_WHOLE_HOUR_DAYS = {23: "spring-forward", 24: None, 25: "fall-back"}
#: Seconds in a nominal local day, used to tell a lengthened day from a
#: shortened one when the length is not a whole number of hours.
_NOMINAL_DAY_SECONDS = 24 * 3600
_TABLE_HEADERS = (
    "Local date",
    "Local wall time",
    "UTC reset instant",
    "Zone suffix",
    "UTC hour",
    "Day length",
    "Transition",
)
_EMPTY_RANGE_TEXT = "No reset boundaries in this range."
_NONE_TEXT = "none provided"
_DATE_TEXT = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_LABEL_TEXT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._/-]*$")
_ZONE_SUFFIX_TEXT = re.compile(r"^(?:EST|EDT|UTC[+-]\d{2}:\d{2}:\d{2})$")
#: Range cap for :func:`boundaries_between`, in days (just over 100 years).
_MAX_RANGE_DAYS = 36600
_MIN_YEAR = 1
_MAX_YEAR = 9998
#: Bounds on a local day length, in seconds: two hours shorter or longer than
#: a nominal day covers every offset change the zone database records.
_MIN_DAY_SECONDS = _NOMINAL_DAY_SECONDS - 2 * 3600
_MAX_DAY_SECONDS = _NOMINAL_DAY_SECONDS + 2 * 3600


def _zone() -> ZoneInfo:
    """Return the IANA ``America/New_York`` zone.

    Raises ``RuntimeError`` when the host has no IANA timezone database; the
    database ships with Python, so this only happens on a stripped host.
    """
    try:
        return ZoneInfo(ZONE_NAME)
    except Exception as exc:  # pragma: no cover - host without tzdata
        raise RuntimeError(f"IANA timezone data for {ZONE_NAME} is unavailable") from exc


def _format_instant(value: Any, name: str) -> datetime:
    """Coerce an aware ``datetime`` or ISO-8601 string to a UTC ``datetime``.

    Naive datetimes and strings without an offset raise ``ValueError``: their
    instant would depend on the host timezone. The accepted string shape is
    ``YYYY-MM-DDTHH:MM:SS`` followed by ``Z`` or a numeric offset; surrounding
    whitespace is ignored.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"{name} must be an ISO-8601 instant with an offset") from None
    elif isinstance(value, datetime):
        moment = value
    else:
        raise TypeError(f"{name} must be a datetime or an ISO-8601 string")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware; naive instants are ambiguous")
    return moment.astimezone(_UTC)


def _reference(value: Any) -> datetime:
    """Return ``value`` as a UTC ``datetime``; ``None`` means the epoch.

    ``None`` stands in for "no instant was supplied": this helper never reads
    the clock, so an absent reference is pinned to ``1970-01-01T00:00:00Z``
    to keep every result deterministic.
    """
    if value is None:
        return _EPOCH_UTC
    return _format_instant(value, "instant")


def _calendar_day(value: Any, name: str) -> date:
    """Coerce a ``date`` or ``YYYY-MM-DD`` string to a date.

    ``datetime`` values and ``bool`` values raise ``TypeError``: an instant
    must be passed where an instant is expected, so the caller never has to
    guess whether a date or a moment was meant.
    """
    if isinstance(value, datetime):
        raise TypeError(f"{name} must be a date or an ISO date string, not a datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        match = _DATE_TEXT.match(text)
        if match is None:
            raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)")
        year, month, day = (int(part) for part in match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            raise ValueError(f"{name} is not a valid calendar date: {text!r}") from None
    raise TypeError(f"{name} must be a date or an ISO date string")


def _label(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a safe single-line label, else raise."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    if not _LABEL_TEXT.match(text):
        raise ValueError(f"{name} must contain only letters, digits, spaces and _ . / -")
    return text


def _midnight(local_day: date) -> datetime:
    """Return the UTC instant at which local midnight starts ``local_day``.

    Local midnight exists exactly once on every date, so the round trip
    through the zone is unambiguous. The wall time is checked afterwards so
    an unexpected gap would fail loudly rather than produce an invented
    instant.
    """
    wall = datetime.combine(local_day, time(0, 0), tzinfo=_zone())
    instant = wall.astimezone(_UTC)
    round_trip = instant.astimezone(_zone()).replace(tzinfo=None)
    if round_trip != wall.replace(tzinfo=None):
        raise ValueError(f"{ZONE_NAME} local midnight of {local_day.isoformat()} does not exist")
    return instant


def _zone_suffix(start: datetime) -> str:
    """Name the zone offset in force at local midnight ``start``.

    ``EST`` and ``EDT`` name the two offsets daylight saving switches between,
    and ``EST`` also names the standard offset kept all year before daylight
    saving existed. Local mean time (before 1883, about UTC-04:56) and the
    war-time years that stayed on daylight time all year (1942-1945) are
    reported by their numeric offset instead of a letter name, so the suffix
    always matches the offset in force on that date.
    """
    zoned = start.astimezone(_zone())
    offset = zoned.utcoffset()
    if offset is not None and int(offset.total_seconds()) in _OFFSET_LABELS:
        return _OFFSET_LABELS[int(offset.total_seconds())]
    first_standard, first_label = _FIRST_STANDARD
    if offset == first_standard and all(
        zoned.replace(month=month, day=1).utcoffset() == first_standard for month in (1, 4, 7, 10)
    ):
        return first_label
    seconds = 0 if offset is None else round(offset.total_seconds())
    sign = "-" if seconds < 0 else "+"
    minutes, seconds = divmod(abs(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}:{seconds:02d}"


def _transition_for(day_seconds: Any) -> str | None:
    """Name the changeover of a local day of ``day_seconds`` seconds.

    A 23-hour day is ``"spring-forward"``, a 25-hour day ``"fall-back"``.
    Other lengths are the one-off 1883 standardisation, which is reported as
    a spring-forward when the day was shortened and a fall-back when it was
    lengthened.
    """
    if isinstance(day_seconds, bool) or not isinstance(day_seconds, int):
        raise TypeError("day_seconds must be an integer")
    if day_seconds % 3600 == 0 and day_seconds // 3600 in _WHOLE_HOUR_DAYS:
        return _WHOLE_HOUR_DAYS[day_seconds // 3600]
    if day_seconds == _NOMINAL_DAY_SECONDS:
        return None
    return "fall-back" if day_seconds > _NOMINAL_DAY_SECONDS else "spring-forward"


def _transition_text(boundary: ResetBoundary) -> str:
    """Return the human-readable transition label of a boundary."""
    if boundary.transition == "spring-forward":
        return "spring-forward (day is 23 hours long)"
    if boundary.transition == "fall-back":
        return "fall-back (day is 25 hours long)"
    return "none (day is 24 hours long)"


def _row(boundary: ResetBoundary) -> tuple[str, ...]:
    """Return the Markdown table row describing one boundary."""
    return (
        boundary.local_date.isoformat(),
        boundary.local_iso,
        boundary.utc_iso,
        boundary.zone_suffix,
        boundary.hour_text,
        boundary.day_hours_text,
        _transition_text(boundary),
    )


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    """Render a GitHub-flavoured Markdown table with deterministic widths."""
    widths = [len(cell) for cell in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def line(cells: tuple[str, ...]) -> str:
        padded = (cell.ljust(widths[index]) for index, cell in enumerate(cells))
        return "| " + " | ".join(padded) + " |"

    rule = "| " + " | ".join("-" * width for width in widths) + " |"
    return [line(headers), rule, *(line(row) for row in rows)]


@dataclass(frozen=True)
class ResetBoundary:
    """A daily spend-cap reset boundary in ``America/New_York``.

    Attributes
    ----------
    local_date:
        The local calendar date that starts at the boundary.
    utc:
        The exact reset instant in UTC; on the hour around the present day,
        and on the minute or second wherever an older offset was not a whole
        number of hours.
    zone_suffix:
        ``EST`` or ``EDT`` for the two offsets daylight saving switches
        between, ``EST`` for the standard offset kept before daylight saving
        began, and ``UTC+hh:mm:ss`` for any other offset (local mean time,
        and the war-time years that stayed on daylight time all year).
    day_seconds:
        Length in seconds of the local day that starts at the boundary:
        86400 on an ordinary day, 82800 or 90000 across the changeover, and
        off by the offset difference on the one-off 1883 standardisation.
    transition:
        ``"spring-forward"`` for a day of 23 hours, ``"fall-back"`` for a
        day of 25 hours, otherwise ``None``. A day lengthened to 25 hours by
        the 1883 standardisation of local time is also ``"fall-back"``.
    """

    local_date: date
    utc: datetime
    zone_suffix: str
    day_seconds: int
    transition: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.local_date, date) or isinstance(self.local_date, datetime):
            raise TypeError("local_date must be a date")
        if not isinstance(self.utc, datetime) or self.utc.tzinfo is None or self.utc.utcoffset() is None:
            raise ValueError("utc must be a timezone-aware datetime")
        if self.utc.utcoffset() != timedelta(0):
            raise ValueError("utc must be in UTC")
        if not isinstance(self.zone_suffix, str) or not _ZONE_SUFFIX_TEXT.match(self.zone_suffix):
            raise ValueError("zone_suffix must be EST, EDT or UTC+hh:mm:ss")
        if self.zone_suffix != _zone_suffix(self.utc):
            raise ValueError("zone_suffix does not match the zone offset at utc")
        if isinstance(self.day_seconds, bool) or not isinstance(self.day_seconds, int):
            raise TypeError("day_seconds must be an integer")
        if not _MIN_DAY_SECONDS <= self.day_seconds <= _MAX_DAY_SECONDS:
            raise ValueError(
                f"day_seconds must be between {_MIN_DAY_SECONDS} and {_MAX_DAY_SECONDS}"
            )
        if self.transition != _transition_for(self.day_seconds):
            raise ValueError(
                f"transition must be {_transition_for(self.day_seconds)!r} "
                f"for a {self.day_seconds}-second day"
            )
        if _midnight(self.local_date) != self.utc:
            raise ValueError("utc does not match the local midnight of local_date")

    @property
    def utc_iso(self) -> str:
        """The reset instant as ``YYYY-MM-DDTHH:MM:SSZ``."""
        return self.utc.strftime(_UTC_INSTANT_FORMAT)

    @property
    def utc_offset_iso(self) -> str:
        """The reset instant with its numeric offset, ``YYYY-MM-DDTHH:MM:SS+0000``."""
        return self.utc.strftime(_UTC_OFFSET_FORMAT)

    @property
    def local_iso(self) -> str:
        """The reset instant as local wall-clock text, ``YYYY-MM-DDTHH:MM:SS``."""
        return self.utc.astimezone(_zone()).strftime(_LOCAL_ISO_FORMAT)

    @property
    def local_wall(self) -> str:
        """The reset instant as local wall-clock text, ``YYYY-MM-DD HH:MM``."""
        return self.utc.astimezone(_zone()).strftime(_LOCAL_WALL_FORMAT)

    @property
    def next_local_date(self) -> date:
        """The local calendar date that ends at the boundary."""
        return self.local_date + timedelta(days=1)

    @property
    def utc_hour(self) -> int:
        """UTC hour of the reset instant: 5 in EST, 4 in EDT, 4:56 on local mean time."""
        return self.utc.hour

    @property
    def hour_text(self) -> str:
        """UTC hour and minute of the reset instant, ``HH:MM``."""
        return f"{self.utc.hour:02d}:{self.utc.minute:02d}"

    @property
    def day_hours(self) -> int | tuple[int, int]:
        """Whole hours in the local day, plus any remainder.

        A whole-hour day gives just the hour count, ``23``, ``24`` or ``25``.
        A day whose length is not a whole number of hours gives the pair
        ``(hours, seconds)`` so no time is lost to rounding.
        """
        hours, seconds = divmod(self.day_seconds, 3600)
        if seconds == 0:
            return hours
        return hours, seconds

    @property
    def day_hours_text(self) -> str:
        """Length of the local day as text, e.g. ``24 h``."""
        if self.day_seconds % 3600 == 0:
            return f"{self.day_seconds // 3600} h"
        hours, seconds = divmod(self.day_seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        parts = [f"{hours}h"]
        if minutes:
            parts.append(f"{minutes}m")
        if seconds:
            parts.append(f"{seconds}s")
        return " ".join(parts)

    @property
    def is_transition(self) -> bool:
        """Whether the local day starting at this boundary is 23 or 25 hours long."""
        return self.transition is not None

    @property
    def is_dst(self) -> bool:
        """Whether the boundary falls in daylight time (EDT, UTC-04:00)."""
        return self.zone_suffix == "EDT"

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of the boundary."""
        return {
            "local_date": self.local_date.isoformat(),
            "next_local_date": self.next_local_date.isoformat(),
            "utc": self.utc_iso,
            "utc_hour": self.utc_hour,
            "utc_offset": self.utc_offset_iso,
            "zone": ZONE_NAME,
            "zone_suffix": self.zone_suffix,
            "local": self.local_wall,
            "day_seconds": self.day_seconds,
            "day_hours": self.day_hours,
            "transition": self.transition,
        }


DAILY_CAP_ZONE = _zone()


def parse_instant(value: Any, *, name: str = "instant") -> datetime:
    """Return ``value`` as a timezone-aware ``datetime`` in UTC.

    ``value`` is a timezone-aware ``datetime`` or an ISO-8601 string with an
    explicit offset, for example ``2025-03-09T05:00:00Z`` or
    ``2025-03-09T09:00:00+04:00``. The result is always in UTC with the fixed
    ``timezone.utc`` tzinfo.

    Raises
    ------
    TypeError
        When ``value`` is neither a string nor a ``datetime``.
    ValueError
        When the text is not an ISO-8601 instant, when it carries no offset,
        or when ``value`` is a naive ``datetime``; both would leave the
        instant dependent on the host timezone.
    """
    return _format_instant(value, name)


def local_date(value: Any) -> date:
    """Return the ``America/New_York`` calendar date of an instant.

    ``value`` is an aware ``datetime`` or an ISO-8601 string with an offset.
    """
    return _format_instant(value, "instant").astimezone(_zone()).date()


def local_wall_time(value: Any) -> str:
    """Return an instant as ``America/New_York`` wall clock, ``YYYY-MM-DD HH:MM``."""
    return _format_instant(value, "instant").astimezone(_zone()).strftime(_LOCAL_WALL_FORMAT)


def day_start_utc(day: Any) -> datetime:
    """Return the exact UTC instant at which the local calendar day ``day`` starts.

    ``day`` is a ``date`` or a ``YYYY-MM-DD`` string. The boundary is local
    midnight: ``05:00Z`` on a standard-time day, ``04:00Z`` on a daylight-time
    day, and it moves by an hour across the daylight-saving changeover dates.
    """
    return _midnight(_calendar_day(day, "day"))


def day_end_utc(day: Any) -> datetime:
    """Return the exclusive end of the local calendar day ``day`` in UTC.

    This is the next local midnight, which is the instant the daily spend
    cap resets after ``day``. The day is 23, 24 or 25 hours long.
    """
    return _midnight(_calendar_day(day, "day") + timedelta(days=1))


def current_day_start_utc(instant: Any = None) -> datetime:
    """Return the UTC instant at which the current local calendar day started.

    ``instant`` is an aware ``datetime`` or an offset ISO-8601 string. When
    it is ``None`` the reference is pinned to ``1970-01-01T00:00:00Z``. An
    instant exactly on a boundary belongs to the day that starts there.
    """
    moment = _reference(instant)
    return _midnight(moment.astimezone(_zone()).date())


def next_reset_utc(instant: Any = None) -> datetime:
    """Return the next daily cap reset strictly after ``instant``, in UTC.

    This is the local midnight that closes the local calendar day containing
    ``instant``, so the wait is 23, 24 or 25 hours depending on the date. The
    result is always greater than the reference instant. ``None`` pins the
    reference to ``1970-01-01T00:00:00Z``.
    """
    moment = _reference(instant)
    return _midnight(moment.astimezone(_zone()).date() + timedelta(days=1))


def time_until_reset(instant: Any = None) -> timedelta:
    """Return the exact positive time from ``instant`` until the next reset.

    Always equal to ``next_reset_utc(instant) - instant``. ``None`` pins the
    reference to ``1970-01-01T00:00:00Z``.
    """
    moment = _reference(instant)
    reset = _midnight(moment.astimezone(_zone()).date() + timedelta(days=1))
    return reset - moment


def is_reset_boundary(instant: Any, *, tolerance: timedelta = timedelta(0)) -> bool:
    """Return whether ``instant`` is exactly a daily cap reset boundary.

    A boundary is a local midnight of ``America/New_York``. The check compares
    instants, so any offset notation for the same instant is accepted, and an
    instant that lies inside the repeated hour of the fall-back date is not a
    boundary.

    ``tolerance`` widens the check around the boundary at the start of the
    local day containing ``instant``, and around the next day's boundary when
    that one is nearer (which needs a tolerance above twelve hours).
    ``tolerance`` must be a non-negative ``timedelta``.
    """
    if not isinstance(tolerance, timedelta):
        raise TypeError("tolerance must be a timedelta")
    if tolerance < timedelta(0):
        raise ValueError("tolerance must be non-negative")
    moment = _format_instant(instant, "instant")
    local_day = moment.astimezone(_zone()).date()
    door = _midnight(local_day)
    coming = _midnight(local_day + timedelta(days=1))
    return min(abs(moment - door), abs(coming - moment)) <= tolerance


def _boundary(local_day: date) -> ResetBoundary:
    """Build the immutable :class:`ResetBoundary` starting on ``local_day``."""
    start = _midnight(local_day)
    end = _midnight(local_day + timedelta(days=1))
    seconds = int((end - start).total_seconds())
    return ResetBoundary(local_day, start, _zone_suffix(start), seconds, _transition_for(seconds))


def _day_of(value: Any, name: str) -> date:
    """Resolve a boundary lookup argument to the local calendar day it names.

    A ``date`` names that day. An aware ``datetime`` or an ISO-8601 instant
    names the local day it falls in. A ``YYYY-MM-DD`` string is a date; any
    other string is read as an instant, so a bare date without an offset is
    rejected as an ambiguous instant.
    """
    if isinstance(value, str):
        text = value.strip()
        if _DATE_TEXT.match(text) is not None:
            return _calendar_day(text, name)
        return _format_instant(value, name).astimezone(_zone()).date()
    if isinstance(value, datetime):
        return _format_instant(value, name).astimezone(_zone()).date()
    return _calendar_day(value, name)


def boundary_for(day: Any) -> ResetBoundary:
    """Return the :class:`ResetBoundary` that starts the local calendar day ``day``.

    ``day`` is a ``date`` or a ``YYYY-MM-DD`` string.
    """
    return _boundary(_calendar_day(day, "day"))


def boundary_after(value: Any) -> ResetBoundary:
    """Return the first reset boundary strictly after ``value``.

    ``value`` is a ``date``, an aware ``datetime`` or an offset ISO-8601
    string. A ``date`` covers the whole local day, so the first boundary
    after it starts the next local day. For an instant, a boundary is after
    it only when strictly greater: an instant that is itself a boundary
    yields the following day's boundary.
    """
    return _boundary(_day_of(value, "value") + timedelta(days=1))


def boundary_at_or_before(value: Any) -> ResetBoundary:
    """Return the latest reset boundary at or before ``value``.

    ``value`` is a ``date``, an aware ``datetime`` or an offset ISO-8601
    string. For a ``date`` this is the boundary that starts that local day;
    for an instant it is the local midnight at or before it.
    """
    return _boundary(_day_of(value, "value"))


def next_boundary(instant: Any = None) -> ResetBoundary:
    """Return the :class:`ResetBoundary` of the next reset after ``instant``.

    ``instant`` is an aware ``datetime`` or an offset ISO-8601 string; ``None``
    pins the reference to ``1970-01-01T00:00:00Z``.
    """
    moment = _reference(instant)
    return _boundary(moment.astimezone(_zone()).date() + timedelta(days=1))


def boundaries_between(start: Any, end: Any) -> tuple[ResetBoundary, ...]:
    """Return every reset boundary in the half-open local-date range ``[start, end)``.

    ``start`` and ``end`` are dates or ``YYYY-MM-DD`` strings. The boundary
    starting ``start`` is included and the boundary starting ``end`` is
    excluded; the result is a tuple in ascending order, and an empty range
    gives an empty tuple. The range may span at most :data:`_MAX_RANGE_DAYS`
    days; a reversed range raises ``ValueError``.
    """
    first = _calendar_day(start, "start")
    last = _calendar_day(end, "end")
    if last < first:
        raise ValueError("end must not be before start")
    span = (last - first).days
    if span > _MAX_RANGE_DAYS:
        raise ValueError(f"range spans {span} days; the limit is {_MAX_RANGE_DAYS}")
    return tuple(_boundary(first + timedelta(days=offset)) for offset in range(span))


def year_boundaries(year: Any) -> tuple[ResetBoundary, ...]:
    """Return every reset boundary of a calendar year, 365 or 366 of them.

    ``year`` must be an ``int`` (not a ``bool``) from 1 to 9998, inclusive;
    the upper limit leaves room for the date arithmetic on the last day.
    """
    if isinstance(year, bool) or not isinstance(year, int):
        raise TypeError("year must be an integer")
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ValueError(f"year must be between {_MIN_YEAR} and {_MAX_YEAR}")
    return boundaries_between(date(year, 1, 1), date(year + 1, 1, 1))


def render_boundary_markdown(
    day: Any,
    *,
    audience: str = "public repo",
    label: str | None = None,
    heading: bool = True,
) -> str:
    """Render one reset boundary as a deterministic Markdown report.

    ``day`` is a ``date`` or a ``YYYY-MM-DD`` string naming the local calendar
    day whose reset boundary is described. ``audience`` is a single-line
    label naming where the text will be read, such as ``"public repo"`` (the
    default) or ``"private repo"``, and is echoed in the header. ``label``
    is an optional single-line name shown in the header; ``None`` renders a
    fixed placeholder. When ``heading`` is false the ``#`` title line is
    omitted, so the text can sit under an existing heading.

    Every input is validated before anything is rendered, and no unvalidated
    input text reaches the output. The result ends with a newline and is
    identical for identical inputs.
    """
    audience_text = _label(audience, "audience")
    header_label = _NONE_TEXT if label is None else _label(label, "label")
    boundary = boundary_for(day)
    lines: list[str] = []
    if heading:
        lines.extend(["# Daily spend-cap reset boundary", ""])
    lines.extend(
        [
            f"- Local date: {boundary.local_date.isoformat()}",
            f"- Zone suffix: {boundary.zone_suffix}",
            f"- Local wall time: {boundary.local_wall}",
            f"- UTC reset instant: {boundary.utc_iso}",
            f"- UTC reset instant with offset: {boundary.utc_offset_iso}",
            f"- UTC hour: {boundary.hour_text}",
            f"- Day length: {boundary.day_hours_text}",
            f"- Transition: {_transition_text(boundary)}",
            f"- Audience: {audience_text}",
            f"- Label: {header_label}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_transition_table_markdown(
    start: Any,
    end: Any,
    *,
    heading: bool = True,
) -> str:
    """Render every reset boundary in ``[start, end)`` as a Markdown table.

    ``start`` and ``end`` are dates or ``YYYY-MM-DD`` strings and follow the
    rules of :func:`boundaries_between`. The table lists exactly the
    boundaries :func:`boundaries_between` returns, in the same ascending
    order, with one row per boundary. A range with no boundary renders the
    fixed text ``No reset boundaries in this range.`` instead of an empty
    table. When ``heading`` is false the ``#`` title line is omitted.
    """
    rows = boundaries_between(start, end)
    lines: list[str] = []
    if heading:
        lines.extend(["# Daily spend-cap reset boundaries", ""])
    if not rows:
        lines.append(_EMPTY_RANGE_TEXT)
        return "\n".join(lines) + "\n"
    lines.extend(_table(_TABLE_HEADERS, [_row(boundary) for boundary in rows]))
    return "\n".join(lines) + "\n"
