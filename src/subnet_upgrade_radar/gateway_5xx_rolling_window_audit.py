"""Audit gateway 5xx error events with two rolling windows (stdlib only).

The audit separates two questions that an incident review asks about the same
stream of upstream gateway failures:

* **Recent, active failures** -- events inside the short, 15 minute window
  that ends at the reference time. ``recent_open`` is ``True`` while at least
  one such failure is still inside the window.
* **Aging, 24 hour history** -- events inside the long window that ends at the
  same reference time. Those events are still counted after they leave the
  recent window, so a day-long incident total survives the short window
  expiring.

Both windows are *half-open*: an event counts when
``as_of - window < occurred_at <= as_of``. An event that happened exactly
``RECENT_WINDOW_SECONDS`` before ``as_of`` has aged out of the recent window,
and an event that happened exactly ``HISTORY_WINDOW_SECONDS`` before ``as_of``
has aged out of the 24 hour history. Nothing survives beyond the history
window: ``valid_events`` always equals ``expired_events`` plus
``history.events``.

The audit is *injected*: nothing here reads a clock, opens a socket, reads a
file or uses randomness, so equal inputs always produce equal output. The
reference time comes from the caller as ``as_of``.

An input item may be a mapping or an object exposing the same attributes:

* ``occurred_at`` (required): ``datetime`` (timezone-aware, or naive and
  assumed UTC), an ISO-8601 string, or an epoch in seconds.
* ``status`` (required): an HTTP status integer. Only ``500..599`` (5xx) are
  error events. Anything else -- ``200``, ``404``, ``429`` -- is returned in
  :attr:`Gateway5xxAudit.ignored_statuses` so gaps are visible; values that
  are not integers (bools included) are returned in
  :attr:`Gateway5xxAudit.invalid_items`.
* ``service`` (optional): a non-blank string naming the gateway or upstream
  service, used for the per-service breakdown. Blank and non-string values are
  treated as absent.
* ``route`` (optional), ``count`` (optional): carried through for grouping and
  weighting. ``count`` defaults to ``1`` and must be a positive integer;
  anything else sends the item to :attr:`Gateway5xxAudit.invalid_items`.
* ``event_id`` (optional): a non-blank string used to drop exact duplicates.
  Without one, content-equal events (same timestamp, status, service, route
  and count) are counted once.

An item whose ``occurred_at`` is missing or unparseable is *unusable*: it is
reported in :attr:`Gateway5xxAudit.invalid_items` and its contents are never
copied into a message. An event whose timestamp lies in the future relative
to ``as_of`` is also unusable, because it is not in either window. Stray
inputs -- strings, bytes, mappings passed where the event list belongs -- and
a malformed ``as_of`` raise ``TypeError``. Every less serious defect is
reported instead of raised, so one bad row cannot hide the rest of the stream.

Only items that cannot be placed in time are tied to the stream: they are the
ones that make the stream *order-sensitive*. ``invalid_items``,
``invalid_reasons`` and ``ignored_statuses`` list stream positions (0-based)
of the items they describe, so permuting a stream that has none of those
problems never changes the audit. Events are ordered by timestamp and
content, not by position, so reordering accepted events leaves every count
and every serialized field unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "DEFAULT_RECENT_WINDOW_SECONDS",
    "DEFAULT_HISTORY_WINDOW_SECONDS",
    "HISTORY_WINDOW_SECONDS",
    "RECENT_WINDOW_SECONDS",
    "SERVICES_LIMIT",
    "Gateway5xxAudit",
    "Gateway5xxEvent",
    "ServiceWindowCounts",
    "WindowCounts",
    "auditGateway5xxRollingWindow",
    "audit_gateway_5xx_rolling_window",
    "formatGateway5xxAuditMarkdown",
    "main",
]

#: Width of the recent, active failure window: 15 minutes, in seconds.
RECENT_WINDOW_SECONDS = 15 * 60
#: Width of the aging historical incident window: 24 hours, in seconds.
HISTORY_WINDOW_SECONDS = 24 * 60 * 60
#: Default width of the recent window.
DEFAULT_RECENT_WINDOW_SECONDS = RECENT_WINDOW_SECONDS
#: Default width of the history window.
DEFAULT_HISTORY_WINDOW_SECONDS = HISTORY_WINDOW_SECONDS
#: Largest number of services kept in a breakdown before it is cut off.
SERVICES_LIMIT = 1000

#: Low and high ends of the gateway failure status range, inclusive.
MIN_5XX_STATUS = 500
MAX_5XX_STATUS = 599

#: How many entries of each list survive in :meth:`Gateway5xxAudit.to_dict`.
_SERIALIZED_LIMIT = 100

_STATUS_FIELDS = ("status", "status_code")
_TIMESTAMP_FIELDS = ("occurred_at", "timestamp")
_COUNT_FIELDS = ("count", "weight")
_IDENTIFIER_FIELDS = ("event_id", "id")


def _field(source: Any, name: str) -> Any:
    """Read ``name`` from a mapping or an object; ``None`` when absent."""
    if isinstance(source, Mapping):
        return source.get(name)
    try:
        return getattr(source, name)
    except Exception:
        # A property that raises leaves the value absent; an attribute that
        # is missing already raised AttributeError.
        return None


def _first_field(source: Any, names: tuple[str, ...]) -> Any:
    """Return the first non-``None`` value among ``names``."""
    for name in names:
        value = _field(source, name)
        if value is not None:
            return value
    return None


def _epoch_seconds(value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("epoch must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("epoch must be finite")
    if value < 0:
        raise ValueError("epoch must be non-negative")
    return float(value)


def _parse_as_of(value: Any) -> datetime:
    """Coerce the reference time to an aware UTC datetime.

    ``as_of`` accepts an aware ``datetime``, a naive ``datetime`` (assumed
    UTC), an ISO-8601 string, or a non-negative epoch in seconds. Anything
    else raises ``TypeError``; an unparseable or out-of-range value raises
    ``ValueError``.
    """
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("as_of: must not be blank")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"as_of: invalid ISO-8601 timestamp {value!r}") from exc
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            seconds = _epoch_seconds(value)
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError) as exc:
            raise ValueError("as_of: epoch is outside the supported range") from exc
    else:
        raise TypeError(
            f"as_of: expected a datetime, ISO-8601 string or epoch, "
            f"got {type(value).__name__}"
        )
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_occurred_at(value: Any) -> datetime:
    """Coerce an event timestamp to an aware UTC datetime.

    Accepts the same forms as :func:`_parse_as_of`, including an epoch in
    seconds. Raises ``TypeError`` for a value of the wrong type and
    ``ValueError`` for a value that does not parse.
    """
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("event timestamp is blank")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"event timestamp {value!r} is not ISO-8601") from exc
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            seconds = _epoch_seconds(value)
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError) as exc:
            raise ValueError("event epoch is outside the supported range") from exc
    else:
        raise TypeError(
            f"expected a datetime, ISO-8601 string or epoch, "
            f"got {type(value).__name__}"
        )
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    """Format an aware UTC datetime as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _optional_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def _event_count(source: Any) -> int | None:
    """Return the event weight, or ``None`` when the declared count is unusable."""
    raw = _first_field(source, _COUNT_FIELDS)
    if raw is None:
        return 1
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return None
    return raw


def _is_5xx_status(raw: Any) -> bool:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return False
    return MIN_5XX_STATUS <= raw <= MAX_5XX_STATUS


@dataclass(frozen=True)
class Gateway5xxEvent:
    """One accepted gateway 5xx event, normalized and timestamped in UTC.

    Attributes:
        occurred_at: Event time as an aware UTC datetime.
        status: HTTP status in ``500..599``.
        service: Trimmed service name, or ``None`` when none was given.
        route: Trimmed request route, or ``None``.
        count: Weight of the event, a positive integer (default ``1``).
        event_id: Caller-supplied identifier, or ``None``.
    """

    occurred_at: datetime
    status: int
    service: str | None = field(default=None)
    route: str | None = field(default=None)
    count: int = 1
    event_id: str | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the event."""
        return {
            "occurred_at": _iso(self.occurred_at),
            "status": self.status,
            "service": self.service,
            "route": self.route,
            "count": self.count,
            "event_id": self.event_id,
        }


@dataclass(frozen=True)
class WindowCounts:
    """Event counts inside one half-open window ``(as_of - width, as_of]``."""

    window_seconds: float
    window: str
    events: int = 0
    errors: int = 0
    first_occurred_at: datetime | None = None
    last_occurred_at: datetime | None = None

    @property
    def first_seen(self) -> str | None:
        """ISO-8601 UTC stamp of the oldest event in the window, if any."""
        return None if self.first_occurred_at is None else _iso(self.first_occurred_at)

    @property
    def last_seen(self) -> str | None:
        """ISO-8601 UTC stamp of the newest event in the window, if any."""
        return None if self.last_occurred_at is None else _iso(self.last_occurred_at)

    @property
    def empty(self) -> bool:
        """``True`` when the window holds no events."""
        return self.events == 0

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the counts."""
        return {
            "window_seconds": self.window_seconds,
            "window": self.window,
            "events": self.events,
            "errors": self.errors,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


@dataclass(frozen=True)
class ServiceWindowCounts:
    """Per-service counts inside both windows.

    ``recent_events`` counts events in the recent window and ``history_events``
    counts every event in the 24 hour window, so ``history_events >=
    recent_events``. A window's ``errors`` are the sum of the counts of its
    events, while ``events`` counts events. Services are ordered by
    ``history_events`` descending, then ``recent_events`` descending, then the
    service name; services beyond ``services_limit`` are left out and the
    number left out is reported in :attr:`Gateway5xxAudit.services_omitted`.
    """

    service: str
    recent_events: int = 0
    history_events: int = 0
    first_occurred_at: datetime | None = None
    last_occurred_at: datetime | None = None

    @property
    def first_seen(self) -> str | None:
        """ISO-8601 UTC stamp of the oldest event for the service, if any."""
        return None if self.first_occurred_at is None else _iso(self.first_occurred_at)

    @property
    def last_seen(self) -> str | None:
        """ISO-8601 UTC stamp of the newest event for the service, if any."""
        return None if self.last_occurred_at is None else _iso(self.last_occurred_at)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the counts."""
        return {
            "service": self.service,
            "recent_events": self.recent_events,
            "history_events": self.history_events,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


@dataclass(frozen=True)
class Gateway5xxAudit:
    """Result of :func:`auditGateway5xxRollingWindow`.

    Attributes:
        as_of: Reference time in UTC; both windows end here.
        recent_window_seconds: Width of the recent window (default 15 minutes).
        history_window_seconds: Width of the history window (default 24 hours).
        recent: Counts for the recent, active failure window.
        history: Counts for the aging 24 hour incident window.
        services: Per-service breakdown, ordered and capped as described on
            :class:`ServiceWindowCounts`.
        services_omitted: Number of services left out of ``services``.
        events: Every distinct accepted 5xx event in the history window:
            the copy of a repeated event that lands in the history window, or
            otherwise the first copy seen. Ordered by timestamp, then service,
            route, status and event id.
        expired_events: 5xx events that are older than the history window and
            therefore count in neither window.
        valid_events: Accepted 5xx events in either window, including ones
            dropped from ``events`` and ``services`` by the caps.
        duplicates: Events skipped because an identical event was already
            counted.
        invalid_items: Positions of input items that could not be used.
        invalid_reasons: Parallel reasons, in fixed wording.
        ignored_statuses: Positions of events whose status is not 5xx.
        status_counts: History-window 5xx error counts by status.
        recent_open: ``True`` while the recent window holds a 5xx event.
        aging_events: History-window events that have left the recent window.
        errored: ``True`` when ``invalid_items`` is non-empty.

    ``events`` and ``services`` are immutable tuples built by the audit, so
    callers may compare two audits directly; the caps only bound what is
    serialized.
    """

    as_of: datetime
    recent_window_seconds: float = DEFAULT_RECENT_WINDOW_SECONDS
    history_window_seconds: float = DEFAULT_HISTORY_WINDOW_SECONDS
    recent: WindowCounts = field(default_factory=WindowCounts)
    history: WindowCounts = field(default_factory=WindowCounts)
    services: tuple[ServiceWindowCounts, ...] = ()
    services_omitted: int = 0
    events: tuple[Gateway5xxEvent, ...] = ()
    expired_events: int = 0
    valid_events: int = 0
    duplicates: int = 0
    invalid_items: tuple[int, ...] = ()
    invalid_reasons: tuple[str, ...] = ()
    ignored_statuses: tuple[int, ...] = ()
    status_counts: dict[int, int] = field(default_factory=dict)
    recent_open: bool = False
    aging_events: int = 0
    errored: bool = False

    @property
    def as_of_iso(self) -> str:
        """Reference time as ``YYYY-MM-DDTHH:MM:SSZ``."""
        return _iso(self.as_of)

    @property
    def active_events(self) -> int:
        """Alias of ``recent.errors``: 5xx events in the recent window."""
        return self.recent.errors

    @property
    def historical_events(self) -> int:
        """Alias of ``history.errors``: 5xx events in the 24 hour window."""
        return self.history.errors

    @property
    def has_recent_failures(self) -> bool:
        """Alias of ``recent_open``."""
        return self.recent_open

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the audit.

        ``events`` is capped at the 100 most recent entries and the list
        fields at 100 entries each; every count -- including
        ``valid_events`` and ``services_omitted`` -- still covers the whole
        stream. Keys are emitted sorted.
        """
        return {
            "as_of": self.as_of_iso,
            "recent_window_seconds": self.recent_window_seconds,
            "history_window_seconds": self.history_window_seconds,
            "recent": self.recent.to_dict(),
            "history": self.history.to_dict(),
            "recent_open": self.recent_open,
            "aging_events": self.aging_events,
            "valid_events": self.valid_events,
            "expired_events": self.expired_events,
            "duplicates": self.duplicates,
            "services": [item.to_dict() for item in self.services[:_SERIALIZED_LIMIT]],
            "services_omitted": self.services_omitted,
            "events": [
                item.to_dict() for item in self.events[-_SERIALIZED_LIMIT:]
            ],
            "status_counts": {
                str(status): count for status, count in sorted(self.status_counts.items())
            },
            "invalid_items": list(self.invalid_items[:_SERIALIZED_LIMIT]),
            "invalid_reasons": list(self.invalid_reasons[:_SERIALIZED_LIMIT]),
            "ignored_statuses": list(self.ignored_statuses[:_SERIALIZED_LIMIT]),
            "errored": self.errored,
        }

    def to_json(self) -> str:
        """Return :meth:`to_dict` as canonical JSON (sorted keys)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def _audit_item(
    index: int,
    item: Any,
    as_of: datetime,
    recent_window: float,
    history_window: float,
) -> tuple[str, Any]:
    """Classify one input item into a tagged result.

    Returns one of ``("invalid", reason)``, ``("ignored", None)``,
    ``("expired", (event, False))`` or ``("accepted", (event, is_recent))``.
    """
    if not _looks_like_event(item):
        return "invalid", "expected a mapping or event object"

    raw_occurred = _first_field(item, _TIMESTAMP_FIELDS)
    if raw_occurred is None:
        return "invalid", "missing occurred_at"
    try:
        occurred = _parse_occurred_at(raw_occurred)
    except (TypeError, ValueError, OverflowError):
        return "invalid", "unparseable occurred_at"
    if occurred > as_of:
        return "invalid", "occurred_at is in the future"

    raw_status = _first_field(item, _STATUS_FIELDS)
    if not _is_5xx_status(raw_status):
        if isinstance(raw_status, int) and not isinstance(raw_status, bool):
            return "ignored", None
        return "invalid", "status is not an HTTP status integer"

    weight = _event_count(item)
    if weight is None:
        return "invalid", "count must be a positive integer"

    event = Gateway5xxEvent(
        occurred_at=occurred,
        status=raw_status,
        service=_optional_text(_field(item, "service")),
        route=_optional_text(_field(item, "route")),
        count=weight,
        event_id=_optional_text(_first_field(item, _IDENTIFIER_FIELDS)),
    )

    if _at_or_beyond(as_of - occurred, history_window):
        return "expired", (event, False)
    return "accepted", (event, not _at_or_beyond(as_of - occurred, recent_window))


def _at_or_beyond(age: timedelta, window_seconds: float) -> bool:
    """True when ``age`` is outside the half-open window of that width.

    A window holds events with ``age < window_seconds``. Whole-second widths
    are compared with ``timedelta`` arithmetic so an event exactly one window
    old never lands on the wrong side through float rounding.
    """
    whole = int(window_seconds)
    if whole == window_seconds:
        return age >= timedelta(seconds=whole)
    return age >= timedelta(seconds=window_seconds)


def _looks_like_event(item: Any) -> bool:
    """True for a mapping, or an object that exposes the event attributes."""
    if isinstance(item, Mapping):
        return True
    return all(hasattr(item, name) for name in ("occurred_at", "status"))


def _event_identity(event: Gateway5xxEvent) -> tuple[Any, ...]:
    """Return the de-duplication key for an accepted event.

    The same ``event_id`` always names the same event; without one, equal
    timestamp, status, service, route and count mean the same content.
    """
    if event.event_id is not None:
        return ("id", event.event_id)
    return (
        "content",
        event.occurred_at,
        event.status,
        event.service,
        event.route,
        event.count,
    )


def _sort_key(event: Gateway5xxEvent) -> tuple[datetime, str, str, int, str | None]:
    """Return the total ordering used for the accepted events."""
    return (
        event.occurred_at,
        event.service or "",
        event.route or "",
        event.status,
        event.event_id or "",
    )


def _validate_window(width: Any, where: str) -> float:
    if isinstance(width, bool) or not isinstance(width, (int, float)):
        raise TypeError(f"{where}: expected a number of seconds")
    if not math.isfinite(width) or width <= 0:
        raise ValueError(f"{where}: must be a finite, positive number of seconds")
    return float(width)


def _validate_services_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("services_limit: expected an integer")
    if value < 0:
        raise ValueError("services_limit: must not be negative")
    return value


def auditGateway5xxRollingWindow(
    events: Iterable[Any] | None,
    as_of: Any,
    *,
    recent_window_seconds: float = DEFAULT_RECENT_WINDOW_SECONDS,
    history_window_seconds: float = DEFAULT_HISTORY_WINDOW_SECONDS,
    services_limit: int = SERVICES_LIMIT,
) -> Gateway5xxAudit:
    """Split gateway 5xx events into recent active failures and 24 hour history.

    Args:
        events: Iterable of event mappings (or event objects). ``None`` is an
            empty stream. Strings, bytes and mappings passed where the list
            belongs raise ``TypeError``.
        as_of: Reference time both windows end at: an aware ``datetime``, a
            naive ``datetime`` (assumed UTC), an ISO-8601 string or a
            non-negative epoch in seconds. It is required: there is no clock.
        recent_window_seconds: Width of the recent window; default 15 minutes.
            A value at least as wide as the history window treats the whole
            history as recent.
        history_window_seconds: Width of the history window; default 24 hours.
        services_limit: Largest number of services kept in the breakdown;
            default :data:`SERVICES_LIMIT`.

    Returns:
        A :class:`Gateway5xxAudit`. The windows are half-open: an event at
        ``as_of - recent_window_seconds`` has left the recent window, an
        event at ``as_of - history_window_seconds`` has left the history, and
        anything older is expired. Events are de-duplicated before they are
        classified, so a repeated event is counted once no matter which
        window the copy lands in; when a repeat appears both inside and
        outside the history window, the copy inside the history window is
        kept. Non-5xx statuses never count in either window.

    Raises:
        TypeError: if ``events`` is not an iterable of events, if ``as_of``
            has the wrong type, or if a window width or the limit is not a
            number.
        ValueError: if ``as_of`` does not parse or is out of range, or if a
            window width is not a finite positive number or the limit is
            negative.
    """
    if events is None:
        stream: Iterable[Any] = ()
    elif isinstance(events, (str, bytes, bytearray, Mapping)) or not isinstance(
        events, Iterable
    ):
        raise TypeError("events must be an iterable of gateway 5xx events")
    else:
        stream = events

    reference = _parse_as_of(as_of)
    recent_window = _validate_window(recent_window_seconds, "recent_window_seconds")
    history_window = _validate_window(history_window_seconds, "history_window_seconds")
    limit = _validate_services_limit(services_limit)

    invalid_items: list[int] = []
    invalid_reasons: list[str] = []
    ignored_statuses: list[int] = []
    accepted: list[tuple[Gateway5xxEvent, bool]] = []
    # identity -> "counted" for events already kept in a window, or "expired"
    # for duplicates of an event that only ever appeared outside the history.
    outcomes: dict[tuple[Any, ...], str] = {}
    duplicates = 0
    valid_events = 0

    for index, item in enumerate(stream):
        outcome, payload = _audit_item(
            index, item, reference, recent_window, history_window
        )
        if outcome == "invalid":
            invalid_items.append(index)
            invalid_reasons.append(payload)
            continue
        if outcome == "ignored":
            ignored_statuses.append(index)
            continue
        event, is_recent = payload
        identity = _event_identity(event)
        previous = outcomes.get(identity)
        if previous is not None:
            duplicates += 1
            # A copy that lands in the history window wins over an expired
            # copy that was seen first; any other repeat is skipped.
            if previous != "expired" or outcome == "expired":
                continue
        else:
            valid_events += 1
        if outcome == "expired":
            outcomes[identity] = "expired"
            continue
        outcomes[identity] = "counted"
        accepted.append((event, is_recent))

    accepted.sort(key=lambda pair: _sort_key(pair[0]))

    recent_events = 0
    recent_errors = 0
    recent_first: datetime | None = None
    recent_last: datetime | None = None
    history_events = 0
    history_errors = 0
    history_first: datetime | None = None
    history_last: datetime | None = None
    status_counts: dict[int, int] = {}
    # service -> [recent_events, history_events, first, last]
    buckets: dict[str, list[Any]] = {}
    ordered_events: list[Gateway5xxEvent] = []

    for event, is_recent in accepted:
        ordered_events.append(event)
        history_events += 1
        history_errors += event.count
        if history_first is None or event.occurred_at < history_first:
            history_first = event.occurred_at
        if history_last is None or event.occurred_at > history_last:
            history_last = event.occurred_at
        if is_recent:
            recent_events += 1
            recent_errors += event.count
            if recent_first is None or event.occurred_at < recent_first:
                recent_first = event.occurred_at
            if recent_last is None or event.occurred_at > recent_last:
                recent_last = event.occurred_at
        status_counts[event.status] = status_counts.get(event.status, 0) + event.count

        name = event.service or "(unspecified)"
        bucket = buckets.get(name)
        if bucket is None:
            bucket = [0, 0, None, None]
            buckets[name] = bucket
        if is_recent:
            bucket[0] += event.count
        bucket[1] += event.count
        if bucket[2] is None or event.occurred_at < bucket[2]:
            bucket[2] = event.occurred_at
        if bucket[3] is None or event.occurred_at > bucket[3]:
            bucket[3] = event.occurred_at

    ranked = sorted(
        buckets.items(),
        key=lambda pair: (-pair[1][1], -pair[1][0], pair[0]),
    )
    kept = ranked[:limit]
    services = tuple(
        ServiceWindowCounts(
            service=name,
            recent_events=counts[0],
            history_events=counts[1],
            first_occurred_at=counts[2],
            last_occurred_at=counts[3],
        )
        for name, counts in kept
    )

    return Gateway5xxAudit(
        as_of=reference,
        recent_window_seconds=recent_window,
        history_window_seconds=history_window,
        recent=WindowCounts(
            window_seconds=recent_window,
            window="recent",
            events=recent_events,
            errors=recent_errors,
            first_occurred_at=recent_first,
            last_occurred_at=recent_last,
        ),
        history=WindowCounts(
            window_seconds=history_window,
            window="history",
            events=history_events,
            errors=history_errors,
            first_occurred_at=history_first,
            last_occurred_at=history_last,
        ),
        services=services,
        services_omitted=len(ranked) - len(kept),
        events=tuple(ordered_events),
        expired_events=valid_events - history_events,
        valid_events=valid_events,
        duplicates=duplicates,
        invalid_items=tuple(invalid_items),
        invalid_reasons=tuple(invalid_reasons),
        ignored_statuses=tuple(ignored_statuses),
        status_counts=dict(sorted(status_counts.items())),
        recent_open=recent_errors > 0,
        aging_events=history_errors - recent_errors,
        errored=bool(invalid_items),
    )


audit_gateway_5xx_rolling_window = auditGateway5xxRollingWindow


def _duration_text(seconds: float) -> str:
    """Render a window width compactly: ``24h``, ``15m``, ``45s``."""
    if float(seconds).is_integer():
        whole = int(seconds)
        if whole >= 3600 and whole % 3600 == 0:
            return f"{whole // 3600}h"
        if whole >= 60 and whole % 60 == 0:
            return f"{whole // 60}m"
        return f"{whole}s"
    return f"{seconds}s"


def formatGateway5xxAuditMarkdown(audit: Gateway5xxAudit) -> str:
    """Render an audit as a short, deterministic Markdown report.

    The report lists the reference time, the recent window status, the 24 hour
    history counts, per-service counts, status counts and any input problems.
    Messages from the input are never included; invalid rows are reported by
    position and reason only.
    """
    if not isinstance(audit, Gateway5xxAudit):
        raise TypeError("audit must be a Gateway5xxAudit")
    lines = [
        "# Gateway 5xx rolling-window audit",
        "",
        f"Reference time: {audit.as_of_iso}",
        f"Recent window: {_duration_text(audit.recent_window_seconds)}",
        f"History window: {_duration_text(audit.history_window_seconds)}",
        "",
        "## Recent active failures",
        "",
    ]
    if audit.recent_open:
        lines.append(
            f"- {audit.recent.errors} 5xx error(s) in the last "
            f"{_duration_text(audit.recent_window_seconds)} "
            f"({audit.recent.events} event(s)); still open."
        )
        lines.append(
            f"- First seen: {audit.recent.first_seen}; last seen: "
            f"{audit.recent.last_seen}."
        )
    else:
        lines.append(
            f"- No 5xx errors in the last "
            f"{_duration_text(audit.recent_window_seconds)}; the recent window is clear."
        )
    lines += [
        "",
        "## 24h history",
        "",
        f"- {audit.history.errors} 5xx error(s) across {audit.history.events} event(s).",
        f"- Aging (outside the recent window): {audit.aging_events} error(s).",
        f"- Expired (older than the history window): {audit.expired_events} event(s).",
        f"- Duplicates skipped: {audit.duplicates}.",
        "",
        "## Services",
        "",
    ]
    if audit.services:
        for row in audit.services:
            lines.append(
                f"- {row.service}: recent={row.recent_events}, "
                f"history={row.history_events}"
            )
        if audit.services_omitted:
            lines.append(f"- {audit.services_omitted} more service(s) omitted.")
    else:
        lines.append("- None.")
    lines += ["", "## Status codes", ""]
    if audit.status_counts:
        for status, count in sorted(audit.status_counts.items()):
            lines.append(f"- {status}: {count} error(s)")
    else:
        lines.append("- None.")
    lines += ["", "## Input problems", ""]
    if audit.invalid_items:
        for index, reason in zip(audit.invalid_items, audit.invalid_reasons):
            lines.append(f"- Row {index}: {reason}.")
    else:
        lines.append("- None.")
    if audit.ignored_statuses:
        lines.append(
            f"- Non-5xx statuses ignored at row(s): "
            f"{', '.join(str(i) for i in audit.ignored_statuses)}."
        )
    return "\n".join(lines) + "\n"


def _parse_cli_events(path: str) -> list[Any]:
    if path == "-":
        raw = json.load(sys.stdin)
    else:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("events file must hold a JSON list")
    return raw


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: audit a JSON event list and print the report.

    Exit status is ``0`` on success, ``1`` when the input contains invalid
    rows, and ``2`` when the arguments or the file cannot be used.
    """
    parser = argparse.ArgumentParser(
        prog="gateway-5xx-rolling-window-audit",
        description="Separate recent (<15m) gateway 5xx failures from 24h history.",
    )
    parser.add_argument("events", help="path to a JSON list of events, or '-' for stdin")
    parser.add_argument("--as-of", required=True, help="reference time, ISO-8601 or epoch seconds")
    parser.add_argument(
        "--recent-window-seconds",
        type=float,
        default=DEFAULT_RECENT_WINDOW_SECONDS,
        help="recent window width in seconds (default 900)",
    )
    parser.add_argument(
        "--history-window-seconds",
        type=float,
        default=DEFAULT_HISTORY_WINDOW_SECONDS,
        help="history window width in seconds (default 86400)",
    )
    parser.add_argument("--json", action="store_true", help="emit canonical JSON instead of Markdown")
    args = parser.parse_args(argv)

    try:
        events = _parse_cli_events(args.events)
        audit = auditGateway5xxRollingWindow(
            events,
            args.as_of,
            recent_window_seconds=args.recent_window_seconds,
            history_window_seconds=args.history_window_seconds,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(audit.to_json())
    else:
        print(formatGateway5xxAuditMarkdown(audit), end="")
    return 1 if audit.errored else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
