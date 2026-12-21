"""Audit Nitro host autoscaler scale-up/scale-down events (pure stdlib).

A *scale event* records one autoscaler decision for a Nitro host pool::

    {
        "timestamp": "2026-01-01T00:00:00Z",  # required; datetime or ISO-8601
        "action": "scale_up",                  # required; scale_up / scale_down
        "host_pool": "nitro-main",             # optional; grouping key
        "from_capacity": 4,                    # optional; non-negative int
        "to_capacity": 6,                      # optional; non-negative int
    }

``timestamp`` accepts a timezone-aware ``datetime`` or an ISO-8601 string; a
naive ``datetime`` or an offset-less string is read as UTC, while an
unparseable value raises ``ValueError``.  ``action`` is case-insensitive and
accepts the ``scale_up`` / ``scale_down`` spellings plus the ``up`` / ``down``
short forms and hyphenated variants.  ``from_capacity`` and ``to_capacity``
are optional; when both are present, the direction of ``to_capacity -
from_capacity`` must agree with ``action``.  ``host_pool`` defaults to
``"default"``.

Everything here is pure: standard library only, no I/O, no clock reads and no
randomness, so equal inputs always produce equal reports.  Events are grouped
by ``host_pool`` and each pool is walked in chronological order (ties keep
input order).

Cooldown model
--------------

An *effective cooldown* is the configured ``cooldown_s`` minus the seconds a
prior direction switch has already consumed::

    effective_cooldown_s = max(0, cooldown_s - (now - last_switch_time))

``last_switch_time`` is the timestamp of the pool's most recent event that
reversed direction (its action differs from the event before it).  Without a
prior reversal the effective cooldown is the full configured ``cooldown_s``.
A same-direction repeat never moves ``last_switch_time``.  Every event after a
pool's first is a cooldown violation when its gap to the previous event is
strictly smaller than the effective cooldown at that moment; a gap exactly
equal to the effective cooldown is compliant.

Thrash detection
----------------

A *reversal* is a direction switch: two consecutive events in one host pool
whose actions differ.  It is either close or far depending on the gap between
those two events: close when the gap is at most ``thrash_window_s`` (the
boundary is inclusive), far otherwise.  A run is a maximal sequence of
consecutive close reversals (a same-direction repeat, or a far reversal, ends
it).  A run of at least ``thrash_min_switches`` reversals is one
:class:`ThrashIncident`; it spans from the first event that opened the run's
first reversal to the last event that closed the run's last reversal.

Findings are ``(index, code)`` pairs ordered by index then code:

* :data:`FINDING_COOLDOWN_VIOLATION` -- one per cooldown violation, attributed
  to the violating event's input index.
* :data:`FINDING_THRASH` -- one per reversal in a thrashing incident *after*
  the first, attributed to the input index of the event that closed it.

:func:`auditScaleEvents` returns a :class:`ScaleAuditReport`; the report is
compliant when it has no findings.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "ACTION_SCALE_DOWN",
    "ACTION_SCALE_UP",
    "ACTIONS",
    "AUDIT_CLEAN",
    "AUDIT_VIOLATION",
    "DEFAULT_COOLDOWN_S",
    "DEFAULT_THRASH_MIN_SWITCHES",
    "DEFAULT_THRASH_WINDOW_S",
    "FINDING_COOLDOWN_VIOLATION",
    "FINDING_THRASH",
    "MAX_SECONDS",
    "ScaleAuditReport",
    "ScaleEvent",
    "ScaleEventAudit",
    "ThrashIncident",
    "auditScaleEvents",
    "audit_scale_events",
    "parseScaleEvent",
    "parse_scale_event",
]

#: Canonical scale-up action label.
ACTION_SCALE_UP = "scale_up"
#: Canonical scale-down action label.
ACTION_SCALE_DOWN = "scale_down"
#: Ordered canonical action labels.
ACTIONS = (ACTION_SCALE_UP, ACTION_SCALE_DOWN)

#: Default cooldown between two scale actions, in seconds.
DEFAULT_COOLDOWN_S = 300.0
#: Default window in which a direction reversal counts as close, in seconds.
DEFAULT_THRASH_WINDOW_S = 600.0
#: Default number of close reversals that make up a thrashing incident.
DEFAULT_THRASH_MIN_SWITCHES = 3
#: Largest cooldown or thrash window accepted: seven days, in seconds.
MAX_SECONDS = 7 * 24 * 60 * 60

#: Finding code for an event inside the effective cooldown.
FINDING_COOLDOWN_VIOLATION = "ASE001"
#: Finding code for a reversal inside a thrashing incident.
FINDING_THRASH = "ASE002"

#: Compliance status of a report without findings.
AUDIT_CLEAN = "clean"
#: Compliance status of a report with at least one finding.
AUDIT_VIOLATION = "violation"

_ACTION_ALIASES: dict[str, str] = {
    "scale_up": ACTION_SCALE_UP,
    "scale-up": ACTION_SCALE_UP,
    "scaleup": ACTION_SCALE_UP,
    "up": ACTION_SCALE_UP,
    "scale_down": ACTION_SCALE_DOWN,
    "scale-down": ACTION_SCALE_DOWN,
    "scaledown": ACTION_SCALE_DOWN,
    "down": ACTION_SCALE_DOWN,
}

_ACTION_FIELDS = ("action", "kind")
_TIMESTAMP_FIELDS = ("timestamp", "at", "ts", "time")
_POOL_FIELDS = ("host_pool", "pool")
_CAPACITY_FROM_FIELDS = ("from_capacity", "capacity_from", "previous_capacity")
_CAPACITY_TO_FIELDS = ("to_capacity", "capacity_to", "target_capacity")
_BAD_EVENT_TYPES = (str, bytes, bytearray, list, tuple, set, frozenset)


def _field(source: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping or an object attribute."""
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _first_field(source: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """Return the first present, non-``None`` value among ``names``."""
    for name in names:
        value = _field(source, name)
        if value is not None:
            return value
    return default


def _as_utc(value: Any, where: str) -> datetime:
    """Coerce a datetime or ISO-8601 string to a timezone-aware UTC value."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{where}: empty timestamp")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{where}: invalid ISO-8601 timestamp {value!r}") from exc
    else:
        raise ValueError(f"{where}: expected a datetime or ISO-8601 string")
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    """Render a UTC datetime as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _round_seconds(value: float) -> int | float:
    """Round a second count to six places, returning an int when exact."""
    rounded = round(float(value), 6)
    if rounded == int(rounded):
        return int(rounded)
    return rounded


def _normalize_action(value: Any, where: str) -> str:
    """Return the canonical action label for ``value``."""
    if not isinstance(value, str):
        raise ValueError(f"{where}: action must be a string")
    lowered = value.strip().lower()
    try:
        return _ACTION_ALIASES[lowered]
    except KeyError:
        raise ValueError(
            f"{where}: unknown action {value!r}; expected one of {', '.join(ACTIONS)}"
        ) from None


def _optional_capacity(value: Any, where: str) -> int | None:
    """Validate an optional non-negative integer capacity."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: capacity must be an integer")
    if value < 0:
        raise ValueError(f"{where}: capacity must be non-negative")
    return value


def _optional_pool(value: Any, where: str) -> str:
    """Validate the optional host-pool label, defaulting to ``"default"``."""
    if value is None:
        return "default"
    if not isinstance(value, str):
        raise ValueError(f"{where}: host_pool must be a string")
    text = value.strip()
    return text or "default"


@dataclass(frozen=True)
class ScaleEvent:
    """One validated autoscaler scale event.

    Attributes:
        timestamp: UTC time of the event.
        action: Canonical action label, ``"scale_up"`` or ``"scale_down"``.
        host_pool: Pool the event applies to; ``"default"`` when unspecified.
        from_capacity: Capacity before the event, when given.
        to_capacity: Capacity after the event, when given.
        index: Position in the audited input, or ``None`` for a bare event.
    """

    timestamp: datetime
    action: str
    host_pool: str = "default"
    from_capacity: int | None = None
    to_capacity: int | None = None
    index: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _as_utc(self.timestamp, "ScaleEvent.timestamp"))
        action = _normalize_action(self.action, "ScaleEvent.action")
        object.__setattr__(self, "action", action)
        if not isinstance(self.host_pool, str):
            raise ValueError("ScaleEvent.host_pool must be a string")
        object.__setattr__(self, "host_pool", self.host_pool.strip() or "default")
        _optional_capacity(self.from_capacity, "ScaleEvent.from_capacity")
        _optional_capacity(self.to_capacity, "ScaleEvent.to_capacity")
        if self.from_capacity is not None and self.to_capacity is not None:
            delta = self.to_capacity - self.from_capacity
            if action == ACTION_SCALE_UP and delta < 0:
                raise ValueError(
                    "ScaleEvent: scale_up cannot lower capacity "
                    f"({self.from_capacity} to {self.to_capacity})"
                )
            if action == ACTION_SCALE_DOWN and delta > 0:
                raise ValueError(
                    "ScaleEvent: scale_down cannot raise capacity "
                    f"({self.from_capacity} to {self.to_capacity})"
                )
        if self.index is not None:
            if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
                raise ValueError("ScaleEvent.index must be a non-negative integer")

    @property
    def capacity_delta(self) -> int | None:
        """``to_capacity - from_capacity`` when both capacities are known."""
        if self.from_capacity is None or self.to_capacity is None:
            return None
        return self.to_capacity - self.from_capacity

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the event."""
        return {
            "timestamp": _iso(self.timestamp),
            "action": self.action,
            "host_pool": self.host_pool,
            "from_capacity": self.from_capacity,
            "to_capacity": self.to_capacity,
            "index": self.index,
        }


def parseScaleEvent(raw: Any, index: int | None = None) -> ScaleEvent:
    """Parse one raw scale-event mapping (or attribute object) into a :class:`ScaleEvent`.

    ``raw`` exposes a timestamp (``timestamp``, ``at``, ``ts`` or ``time``),
    an action (``action`` or ``kind``), optionally a host pool (``host_pool``
    or ``pool``) and before/after capacities.  Raises ``ValueError`` when a
    required field is missing or any field is malformed.  ``raw`` is never
    mutated.
    """
    where = f"event[{index}]" if index is not None else "event"
    if raw is None or isinstance(raw, _BAD_EVENT_TYPES):
        raise ValueError(f"{where}: expected a mapping or an object with a timestamp")
    if not isinstance(raw, Mapping) and not hasattr(raw, "timestamp"):
        raise ValueError(f"{where}: expected a mapping or an object with a timestamp")
    timestamp_raw = _first_field(raw, _TIMESTAMP_FIELDS)
    action_raw = _first_field(raw, _ACTION_FIELDS)
    if timestamp_raw is None:
        raise ValueError(f"{where}: missing required key 'timestamp'")
    if action_raw is None:
        raise ValueError(f"{where}: missing required key 'action'")
    return ScaleEvent(
        timestamp=_as_utc(timestamp_raw, f"{where}.timestamp"),
        action=_normalize_action(action_raw, f"{where}.action"),
        host_pool=_optional_pool(_first_field(raw, _POOL_FIELDS), f"{where}.host_pool"),
        from_capacity=_optional_capacity(
            _first_field(raw, _CAPACITY_FROM_FIELDS), f"{where}.from_capacity"
        ),
        to_capacity=_optional_capacity(
            _first_field(raw, _CAPACITY_TO_FIELDS), f"{where}.to_capacity"
        ),
        index=index,
    )


#: snake_case alias of :func:`parseScaleEvent`.
parse_scale_event = parseScaleEvent


@dataclass(frozen=True)
class ScaleEventAudit:
    """The cooldown verdict for one parsed scale event.

    Attributes:
        index: Position of the event in the audited input.
        timestamp: UTC time of the event.
        action: Canonical action label.
        host_pool: Pool the event belongs to.
        gap_s: Seconds since the previous event of the same pool, or ``None``
            for the first event.
        effective_cooldown_s: Cooldown in force for the event: ``cooldown_s``
            reduced by the time since the last direction switch.
        violation: ``True`` when the event arrived inside the effective
            cooldown.
        message: Deterministic, human-readable description.
    """

    index: int
    timestamp: datetime
    action: str
    host_pool: str
    gap_s: int | float | None
    effective_cooldown_s: int | float
    violation: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the audit."""
        return {
            "index": self.index,
            "timestamp": _iso(self.timestamp),
            "action": self.action,
            "host_pool": self.host_pool,
            "gap_s": self.gap_s,
            "effective_cooldown_s": self.effective_cooldown_s,
            "violation": self.violation,
            "message": self.message,
        }


@dataclass(frozen=True)
class ThrashIncident:
    """A run of close direction reversals inside one host pool.

    Attributes:
        host_pool: Pool the reversals belong to.
        start_index: Index of the event that opened the first reversal.
        end_index: Index of the event that closed the last reversal.
        switches: Number of direction reversals in the run.
        window_s: Elapsed seconds from the start event to the end event.
    """

    host_pool: str
    start_index: int
    end_index: int
    switches: int
    window_s: int | float

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the incident."""
        return {
            "host_pool": self.host_pool,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "switches": self.switches,
            "window_s": self.window_s,
        }


@dataclass(frozen=True)
class ScaleAuditReport:
    """The result of auditing a sequence of autoscaler scale events.

    Attributes:
        events: Parsed events, in input order.
        audits: One :class:`ScaleEventAudit` per input event, in input order.
        incidents: Thrashing incidents, ordered by ``(start_index, host_pool)``.
        findings: ``(index, code)`` pairs ordered by index then code.
        cooldown_s: Configured cooldown in seconds.
        thrash_window_s: Configured thrash window in seconds.
        thrash_min_switches: Configured reversal count for a thrash incident.
        compliant: ``True`` when no finding was recorded.
    """

    events: tuple[ScaleEvent, ...]
    audits: tuple[ScaleEventAudit, ...]
    incidents: tuple[ThrashIncident, ...]
    findings: tuple[tuple[int, str], ...]
    cooldown_s: float
    thrash_window_s: float
    thrash_min_switches: int
    compliant: bool

    @property
    def status(self) -> str:
        """``"clean"`` when compliant, otherwise ``"violation"``."""
        return AUDIT_CLEAN if self.compliant else AUDIT_VIOLATION

    @property
    def event_count(self) -> int:
        """Number of audited events."""
        return len(self.events)

    @property
    def violation_count(self) -> int:
        """Number of cooldown violations."""
        return sum(1 for audit in self.audits if audit.violation)

    @property
    def thrash_count(self) -> int:
        """Number of thrashing incidents."""
        return len(self.incidents)

    @property
    def cooldown_violations(self) -> tuple[ScaleEventAudit, ...]:
        """Audits flagged as cooldown violations, in input order."""
        return tuple(audit for audit in self.audits if audit.violation)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable mapping of the report."""
        return {
            "status": self.status,
            "compliant": self.compliant,
            "event_count": self.event_count,
            "violation_count": self.violation_count,
            "thrash_count": self.thrash_count,
            "cooldown_s": self.cooldown_s,
            "thrash_window_s": self.thrash_window_s,
            "thrash_min_switches": self.thrash_min_switches,
            "events": [event.to_dict() for event in self.events],
            "audits": [audit.to_dict() for audit in self.audits],
            "incidents": [incident.to_dict() for incident in self.incidents],
            "findings": [{"index": index, "code": code} for index, code in self.findings],
        }

    def to_json(self) -> str:
        """Return the report as canonical JSON (sorted keys, no whitespace)."""
        return json.dumps(self.to_dict(), sort_keys=True)


def _coerce_seconds(value: Any, where: str) -> float:
    """Validate a non-negative, finite, bounded number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where}: expected a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{where}: must be finite")
    if value < 0:
        raise ValueError(f"{where}: must be non-negative")
    if value > MAX_SECONDS:
        raise ValueError(f"{where}: must be <= {MAX_SECONDS}, got {value}")
    return float(value)


def _coerce_switches(value: Any) -> int:
    """Validate the reversal count that triggers a thrash incident."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"thrash_min_switches: expected an integer, got {type(value).__name__}")
    if value < 2:
        raise ValueError("thrash_min_switches: must be at least 2")
    return value


def _effective_cooldown(cooldown_s: float, since_switch_s: float | None) -> float:
    """Cooldown left after a prior direction switch consumed part of the window."""
    if since_switch_s is None:
        return cooldown_s
    remaining = cooldown_s - since_switch_s
    return remaining if remaining > 0 else 0.0


def _audit_message(
    index: int,
    action: str,
    gap_s: float | None,
    effective_s: float,
    violation: bool,
) -> str:
    """Build the deterministic description of one event's cooldown verdict."""
    if gap_s is None:
        return f"Event #{index} ({action}) is the first event for its host pool."
    if violation:
        return (
            f"Cooldown violation: event #{index} ({action}) arrived "
            f"{_round_seconds(gap_s)}s after the previous event; effective cooldown "
            f"is {_round_seconds(effective_s)}s."
        )
    return (
        f"Event #{index} ({action}) arrived {_round_seconds(gap_s)}s after the "
        f"previous event, outside the {_round_seconds(effective_s)}s effective cooldown."
    )


def _event_index(event: ScaleEvent) -> int:
    """Return the input index of a parsed event (``0`` when it has none)."""
    return 0 if event.index is None else event.index


def _chronological(parsed: list[ScaleEvent]) -> list[ScaleEvent]:
    """Return ``parsed`` in chronological order, keeping input order on ties."""
    return [
        event
        for _, event in sorted(
            enumerate(parsed),
            key=lambda pair: (pair[1].timestamp, pair[0]),
        )
    ]


def _validate_events(events: Iterable[Any] | None) -> list[ScaleEvent]:
    """Parse and index every raw event, rejecting non-iterable collections."""
    if events is None:
        return []
    if isinstance(events, (str, bytes, bytearray, Mapping)):
        raise TypeError("events must be an iterable of scale-event records")
    try:
        raw_events = list(events)
    except TypeError as exc:
        raise TypeError("events must be an iterable of scale-event records") from exc
    return [parseScaleEvent(raw, index) for index, raw in enumerate(raw_events)]


def _pool_events(ordered: list[ScaleEvent]) -> list[list[ScaleEvent]]:
    """Group chronologically ordered events by host pool, keeping first-seen pool order."""
    pools: dict[str, list[ScaleEvent]] = {}
    for event in ordered:
        pools.setdefault(event.host_pool, []).append(event)
    return list(pools.values())


def _detect_incidents(
    ordered: list[ScaleEvent],
    thrash_window_s: float,
    min_switches: int,
) -> tuple[list[ThrashIncident], list[int]]:
    """Find thrashing incidents and the indexes of the reversals they flag.

    Returns ``(incidents, finding_indices)`` where ``finding_indices`` lists
    the input index of the event that closed every reversal in a run after
    the run's first reversal.
    """
    incidents: list[ThrashIncident] = []
    finding_indices: list[int] = []
    for pool_events in _pool_events(ordered):
        run_events: list[ScaleEvent] = []
        for previous, current in zip(pool_events, pool_events[1:]):
            gap = (current.timestamp - previous.timestamp).total_seconds()
            is_close_reversal = current.action != previous.action and gap <= thrash_window_s
            if is_close_reversal:
                if not run_events:
                    run_events.append(previous)
                run_events.append(current)
                continue
            _close_run(pool_events[0].host_pool, run_events, min_switches, incidents, finding_indices)
            run_events = []
        _close_run(pool_events[0].host_pool, run_events, min_switches, incidents, finding_indices)

    incidents.sort(
        key=lambda incident: (incident.start_index, incident.end_index, incident.host_pool)
    )
    return incidents, finding_indices


def _close_run(
    host_pool: str,
    run_events: list[ScaleEvent],
    min_switches: int,
    incidents: list[ThrashIncident],
    finding_indices: list[int],
) -> None:
    """Record a finished run of close reversals, if it is long enough to thrash."""
    switches = len(run_events) - 1
    if switches < min_switches:
        return
    start, end = run_events[0], run_events[-1]
    incidents.append(
        ThrashIncident(
            host_pool=host_pool,
            start_index=_event_index(start),
            end_index=_event_index(end),
            switches=switches,
            window_s=_round_seconds((end.timestamp - start.timestamp).total_seconds()),
        )
    )
    # Every reversal after the run's first is flagged at its closing event.
    finding_indices.extend(_event_index(event) for event in run_events[2:])


def auditScaleEvents(
    events: Iterable[Any] | None,
    *,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    thrash_window_s: float = DEFAULT_THRASH_WINDOW_S,
    thrash_min_switches: int = DEFAULT_THRASH_MIN_SWITCHES,
) -> ScaleAuditReport:
    """Audit autoscaler scale events for cooldown compliance and thrash.

    ``events`` is an iterable of scale-event mappings (or objects exposing a
    timestamp and an action); ``None`` is treated as an empty audit.  Events
    are grouped by ``host_pool`` and each pool is walked in chronological
    order (ties keep input order).

    For every event after a pool's first, the gap to the previous event is
    compared against the *effective cooldown*: ``cooldown_s`` minus the time
    elapsed since the pool's most recent direction switch, clamped at zero.
    A gap strictly smaller than the effective cooldown is a
    :data:`FINDING_COOLDOWN_VIOLATION`; an equal gap is compliant.

    A reversal is a pair of consecutive events in a pool whose actions
    differ.  Reversals whose gap is at most ``thrash_window_s`` (inclusive)
    are close; a maximal run of at least ``thrash_min_switches`` close
    reversals is one :class:`ThrashIncident`, and each reversal in the run
    after the first adds a :data:`FINDING_THRASH` for the event that closed
    it.

    Raises ``TypeError`` when ``events`` is not an iterable of records or an
    option has the wrong type, and ``ValueError`` when an event is malformed
    or an option is out of range.
    """
    cooldown = _coerce_seconds(cooldown_s, "cooldown_s")
    thrash_window = _coerce_seconds(thrash_window_s, "thrash_window_s")
    min_switches = _coerce_switches(thrash_min_switches)

    parsed = _validate_events(events)
    ordered = _chronological(parsed)

    audits: list[ScaleEventAudit] = []
    last_event: dict[str, ScaleEvent] = {}
    last_switch: dict[str, datetime] = {}

    for event in ordered:
        previous = last_event.get(event.host_pool)
        switch_time = last_switch.get(event.host_pool)
        if previous is None:
            gap: float | None = None
            effective = cooldown
            violation = False
        else:
            gap = (event.timestamp - previous.timestamp).total_seconds()
            since_switch = (
                None if switch_time is None else (event.timestamp - switch_time).total_seconds()
            )
            effective = _effective_cooldown(cooldown, since_switch)
            violation = gap < effective
            if event.action != previous.action:
                last_switch[event.host_pool] = event.timestamp
        audits.append(
            ScaleEventAudit(
                index=_event_index(event),
                timestamp=event.timestamp,
                action=event.action,
                host_pool=event.host_pool,
                gap_s=None if gap is None else _round_seconds(gap),
                effective_cooldown_s=_round_seconds(effective),
                violation=violation,
                message=_audit_message(
                    _event_index(event), event.action, gap, effective, violation
                ),
            )
        )
        last_event[event.host_pool] = event

    incidents, thrash_indices = _detect_incidents(ordered, thrash_window, min_switches)

    findings: list[tuple[int, str]] = [
        (audit.index, FINDING_COOLDOWN_VIOLATION) for audit in audits if audit.violation
    ]
    findings.extend((index, FINDING_THRASH) for index in thrash_indices)
    findings.sort()

    return ScaleAuditReport(
        events=tuple(sorted(parsed, key=_event_index)),
        audits=tuple(sorted(audits, key=lambda audit: audit.index)),
        incidents=tuple(incidents),
        findings=tuple(findings),
        cooldown_s=cooldown,
        thrash_window_s=thrash_window,
        thrash_min_switches=min_switches,
        compliant=not findings,
    )


#: snake_case alias of :func:`auditScaleEvents`.
audit_scale_events = auditScaleEvents
