"""Deterministic risk calendar of upcoming subnet runtime upgrade windows.

Pure standard library. The calendar is built exclusively from injected
schedule entries: no clock reads, no randomness and no I/O, so the same
entries always produce the same calendar and the same flags.

A schedule entry is a mapping (or an object exposing the same attributes)
with:

* ``start`` (required): window start, a timezone-aware ``datetime`` or an
  ISO-8601 string. Naive datetimes are rejected.
* ``end`` (required): window end, exclusive, same accepted forms as
  ``start``. ``end`` must be after ``start``, so the window is the half-open
  interval ``start <= t < end``.
* ``window_id`` or ``id`` (optional): stable identifier. When both are given
  they must agree. Without one a deterministic id is derived from the
  window contents.
* ``netuid`` (optional): ``u16`` subnet id of the subnet being upgraded.
* ``subnet_name`` (optional): display label for the subnet.
* ``title`` or ``label`` (optional): display name of the window.
* ``version`` / ``spec_version`` / ``target_version`` (optional): runtime
  version tags carried through unchanged.
* ``risk_score`` (optional): explicit risk score in ``0..100``. When it is
  absent the score is computed from the window by :func:`score_upgrade_risk`
  (the ``risk_scorer`` factor model), using ``lead_time_hours`` when it is
  provided and otherwise the distance from ``as_of`` when a reference time
  was given. Without either, the notice period is unknown and contributes
  no risk points.
* ``severity`` (optional): explicit tier (``low``, ``medium``, ``high`` or
  ``critical``). When only the score is given, the tier is derived from it.
* ``lead_time_hours`` (optional): notice period used by the risk model.
* ``breaking_calls_count``, ``storage_migrations``, ``active_subnet_count``
  (optional): counts for the risk model, default ``0``, so absent counts
  never add risk points.
* ``high_risk`` (optional bool): force the high-risk flag on (``True``) or
  off (``False``); when omitted, a window is high risk when its severity is
  ``high`` or ``critical`` or its score is at least ``high_risk_score``.

Two windows overlap when their half-open intervals intersect, i.e. when
``left.start < right.end`` and ``right.start < left.end``. Windows that only
touch at an endpoint do not overlap. Every high-risk window that overlaps at
least one other window is reported in ``overlapping_high_risk`` together with
the ids of the windows it overlaps. When a high-risk window overlaps another
high-risk window the shared interval is reported in ``high_risk_conflicts``:
a merged, non-overlapping list of conflicting spans, sorted by start and end.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .risk_scorer import MAX_SCORE, score_upgrade_risk, severity_for_score

__all__ = [
    "DEFAULT_HIGH_RISK_SCORE",
    "HIGH_RISK_SCORE",
    "HIGH_RISK_SEVERITIES",
    "LEAD_TIME_HOURS_MAX",
    "MAX_NETUID",
    "SEVERITIES",
    "UpgradeRiskCalendar",
    "UpgradeRiskWindow",
    "buildUpgradeRiskCalendar",
    "build_upgrade_risk_calendar",
]

#: Largest netuid representable on-chain (u16).
MAX_NETUID = 65535
#: Score from which a window is considered high risk when nothing overrides it.
DEFAULT_HIGH_RISK_SCORE = 50
#: Alias of :data:`DEFAULT_HIGH_RISK_SCORE`.
HIGH_RISK_SCORE = DEFAULT_HIGH_RISK_SCORE
#: Severities that mark a window as high risk.
HIGH_RISK_SEVERITIES = ("high", "critical")
#: Ordered severity tiers accepted by ``severity``.
SEVERITIES = ("low", "medium", "high", "critical")
#: Ten years: the largest lead time, in hours, accepted for a window.
LEAD_TIME_HOURS_MAX = 24 * 365 * 10
#: Lead time passed to the risk model when no notice period was injected at all.
#: The model awards no lead-time points at or above its one-week threshold.
DEFAULT_LEAD_TIME_HOURS = float(LEAD_TIME_HOURS_MAX)

#: Tier base score used when an entry names a ``severity`` but no scoring inputs.
_DEFAULT_SCORE_BY_SEVERITY = {"low": 0, "medium": 25, "high": 50, "critical": 75}
_SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}
_COUNT_FIELDS = ("breaking_calls_count", "storage_migrations", "active_subnet_count")
_LABEL_FIELDS = ("title", "label")
_ID_FIELDS = ("window_id", "id")
_VERSION_FIELDS = ("version", "spec_version", "target_version")


def _field(source: Any, name: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _first_field(source: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """Return the first present, non-``None`` attribute among ``names``."""
    for name in names:
        value = _field(source, name)
        if value is not None:
            return value
    return default


def _as_utc(value: Any, where: str) -> datetime:
    """Coerce a timezone-aware datetime or ISO-8601 string to UTC."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{where}: invalid ISO-8601 timestamp {value!r}") from exc
    else:
        raise TypeError(
            f"{where}: expected a datetime or ISO-8601 string, got {type(value).__name__}"
        )
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise ValueError(f"{where}: timestamp must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _iso(moment: Optional[datetime]) -> Optional[str]:
    return None if moment is None else moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _duration_seconds(delta: timedelta) -> int | float:
    total = delta.total_seconds()
    return int(total) if float(total).is_integer() else total


def _require_int(value: Any, where: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: expected an integer, got {type(value).__name__}")
    if value < minimum or value > maximum:
        raise ValueError(f"{where}: must be between {minimum} and {maximum}, got {value}")
    return value


def _optional_int(value: Any, where: str, minimum: int, maximum: int) -> int:
    return 0 if value is None else _require_int(value, where, minimum, maximum)


def _optional_bool(value: Any, where: str) -> Optional[bool]:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{where}: expected a bool or None, got {type(value).__name__}")
    return value


def _optional_text(value: Any, where: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{where}: expected a string, got {type(value).__name__}")
    text = value.strip()
    return text or None


def _require_text(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where}: expected a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: must be a non-empty string")
    return text


def _normalize_severity(value: Any, where: str) -> Optional[str]:
    text = _optional_text(value, where)
    if text is None:
        return None
    lowered = text.lower()
    if lowered not in _SEVERITY_RANK:
        raise ValueError(f"{where}: must be one of {', '.join(SEVERITIES)}, got {value!r}")
    return lowered


def _check_time_bounds(moment: datetime, where: str) -> datetime:
    """Reject timestamps too close to the ends of the datetime range."""
    try:
        moment + timedelta(hours=LEAD_TIME_HOURS_MAX)
        moment - timedelta(hours=LEAD_TIME_HOURS_MAX)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{where}: timestamp is outside the supported range") from exc
    return moment


def _derived_window_id(
    start: datetime,
    end: datetime,
    netuid: Optional[int],
    subnet_name: Optional[str],
    title: Optional[str],
    version: Optional[str],
) -> str:
    key = "|".join(
        [
            _iso(start) or "",
            _iso(end) or "",
            "" if netuid is None else str(netuid),
            subnet_name or "",
            title or "",
            version or "",
        ]
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"window-{digest}"


@dataclass(frozen=True)
class UpgradeRiskWindow:
    """One upcoming upgrade window on the risk calendar.

    Intervals are half-open (``start <= t < end``); ``start`` and ``end`` are
    timezone-aware datetimes normalized to UTC.
    """

    window_id: str
    start: datetime
    end: datetime
    netuid: Optional[int] = None
    subnet_name: Optional[str] = None
    title: Optional[str] = None
    version: Optional[str] = None
    risk_score: int = 0
    severity: str = "low"
    high_risk: bool = False
    lead_time_hours: Optional[float] = None
    breaking_calls_count: int = 0
    storage_migrations: int = 0
    active_subnet_count: int = 0
    overlaps: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        start = _as_utc(self.start, "UpgradeRiskWindow.start")
        end = _as_utc(self.end, "UpgradeRiskWindow.end")
        if end <= start:
            raise ValueError("UpgradeRiskWindow: end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(
            self, "window_id", _require_text(self.window_id, "UpgradeRiskWindow.window_id")
        )
        if self.netuid is not None:
            _require_int(self.netuid, "UpgradeRiskWindow.netuid", 0, MAX_NETUID)
        _require_int(self.risk_score, "UpgradeRiskWindow.risk_score", 0, MAX_SCORE)
        severity = _normalize_severity(self.severity, "UpgradeRiskWindow.severity")
        if severity is None:
            raise ValueError("UpgradeRiskWindow: severity must be a non-empty tier")
        object.__setattr__(self, "severity", severity)
        if not isinstance(self.high_risk, bool):
            raise TypeError("UpgradeRiskWindow: high_risk must be a bool")
        for name in _COUNT_FIELDS:
            _require_int(getattr(self, name), f"UpgradeRiskWindow.{name}", 0, 10**12)
        overlaps = tuple(self.overlaps)
        for other_id in overlaps:
            if not isinstance(other_id, str) or not other_id:
                raise ValueError("UpgradeRiskWindow: overlap ids must be non-empty strings")
        object.__setattr__(self, "overlaps", overlaps)

    @property
    def duration_seconds(self) -> int | float:
        """Length of the window in seconds."""
        return _duration_seconds(self.end - self.start)

    @property
    def duration_hours(self) -> float:
        """Length of the window in hours."""
        return (self.end - self.start).total_seconds() / 3600.0

    @property
    def is_high_risk(self) -> bool:
        """Alias of :attr:`high_risk`."""
        return self.high_risk

    def overlaps_window(self, other: "UpgradeRiskWindow") -> bool:
        """Whether this window intersects ``other`` (touching endpoints do not)."""
        return self.start < other.end and other.start < self.end

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation with ISO-8601 UTC timestamps."""
        return {
            "window_id": self.window_id,
            "start": _iso(self.start),
            "end": _iso(self.end),
            "duration_seconds": self.duration_seconds,
            "netuid": self.netuid,
            "subnet_name": self.subnet_name,
            "title": self.title,
            "version": self.version,
            "risk_score": self.risk_score,
            "severity": self.severity,
            "high_risk": self.high_risk,
            "lead_time_hours": self.lead_time_hours,
            "breaking_calls_count": self.breaking_calls_count,
            "storage_migrations": self.storage_migrations,
            "active_subnet_count": self.active_subnet_count,
            "overlaps": list(self.overlaps),
        }


def _parse_entry(
    raw: Any,
    position: int,
    reference: Optional[datetime],
    high_risk_score: int,
) -> UpgradeRiskWindow:
    where = f"entries[{position}]"
    if isinstance(raw, (str, bytes, bytearray, list, tuple, set, frozenset)):
        raise TypeError(f"{where}: expected a mapping or an object with a 'start' attribute")
    if not isinstance(raw, Mapping) and not hasattr(raw, "start"):
        raise TypeError(f"{where}: expected a mapping or an object with a 'start' attribute")

    start_raw = _field(raw, "start")
    if start_raw is None:
        raise ValueError(f"{where}: missing required key 'start'")
    end_raw = _field(raw, "end")
    if end_raw is None:
        raise ValueError(f"{where}: missing required key 'end'")
    start = _check_time_bounds(_as_utc(start_raw, f"{where}.start"), f"{where}.start")
    end = _check_time_bounds(_as_utc(end_raw, f"{where}.end"), f"{where}.end")
    if end <= start:
        raise ValueError(f"{where}: end must be after start")
    if reference is not None and start < reference:
        raise ValueError(
            f"{where}: start {_iso(start)} is before the reference time {_iso(reference)}"
        )

    netuid = _field(raw, "netuid")
    if netuid is not None:
        netuid = _require_int(netuid, f"{where}.netuid", 0, MAX_NETUID)
    subnet_name = _optional_text(_field(raw, "subnet_name"), f"{where}.subnet_name")
    title = _optional_text(_first_field(raw, _LABEL_FIELDS), f"{where}.title")
    version = _optional_text(_first_field(raw, _VERSION_FIELDS), f"{where}.version")

    ids = [_optional_text(_field(raw, name), f"{where}.{name}") for name in _ID_FIELDS]
    ids = [value for value in ids if value is not None]
    if len(set(ids)) > 1:
        raise ValueError(f"{where}: conflicting window_id and id values")
    if ids:
        window_id = ids[0]
    else:
        window_id = _derived_window_id(start, end, netuid, subnet_name, title, version)

    breaking = _optional_int(
        _field(raw, "breaking_calls_count"), f"{where}.breaking_calls_count", 0, 10**9
    )
    migrations = _optional_int(
        _field(raw, "storage_migrations"), f"{where}.storage_migrations", 0, 10**9
    )
    subnets = _optional_int(
        _field(raw, "active_subnet_count"), f"{where}.active_subnet_count", 0, 10**9
    )

    lead_raw = _field(raw, "lead_time_hours")
    lead_time_hours: Optional[float] = None
    if lead_raw is not None:
        if isinstance(lead_raw, bool) or not isinstance(lead_raw, (int, float)):
            raise TypeError(
                f"{where}.lead_time_hours: expected a number, got {type(lead_raw).__name__}"
            )
        if isinstance(lead_raw, float) and not math.isfinite(lead_raw):
            raise ValueError(f"{where}.lead_time_hours: must be finite")
        if lead_raw < 0:
            raise ValueError(f"{where}.lead_time_hours: must be non-negative")
        if lead_raw > LEAD_TIME_HOURS_MAX:
            raise ValueError(
                f"{where}.lead_time_hours: must be <= {LEAD_TIME_HOURS_MAX}, got {lead_raw}"
            )
        lead_time_hours = float(lead_raw)

    score_raw = _field(raw, "risk_score")
    severity = _normalize_severity(_field(raw, "severity"), f"{where}.severity")
    high_risk_raw = _optional_bool(_field(raw, "high_risk"), f"{where}.high_risk")

    has_counts = any(_field(raw, name) is not None for name in _COUNT_FIELDS)
    if score_raw is not None:
        if isinstance(score_raw, bool) or not isinstance(score_raw, int):
            raise TypeError(
                f"{where}.risk_score: expected an integer, got {type(score_raw).__name__}"
            )
        if score_raw < 0 or score_raw > MAX_SCORE:
            raise ValueError(
                f"{where}.risk_score: must be between 0 and {MAX_SCORE}, got {score_raw}"
            )
        risk_score = score_raw
    elif severity is not None and not has_counts and lead_time_hours is None:
        # An explicit tier with no scoring inputs keeps that tier's base score.
        risk_score = _DEFAULT_SCORE_BY_SEVERITY[severity]
    else:
        # Factor model: absent counts add no points; absent lead time (with no
        # ``as_of`` reference) is unknown and also adds no points.
        hours_for_model = lead_time_hours
        if hours_for_model is None and reference is not None:
            hours_for_model = (start - reference).total_seconds() / 3600.0
        risk_score = score_upgrade_risk(
            {
                "breaking_calls_count": breaking,
                "storage_migrations": migrations,
                "lead_time_hours": (
                    DEFAULT_LEAD_TIME_HOURS if hours_for_model is None else hours_for_model
                ),
                "active_subnet_count": subnets,
            }
        )["score"]

    if severity is None:
        severity = severity_for_score(risk_score)
    if high_risk_raw is None:
        high_risk = severity in HIGH_RISK_SEVERITIES or risk_score >= high_risk_score
    else:
        high_risk = high_risk_raw

    return UpgradeRiskWindow(
        window_id=window_id,
        start=start,
        end=end,
        netuid=netuid,
        subnet_name=subnet_name,
        title=title,
        version=version,
        risk_score=risk_score,
        severity=severity,
        high_risk=high_risk,
        lead_time_hours=lead_time_hours,
        breaking_calls_count=breaking,
        storage_migrations=migrations,
        active_subnet_count=subnets,
    )


def _merge_spans(spans: list[tuple[datetime, datetime]]) -> tuple[tuple[datetime, datetime], ...]:
    """Merge overlapping or touching spans into sorted disjoint spans."""
    merged: list[list[datetime]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return tuple((start, end) for start, end in merged)


@dataclass(frozen=True)
class UpgradeRiskCalendar:
    """Deterministic risk calendar built from injected schedule entries."""

    as_of: Optional[datetime]
    high_risk_score: int
    windows: tuple[UpgradeRiskWindow, ...]
    overlapping_high_risk: tuple[UpgradeRiskWindow, ...]
    conflicts: tuple[tuple[datetime, datetime], ...]

    @property
    def window_count(self) -> int:
        return len(self.windows)

    @property
    def has_overlaps(self) -> bool:
        """Whether any high-risk window overlaps another window."""
        return bool(self.overlapping_high_risk)

    @property
    def has_high_risk_conflicts(self) -> bool:
        """Whether two or more high-risk windows overlap each other."""
        return bool(self.conflicts)

    @property
    def overlapping_ids(self) -> tuple[str, ...]:
        """Ids of the high-risk windows that overlap another window."""
        return tuple(window.window_id for window in self.overlapping_high_risk)

    @property
    def high_risk_conflicts(self) -> tuple[tuple[datetime, datetime], ...]:
        """Merged ``(start, end)`` spans shared by two or more high-risk windows."""
        return self.conflicts

    def window_by_id(self, window_id: str) -> Optional[UpgradeRiskWindow]:
        """Return the window with ``window_id``, or ``None`` when absent."""
        for window in self.windows:
            if window.window_id == window_id:
                return window
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": _iso(self.as_of),
            "high_risk_score": self.high_risk_score,
            "window_count": self.window_count,
            "has_overlaps": self.has_overlaps,
            "has_high_risk_conflicts": self.has_high_risk_conflicts,
            "windows": [window.to_dict() for window in self.windows],
            "overlapping_high_risk": [
                window.to_dict() for window in self.overlapping_high_risk
            ],
            "high_risk_conflicts": [
                {
                    "start": _iso(start),
                    "end": _iso(end),
                    "duration_seconds": _duration_seconds(end - start),
                }
                for start, end in self.conflicts
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def build_upgrade_risk_calendar(
    entries: Iterable[Any],
    *,
    as_of: Any = None,
    high_risk_score: int = DEFAULT_HIGH_RISK_SCORE,
) -> UpgradeRiskCalendar:
    """Build a deterministic risk calendar from ``entries``.

    ``entries`` is any iterable of schedule mappings or objects with ``start``
    and ``end`` attributes (see the module docstring for every optional key).
    ``as_of`` is an optional reference time: when given, every window must
    start at or after it, the lead time of windows without an explicit
    ``lead_time_hours`` is measured from it, and it is echoed back on the
    calendar. ``high_risk_score`` is the score at which a window without an
    explicit ``high_risk`` flag counts as high risk.

    Windows are returned sorted by ``(start, end, window_id)``. Each window's
    ``overlaps`` lists the ids of all other windows whose half-open interval
    intersects it, in calendar order.

    Raises ``TypeError`` for values of the wrong type (including naive or
    non-datetime timestamps and non-mapping entries) and ``ValueError`` for
    empty or inverted windows, out-of-range numbers, unknown severities,
    missing keys, windows before ``as_of`` and duplicate window ids.
    """
    if isinstance(entries, (Mapping, str, bytes)):
        raise TypeError("entries must be an iterable of schedule entries")
    try:
        raw_entries = list(entries)
    except TypeError as exc:
        raise TypeError("entries must be an iterable of schedule entries") from exc

    if isinstance(high_risk_score, bool) or not isinstance(high_risk_score, int):
        raise TypeError("high_risk_score must be an integer")
    if high_risk_score < 0 or high_risk_score > MAX_SCORE:
        raise ValueError(f"high_risk_score must be between 0 and {MAX_SCORE}")
    reference = None if as_of is None else _check_time_bounds(_as_utc(as_of, "as_of"), "as_of")

    windows: list[UpgradeRiskWindow] = []
    seen: set[str] = set()
    for position, raw in enumerate(raw_entries):
        window = _parse_entry(raw, position, reference, high_risk_score)
        if window.window_id in seen:
            raise ValueError(f"duplicate window_id {window.window_id!r}")
        seen.add(window.window_id)
        windows.append(window)

    # Deterministic calendar order: start, end, window_id.
    windows.sort(key=lambda w: (w.start, w.end, w.window_id))

    overlaps_by_id: dict[str, list[str]] = {window.window_id: [] for window in windows}
    for index, left in enumerate(windows):
        for right in windows[index + 1 :]:
            if left.start >= right.end:
                break
            if left.end > right.start:
                overlaps_by_id[left.window_id].append(right.window_id)
                overlaps_by_id[right.window_id].append(left.window_id)

    ordered = [
        UpgradeRiskWindow(
            window_id=window.window_id,
            start=window.start,
            end=window.end,
            netuid=window.netuid,
            subnet_name=window.subnet_name,
            title=window.title,
            version=window.version,
            risk_score=window.risk_score,
            severity=window.severity,
            high_risk=window.high_risk,
            lead_time_hours=window.lead_time_hours,
            breaking_calls_count=window.breaking_calls_count,
            storage_migrations=window.storage_migrations,
            active_subnet_count=window.active_subnet_count,
            overlaps=tuple(overlaps_by_id[window.window_id]),
        )
        for window in windows
    ]

    flagged = tuple(window for window in ordered if window.high_risk and window.overlaps)
    conflict_spans: list[tuple[datetime, datetime]] = []
    for index, window in enumerate(ordered):
        if not window.high_risk:
            continue
        for other in ordered[index + 1 :]:
            if other.start >= window.end:
                break
            if other.high_risk and other.start < window.end and window.start < other.end:
                conflict_spans.append(
                    (max(window.start, other.start), min(window.end, other.end))
                )

    return UpgradeRiskCalendar(
        as_of=reference,
        high_risk_score=high_risk_score,
        windows=tuple(ordered),
        overlapping_high_risk=flagged,
        conflicts=_merge_spans(conflict_spans),
    )


#: Camel-case spelling of :func:`build_upgrade_risk_calendar`.
def buildUpgradeRiskCalendar(
    entries: Iterable[Any],
    *,
    as_of: Any = None,
    high_risk_score: int = DEFAULT_HIGH_RISK_SCORE,
) -> UpgradeRiskCalendar:
    """Build a deterministic risk calendar from ``entries`` (see the snake-case function)."""
    return build_upgrade_risk_calendar(
        entries, as_of=as_of, high_risk_score=high_risk_score
    )
