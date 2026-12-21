"""Deterministic connection-pool checkout and idle-in-transaction leak detection.

The monitor consumes one ``pg_stat_activity`` snapshot, either as row mappings
or as CSV text exported with a header row (for example via
``\\copy (SELECT ... FROM pg_stat_activity) TO STDOUT CSV HEADER``), and flags
client sessions that look like leaked pool checkouts:

* ``idle_in_transaction`` -- the session sits in ``idle in transaction`` (or
  its aborted variant) longer than the idle thresholds, measured from
  ``state_change``. The pool handed the connection out and the application
  never committed or rolled back.
* ``long_checkout`` -- the session has held an open transaction longer than
  the checkout thresholds, measured from ``xact_start``, whatever its state.

All ages are computed against an explicit, timezone-aware ``observed_at`` so
results never depend on the wall clock. Findings are sorted by severity, age
and pid, making reports stable across runs.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

__all__ = [
    "CRITICAL",
    "WARNING",
    "KIND_IDLE_IN_TRANSACTION",
    "KIND_LONG_CHECKOUT",
    "LeakFinding",
    "LeakReport",
    "LeakThresholds",
    "SIGNATURE",
    "SessionSnapshot",
    "detect_pool_leaks",
    "format_leak_report",
    "parse_activity_csv",
    "parse_activity_row",
]

WARNING = "warning"
CRITICAL = "critical"
KIND_IDLE_IN_TRANSACTION = "idle_in_transaction"
KIND_LONG_CHECKOUT = "long_checkout"

_SEVERITY_RANK = {CRITICAL: 0, WARNING: 1}
_IDLE_IN_TRANSACTION_STATES = frozenset(
    {"idle in transaction", "idle in transaction (aborted)"}
)
_KNOWN_STATES = _IDLE_IN_TRANSACTION_STATES | {
    "active",
    "idle",
    "fastpath function call",
    "disabled",
}
_CLIENT_BACKEND = "client backend"
_NULL_MARKERS = frozenset({"", "\\N", "NULL", "null"})
_TIMESTAMP_FIELDS = ("backend_start", "xact_start", "query_start", "state_change")
_PG_TIMESTAMP = re.compile(
    r"^(?P<base>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<frac>\d{1,6}))?"
    r"(?P<tz>Z|[+-]\d{2}(?::?\d{2})?)$"
)
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class LeakThresholds:
    """Age limits in seconds; reaching a limit triggers the finding."""

    idle_in_transaction_warning_s: float = 60.0
    idle_in_transaction_critical_s: float = 300.0
    checkout_warning_s: float = 300.0
    checkout_critical_s: float = 1800.0

    def __post_init__(self) -> None:
        for name in (
            "idle_in_transaction_warning_s",
            "idle_in_transaction_critical_s",
            "checkout_warning_s",
            "checkout_critical_s",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}")
            if not value > 0 or value == float("inf"):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        if self.idle_in_transaction_warning_s > self.idle_in_transaction_critical_s:
            raise ValueError("idle_in_transaction_warning_s exceeds the critical limit")
        if self.checkout_warning_s > self.checkout_critical_s:
            raise ValueError("checkout_warning_s exceeds the critical limit")


@dataclass(frozen=True)
class SessionSnapshot:
    """One normalised ``pg_stat_activity`` row."""

    pid: int
    state: str | None
    datname: str | None = None
    application_name: str | None = None
    backend_type: str | None = None
    backend_start: datetime | None = None
    xact_start: datetime | None = None
    query_start: datetime | None = None
    state_change: datetime | None = None
    query: str | None = None

    @property
    def is_client_backend(self) -> bool:
        """Rows without ``backend_type`` (PostgreSQL < 10) count as clients."""
        return self.backend_type is None or self.backend_type == _CLIENT_BACKEND


@dataclass(frozen=True)
class LeakFinding:
    """A session flagged as a likely leaked pool checkout."""

    pid: int
    kind: str
    severity: str
    age_seconds: float
    state: str | None
    application_name: str | None
    datname: str | None
    detail: str


@dataclass(frozen=True)
class LeakReport:
    """Outcome of scanning one snapshot."""

    observed_at: datetime
    sessions_scanned: int
    findings: tuple[LeakFinding, ...]

    @property
    def critical_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == CRITICAL)

    @property
    def warning_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == WARNING)

    @property
    def leaking_pids(self) -> tuple[int, ...]:
        return tuple(sorted({finding.pid for finding in self.findings}))


def _optional_text(row: Mapping[str, object], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string or None, got {type(value).__name__}")
    stripped = value.strip()
    return None if stripped in _NULL_MARKERS else stripped


def _parse_timestamp(key: str, value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text in _NULL_MARKERS:
            return None
        match = _PG_TIMESTAMP.match(text)
        if match is None:
            raise ValueError(f"{key} is not a timezone-aware timestamp: {value!r}")
        tz = match["tz"]
        if tz == "Z":
            tz = "+00:00"
        elif len(tz) == 3:
            tz += ":00"
        elif ":" not in tz:
            tz = f"{tz[:3]}:{tz[3:]}"
        frac = (match["frac"] or "").ljust(6, "0")
        parsed = datetime.fromisoformat(f"{match['base'].replace(' ', 'T')}.{frac}{tz}")
    else:
        raise TypeError(f"{key} must be a datetime, string or None, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{key} must be timezone-aware: {value!r}")
    return parsed


def _parse_pid(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError("pid must be an integer, got bool")
    if isinstance(value, int):
        pid = value
    elif isinstance(value, str) and value.strip().isdigit():
        pid = int(value.strip())
    else:
        raise ValueError(f"pid must be a positive integer, got {value!r}")
    if pid <= 0:
        raise ValueError(f"pid must be a positive integer, got {value!r}")
    return pid


def parse_activity_row(row: Mapping[str, object]) -> SessionSnapshot:
    """Normalise one ``pg_stat_activity`` row mapping.

    Raises ``TypeError``/``ValueError`` for a missing or invalid ``pid``, an
    unknown ``state``, or naive/unparseable timestamps.
    """
    if not isinstance(row, Mapping):
        raise TypeError(f"activity row must be a mapping, got {type(row).__name__}")
    if "pid" not in row:
        raise ValueError("activity row is missing 'pid'")
    state = _optional_text(row, "state")
    if state is not None and state not in _KNOWN_STATES:
        raise ValueError(f"unknown pg_stat_activity state: {state!r}")
    timestamps = {key: _parse_timestamp(key, row.get(key)) for key in _TIMESTAMP_FIELDS}
    return SessionSnapshot(
        pid=_parse_pid(row["pid"]),
        state=state,
        datname=_optional_text(row, "datname"),
        application_name=_optional_text(row, "application_name"),
        backend_type=_optional_text(row, "backend_type"),
        query=_optional_text(row, "query"),
        **timestamps,
    )


def parse_activity_csv(text: str) -> list[SessionSnapshot]:
    """Parse a CSV export of ``pg_stat_activity`` that starts with a header row."""
    if not isinstance(text, str):
        raise TypeError(f"CSV snapshot must be a string, got {type(text).__name__}")
    reader = csv.DictReader(io.StringIO(text.strip()))
    if reader.fieldnames is None:
        return []
    if "pid" not in reader.fieldnames:
        raise ValueError("CSV snapshot header is missing the 'pid' column")
    sessions = []
    for line_number, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(f"CSV line {line_number} has more fields than the header")
        try:
            sessions.append(parse_activity_row(row))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"CSV line {line_number}: {exc}") from exc
    return sessions


def _age_seconds(observed_at: datetime, started: datetime, label: str, pid: int) -> float:
    age = (observed_at - started).total_seconds()
    if age < 0:
        raise ValueError(f"pid {pid}: {label} is later than observed_at")
    return age


def _severity(age: float, warning_s: float, critical_s: float) -> str | None:
    if age >= critical_s:
        return CRITICAL
    if age >= warning_s:
        return WARNING
    return None


def _finding(session: SessionSnapshot, kind: str, severity: str, age: float, detail: str) -> LeakFinding:
    return LeakFinding(
        pid=session.pid,
        kind=kind,
        severity=severity,
        age_seconds=age,
        state=session.state,
        application_name=session.application_name,
        datname=session.datname,
        detail=detail,
    )


def _scan_session(
    session: SessionSnapshot, observed_at: datetime, thresholds: LeakThresholds
) -> list[LeakFinding]:
    findings = []
    if session.state in _IDLE_IN_TRANSACTION_STATES:
        if session.state_change is None:
            raise ValueError(f"pid {session.pid}: idle-in-transaction session lacks state_change")
        idle = _age_seconds(observed_at, session.state_change, "state_change", session.pid)
        severity = _severity(
            idle,
            thresholds.idle_in_transaction_warning_s,
            thresholds.idle_in_transaction_critical_s,
        )
        if severity is not None:
            findings.append(
                _finding(
                    session,
                    KIND_IDLE_IN_TRANSACTION,
                    severity,
                    idle,
                    f"pid {session.pid} has been '{session.state}' for {idle:.0f}s.",
                )
            )
    if session.xact_start is not None:
        held = _age_seconds(observed_at, session.xact_start, "xact_start", session.pid)
        severity = _severity(held, thresholds.checkout_warning_s, thresholds.checkout_critical_s)
        if severity is not None:
            findings.append(
                _finding(
                    session,
                    KIND_LONG_CHECKOUT,
                    severity,
                    held,
                    f"pid {session.pid} has held an open transaction for {held:.0f}s.",
                )
            )
    return findings


def detect_pool_leaks(
    sessions: Iterable[SessionSnapshot | Mapping[str, object]],
    observed_at: datetime,
    thresholds: LeakThresholds | None = None,
    application_name: str | None = None,
) -> LeakReport:
    """Flag stale client sessions in one ``pg_stat_activity`` snapshot.

    ``sessions`` may mix :class:`SessionSnapshot` objects and raw row
    mappings. Non-client backends (autovacuum, walsender, ...) are skipped.
    When ``application_name`` is given only that pool's sessions are scanned.
    Duplicate pids and timestamps later than ``observed_at`` are rejected.
    """
    if not isinstance(observed_at, datetime):
        raise TypeError("observed_at must be a datetime")
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise ValueError("observed_at must be timezone-aware")
    if thresholds is None:
        thresholds = LeakThresholds()
    if isinstance(sessions, (str, bytes, Mapping)):
        raise TypeError("sessions must be an iterable of rows, not a single value")

    seen_pids: set[int] = set()
    scanned = 0
    findings: list[LeakFinding] = []
    for item in sessions:
        session = item if isinstance(item, SessionSnapshot) else parse_activity_row(item)
        if session.pid in seen_pids:
            raise ValueError(f"duplicate pid {session.pid} in snapshot")
        seen_pids.add(session.pid)
        if not session.is_client_backend:
            continue
        if application_name is not None and session.application_name != application_name:
            continue
        scanned += 1
        findings.extend(_scan_session(session, observed_at, thresholds))

    findings.sort(key=lambda f: (_SEVERITY_RANK[f.severity], -f.age_seconds, f.pid, f.kind))
    return LeakReport(observed_at=observed_at, sessions_scanned=scanned, findings=tuple(findings))


def format_leak_report(report: LeakReport) -> str:
    """Render a plain-text summary suitable for an alert channel."""
    lines = [
        f"Pool checkout leak scan at {report.observed_at.isoformat()}",
        (
            f"Sessions scanned: {report.sessions_scanned}; "
            f"critical: {report.critical_count}; warning: {report.warning_count}"
        ),
    ]
    if not report.findings:
        lines.append("No stale sessions detected.")
    for finding in report.findings:
        app = finding.application_name or "-"
        lines.append(f"[{finding.severity.upper()}] {finding.kind} app={app} {finding.detail}")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
