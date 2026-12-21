"""Anomaly scanner for key-release audit logs (pure stdlib, deterministic).

A key-release audit log is an iterable of event mappings shaped like::

    {
        "timestamp": "2026-12-01T00:00:05Z",  # ISO-8601 (UTC-compatible) or datetime
        "operation": "mint",                  # "mint" | "attest" | "verify" | "revoke"
        "outcome": "ok",                      # case-insensitive "ok" means success
        "runner": "runner-a",                 # runner label that reported the event
        "digest": "sha256:abc123",            # optional digest of the signed payload
        "detail": "policy mismatch",          # optional free text, never grouped on
    }

A **failure event** is a non-OK ``mint`` or ``attest`` operation; ``ok``
(case-insensitive) is the only success outcome, and ``verify``/``revoke``
operations never count. Each failure event is placed into the bucket
``floor(timestamp / window_seconds)`` over UTC epoch seconds and grouped by
``(runner, digest, bucket)``. A missing ``digest`` is normalised to ``""`` so
undigested failures still group together.

Groups become anomalies when they contain at least ``min_failures`` failure
events. An optional ``min_distinct_digests`` gate (>= 1) only restricts
results when raised above 1: an undigested group (``digest == ""``) counts as
0 distinct digests, because a group is keyed by digest, so it fails any gate
above 1. Anomalies are ordered deterministically by ``(window_start, runner,
digest)`` and every aggregate is sorted, so equal inputs always yield equal
reports regardless of input order.

Malformed input is rejected eagerly with :class:`AuditScanError` (a
``ValueError``): a non-iterable log, a non-mapping event, a missing or
unparseable timestamp, an unknown operation, a missing or non-string outcome,
or a missing or blank runner. Error messages name the offending index and
field but never echo free-text event content, so secrets in logs cannot leak.
The clock and randomness are never read.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any

__all__ = [
    "DEFAULT_MIN_FAILURES",
    "DEFAULT_WINDOW_SECONDS",
    "FAILURE_OPERATIONS",
    "OK_OUTCOME",
    "SUPPORTED_OPERATIONS",
    "AuditScanError",
    "AnomalyGroup",
    "AuditScanReport",
    "scan_key_release_audit_log",
]

DEFAULT_WINDOW_SECONDS = 3600
DEFAULT_MIN_FAILURES = 1
FAILURE_OPERATIONS: tuple[str, ...] = ("mint", "attest")
SUPPORTED_OPERATIONS: tuple[str, ...] = ("mint", "attest", "verify", "revoke")
OK_OUTCOME = "ok"

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})?$"
)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = 1_000_000


class AuditScanError(ValueError):
    """Raised when the audit log or scan options are malformed."""


@dataclass(frozen=True)
class AnomalyGroup:
    """One non-OK failure cluster sharing a runner, a digest and a time window.

    Attributes:
        runner: Runner label that reported the failures.
        digest: Digest of the signed payload (``""`` when events had none).
        window_start: Inclusive UTC start of the time window.
        window_end: Exclusive UTC end of the time window.
        failure_count: Number of non-OK mint/attest events in the group.
        operations: Sorted distinct failure operations seen in the group.
        distinct_digests: Number of distinct digests in the group (``1`` when
            the group has a digest, otherwise ``0``).
        first_seen: Earliest failure timestamp in the group (UTC).
        last_seen: Latest failure timestamp in the group (UTC).
    """

    runner: str
    digest: str
    window_start: str
    window_end: str
    failure_count: int
    operations: tuple[str, ...]
    distinct_digests: int
    first_seen: str
    last_seen: str


@dataclass(frozen=True)
class AuditScanReport:
    """Deterministic result of :func:`scan_key_release_audit_log`.

    Attributes:
        total_events: Number of events in the log.
        failure_events: Number of non-OK mint/attest events.
        ignored_events: Events that were OK or not a failure operation.
        window_seconds: Width of the grouping window in seconds.
        min_failures: Threshold a group must reach to become an anomaly.
        min_distinct_digests: Distinct-digest threshold for an anomaly.
        anomalies: Anomaly groups ordered by ``(window_start, runner, digest)``.
        failures_by_runner: Runner -> failure count, sorted by runner.
        failures_by_digest: Digest -> failure count, sorted by digest.
        failures_by_window: Window start (UTC) -> failure count, chronological.
    """

    total_events: int
    failure_events: int
    ignored_events: int
    window_seconds: int
    min_failures: int
    min_distinct_digests: int
    anomalies: tuple[AnomalyGroup, ...]
    failures_by_runner: Mapping[str, int]
    failures_by_digest: Mapping[str, int]
    failures_by_window: Mapping[str, int]


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuditScanError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise AuditScanError(f"{name} must be >= {minimum}, got {value}")
    return value


def _format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def _parse_timestamp(value: Any, where: str) -> datetime:
    """Parse ISO-8601 text or a ``datetime`` into an aware UTC datetime."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        if not _TIMESTAMP_RE.match(text):
            raise AuditScanError(
                f"{where}: timestamp must be an ISO-8601 calendar date-time"
            )
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise AuditScanError(f"{where}: timestamp is not a valid date-time") from exc
    else:
        raise AuditScanError(
            f"{where}: timestamp must be an ISO-8601 string or datetime"
        )
    if moment.tzinfo is None or moment.utcoffset() is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _epoch_microseconds(moment: datetime) -> int:
    """Exact whole microseconds since the Unix epoch (no float rounding)."""
    delta = moment - _EPOCH
    return (delta.days * 86400 + delta.seconds) * _MICROSECOND + delta.microseconds


def _bucket_index(moment: datetime, width: int) -> int:
    """Bucket index for ``moment``; exact and floored toward negative infinity."""
    return _epoch_microseconds(moment) // (width * _MICROSECOND)


def _window_bounds(bucket: int, width: int) -> tuple[datetime, datetime]:
    start = _EPOCH + timedelta(seconds=bucket * width)
    return start, start + timedelta(seconds=width)


def _normalize_runner(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuditScanError(f"{where}: runner must be a non-empty string")
    return value.strip()


def _normalize_digest(value: Any, where: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AuditScanError(f"{where}: digest must be a string when present")
    return value.strip()


def _normalize_operation(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise AuditScanError(f"{where}: operation must be a string")
    operation = value.strip().lower()
    if operation not in SUPPORTED_OPERATIONS:
        allowed = ", ".join(SUPPORTED_OPERATIONS)
        raise AuditScanError(f"{where}: operation must be one of {allowed}")
    return operation


def _normalize_outcome(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuditScanError(f"{where}: outcome must be a non-empty string")
    return value.strip()


def _require_field(event: Mapping[str, Any], name: str, where: str) -> Any:
    if name not in event:
        raise AuditScanError(f"{where}: missing required field {name!r}")
    return event[name]


def _iter_events(events: Any) -> Iterable[tuple[int, Mapping[str, Any]]]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise AuditScanError("events must be an iterable of mappings")
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise AuditScanError(f"events[{index}]: event must be a mapping")
        yield index, event


def _parse_event(event: Mapping[str, Any], where: str) -> tuple[datetime, str, str, str, str]:
    """Validate and normalise one audit event into its grouping fields."""
    moment = _parse_timestamp(_require_field(event, "timestamp", where), where)
    operation = _normalize_operation(_require_field(event, "operation", where), where)
    outcome = _normalize_outcome(_require_field(event, "outcome", where), where)
    runner = _normalize_runner(_require_field(event, "runner", where), where)
    digest = _normalize_digest(event.get("digest"), where)
    return moment, operation, outcome, runner, digest


def scan_key_release_audit_log(
    events: Iterable[Mapping[str, Any]],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    min_failures: int = DEFAULT_MIN_FAILURES,
    min_distinct_digests: int = 1,
) -> AuditScanReport:
    """Group non-OK ``mint``/``attest`` failures by runner, digest and window.

    Args:
        events: Audit log entries; see the module docstring for the shape.
        window_seconds: Width of each bucket in seconds (>= 1). Bucket starts
            are multiples of ``window_seconds`` since the Unix epoch (UTC).
        min_failures: Minimum failures in a group to report it as an anomaly (>= 1).
        min_distinct_digests: Distinct-digest gate (>= 1). The default of
            ``1`` places no extra restriction, so undigested groups still
            qualify. Raising it above ``1`` excludes undigested groups, which
            count as 0 distinct digests because a group is keyed by digest.

    Returns:
        An :class:`AuditScanReport`; identical inputs always yield equal results.

    Raises:
        AuditScanError: If an option or event is malformed.
    """
    width = _require_int("window_seconds", window_seconds, 1)
    min_count = _require_int("min_failures", min_failures, 1)
    min_digests = _require_int("min_distinct_digests", min_distinct_digests, 1)

    groups: dict[tuple[int, str, str], dict[str, Any]] = {}
    total_events = 0
    failure_events = 0
    failures_by_runner: dict[str, int] = {}
    failures_by_digest: dict[str, int] = {}
    failures_by_window: dict[int, int] = {}

    for index, event in _iter_events(events):
        total_events += 1
        where = f"events[{index}]"
        moment, operation, outcome, runner, digest = _parse_event(event, where)
        if operation not in FAILURE_OPERATIONS or outcome.lower() == OK_OUTCOME:
            continue

        failure_events += 1
        bucket = _bucket_index(moment, width)
        key = (bucket, runner, digest)
        entry = groups.get(key)
        if entry is None:
            entry = {
                "runner": runner,
                "digest": digest,
                "bucket": bucket,
                "count": 0,
                "operations": set(),
                "first": moment,
                "last": moment,
            }
            groups[key] = entry
        entry["count"] += 1
        entry["operations"].add(operation)
        if moment < entry["first"]:
            entry["first"] = moment
        if moment > entry["last"]:
            entry["last"] = moment
        failures_by_runner[runner] = failures_by_runner.get(runner, 0) + 1
        failures_by_digest[digest] = failures_by_digest.get(digest, 0) + 1
        failures_by_window[bucket] = failures_by_window.get(bucket, 0) + 1

    anomalies: list[AnomalyGroup] = []
    for key in sorted(groups):
        entry = groups[key]
        distinct = 0 if entry["digest"] == "" else 1
        if entry["count"] < min_count:
            continue
        if min_digests > 1 and distinct < min_digests:
            continue
        window_start, window_end = _window_bounds(entry["bucket"], width)
        anomalies.append(
            AnomalyGroup(
                runner=entry["runner"],
                digest=entry["digest"],
                window_start=_format_utc(window_start),
                window_end=_format_utc(window_end),
                failure_count=entry["count"],
                operations=tuple(sorted(entry["operations"])),
                distinct_digests=distinct,
                first_seen=_format_utc(entry["first"]),
                last_seen=_format_utc(entry["last"]),
            )
        )

    by_window: dict[str, int] = {}
    for bucket in sorted(failures_by_window):
        window_start, _ = _window_bounds(bucket, width)
        by_window[_format_utc(window_start)] = failures_by_window[bucket]

    return AuditScanReport(
        total_events=total_events,
        failure_events=failure_events,
        ignored_events=total_events - failure_events,
        window_seconds=width,
        min_failures=min_count,
        min_distinct_digests=min_digests,
        anomalies=tuple(anomalies),
        failures_by_runner=MappingProxyType(dict(sorted(failures_by_runner.items()))),
        failures_by_digest=MappingProxyType(dict(sorted(failures_by_digest.items()))),
        failures_by_window=MappingProxyType(by_window),
    )
