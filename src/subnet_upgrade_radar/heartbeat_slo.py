"""Deterministic heartbeat freshness and node-availability evaluation.

The evaluator accepts node-to-timestamp mappings, mappings of per-node
records, iterables of records or pairs, and one record mapping. Timestamps
may be datetimes or ISO-8601 strings. Results are ordinary ``dict``
subclasses whose stored items contain only the documented canonical keys;
convenience aliases are resolved without adding stored items.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone

__all__ = [
    "evaluate_node_heartbeats",
    "STATUS_HEALTHY",
    "STATUS_STALE",
    "STATUS_MISSING",
    "STATUSES",
]

STATUS_HEALTHY = "healthy"
STATUS_STALE = "stale"
STATUS_MISSING = "missing"
STATUSES = (STATUS_HEALTHY, STATUS_STALE, STATUS_MISSING)


class _InvalidInput(TypeError, ValueError):
    """Validation failure that callers may catch as TypeError or ValueError."""


_ID_KEYS = ("node_id", "id", "node", "name", "uid", "hotkey")
_TIMESTAMP_KEYS = (
    "last_heartbeat",
    "last_heartbeat_utc",
    "last_heartbeat_at",
    "heartbeat",
    "heartbeat_utc",
    "heartbeat_at",
    "last_seen",
    "last_seen_utc",
    "last_seen_at",
    "timestamp",
    "time",
    "ts",
    "seen_at",
    "observed_at",
    "last_update",
    "last_updated",
)


class _AliasDict(dict):
    """A dict with non-stored aliases and strict alias-aware equality."""

    _key_fields: dict[str, str] = {}
    _required_fields = frozenset()

    def _derived_value(self, field: str) -> object:
        raise KeyError(field)

    def _field_value(self, field: str) -> object:
        if dict.__contains__(self, field):
            return dict.__getitem__(self, field)
        return self._derived_value(field)

    def __missing__(self, key: str) -> object:
        try:
            field = self._key_fields[key]
        except KeyError:
            raise KeyError(key) from None
        return self._field_value(field)

    def get(self, key: str, default: object = None) -> object:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        return key in self._key_fields

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented

        present_fields = set()
        for key, value in other.items():
            try:
                field = self._key_fields[key]
            except (KeyError, TypeError):
                return False
            present_fields.add(field)
            if self._field_value(field) != value:
                return False
        return self._required_fields.issubset(present_fields)

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        if equal is NotImplemented:
            return NotImplemented
        return not equal


class _NodeHeartbeat(_AliasDict):
    """Canonical node result with access to its unmodified timestamp."""

    _key_fields = {
        "id": "id",
        "node_id": "id",
        "status": "status",
        "state": "status",
        "age_seconds": "age_seconds",
        "age_s": "age_seconds",
        "timestamp": "timestamp",
        "last_heartbeat": "timestamp",
        "last_heartbeat_utc": "timestamp",
        "last_heartbeat_at": "timestamp",
        "heartbeat": "timestamp",
        "last_seen": "timestamp",
        "last_seen_utc": "timestamp",
        "age": "age_seconds",
        "node": "id",
        "name": "id",
    }
    _required_fields = frozenset(("id", "status", "age_seconds"))

    def __init__(
        self,
        node_id: str,
        status: str,
        age_seconds: int | float | None,
        raw_timestamp: object,
    ) -> None:
        super().__init__(id=node_id, status=status, age_seconds=age_seconds)
        self._raw_timestamp = raw_timestamp

    def _derived_value(self, field: str) -> object:
        if field == "timestamp":
            return self._raw_timestamp
        raise KeyError(field)


class _HeartbeatResult(_AliasDict):
    """Canonical evaluation result with derived convenience fields."""

    _key_fields = {
        "healthy": "healthy",
        "healthy_nodes": "healthy",
        "stale": "stale",
        "stale_nodes": "stale",
        "missing": "missing",
        "missing_nodes": "missing",
        "availability_pct": "availability_pct",
        "availability_percent": "availability_pct",
        "availability_percentage": "availability_pct",
        "availability": "availability_pct",
        "available_pct": "availability_pct",
        "nodes": "nodes",
        "total": "total",
        "node_count": "total",
        "total_nodes": "total",
        "total_count": "total",
        "node_total": "total",
        "healthy_count": "healthy_count",
        "stale_count": "stale_count",
        "missing_count": "missing_count",
        "available": "healthy_count",
        "available_count": "healthy_count",
        "counts": "counts",
        "status_counts": "counts",
        "by_status": "counts",
        "counts_by_status": "counts",
        "classes": "classes",
        "status": "status",
        "overall_status": "status",
        "max_age_s": "max_age_s",
        "max_age_seconds": "max_age_s",
        "now_utc": "now_utc",
        "now": "now_utc",
    }
    _required_fields = frozenset(
        ("healthy", "stale", "missing", "availability_pct", "nodes")
    )

    def __init__(
        self,
        healthy: list[str],
        stale: list[str],
        missing: list[str],
        availability_pct: float,
        nodes: list[_NodeHeartbeat],
        now_utc: datetime,
        max_age_s: int | float,
    ) -> None:
        super().__init__(
            healthy=healthy,
            stale=stale,
            missing=missing,
            availability_pct=availability_pct,
            nodes=nodes,
        )
        self._now_utc = now_utc
        self._max_age_s = max_age_s

    def _derived_value(self, field: str) -> object:
        if field == "total":
            return dict.__getitem__(self, "nodes").__len__()
        if field in ("healthy_count", "stale_count", "missing_count"):
            return len(dict.__getitem__(self, field[: -len("_count")]))
        if field == "counts":
            return {
                status: len(dict.__getitem__(self, status))
                for status in ("healthy", "stale", "missing")
            }
        if field == "classes":
            return {
                status: dict.__getitem__(self, status)
                for status in ("healthy", "stale", "missing")
            }
        if field == "status":
            if dict.__getitem__(self, "missing"):
                return "fail"
            if dict.__getitem__(self, "stale"):
                return "warn"
            return "ok"
        if field == "max_age_s":
            return self._max_age_s
        if field == "now_utc":
            return self._now_utc
        raise KeyError(field)


def _mapping_value(record: Mapping, keys: tuple[str, ...]) -> object:
    for key in keys:
        if key in record:
            return record[key]
    return None


def _record_id(record: Mapping) -> object:
    for key in _ID_KEYS:
        if key in record:
            return record[key]
    raise _InvalidInput("sample mapping must contain a node id")


def _is_single_record(samples: Mapping) -> bool:
    return any(key in samples for key in _ID_KEYS)


def _iter_samples(samples: object) -> Iterable[tuple[object, object]]:
    if isinstance(samples, Mapping):
        if _is_single_record(samples):
            yield _record_id(samples), _mapping_value(samples, _TIMESTAMP_KEYS)
            return
        for node_id, value in samples.items():
            if isinstance(value, Mapping):
                value = _mapping_value(value, _TIMESTAMP_KEYS)
            yield node_id, value
        return

    if samples is None or isinstance(samples, (str, bytes, bytearray)):
        raise _InvalidInput("samples must be a mapping or an iterable of samples")
    try:
        iterator = iter(samples)
    except TypeError:
        raise _InvalidInput("samples must be a mapping or an iterable of samples") from None

    for sample in iterator:
        if isinstance(sample, Mapping):
            yield _record_id(sample), _mapping_value(sample, _TIMESTAMP_KEYS)
            continue
        if sample is None or isinstance(sample, (str, bytes, bytearray)):
            raise _InvalidInput("each sample must be a record mapping or an id/timestamp pair")
        try:
            pair = tuple(sample)
        except TypeError:
            raise _InvalidInput(
                "each sample must be a record mapping or an id/timestamp pair"
            ) from None
        if len(pair) != 2:
            raise _InvalidInput("each id/timestamp pair must contain exactly two items")
        yield pair[0], pair[1]


def _node_id(value: object) -> str:
    if not isinstance(value, str):
        raise _InvalidInput("node ids must be strings")
    node_id = value.strip()
    if not node_id:
        raise _InvalidInput("node ids must not be empty")
    return node_id


def _timestamp_utc(value: object) -> datetime:
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise _InvalidInput("heartbeat timestamps must not be empty")
        if text[-1] in "Zz":
            text = text[:-1] + "+00:00"
        try:
            timestamp = datetime.fromisoformat(text)
        except ValueError:
            raise _InvalidInput(f"malformed ISO-8601 heartbeat timestamp: {value!r}") from None
    else:
        raise _InvalidInput("heartbeat timestamps must be datetimes or ISO-8601 strings")

    try:
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            return timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise _InvalidInput("heartbeat timestamp cannot be converted to UTC") from None


def evaluate_node_heartbeats(
    samples: object, *, now_utc: datetime, max_age_s: int | float = 180
) -> dict:
    """Classify node heartbeats and calculate healthy-node availability.

    Node ids are stripped and sorted. Naive heartbeat timestamps are treated
    as UTC, aware timestamps are converted to UTC, and future timestamps are
    allowed to produce negative ages. Missing heartbeats have no age.

    Args:
        samples: One supported mapping form, or an iterable of record
            mappings or ``(node_id, timestamp)`` pairs.
        now_utc: Timezone-aware evaluation time.
        max_age_s: Finite, non-negative freshness threshold in seconds.

    Returns:
        A dict-like result with canonical ``healthy``, ``stale``, ``missing``,
        ``availability_pct``, and ``nodes`` items. Additional documented
        aliases are available through item lookup, ``get``, and ``in``.

    Raises:
        TypeError: If an argument or sample has an unsupported type.
        ValueError: If a value is malformed, non-finite, negative where
            forbidden, empty, or duplicated.
    """
    if not isinstance(now_utc, datetime):
        raise _InvalidInput("now_utc must be a timezone-aware datetime")
    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise _InvalidInput("now_utc must be timezone-aware")
    try:
        evaluation_time = now_utc.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise _InvalidInput("now_utc cannot be converted to UTC") from None

    if isinstance(max_age_s, bool) or not isinstance(max_age_s, (int, float)):
        raise _InvalidInput("max_age_s must be a finite non-negative int or float")
    if isinstance(max_age_s, float) and not math.isfinite(max_age_s):
        raise _InvalidInput("max_age_s must be finite")
    if max_age_s < 0:
        raise _InvalidInput("max_age_s must be non-negative")

    parsed: dict[str, tuple[object, datetime | None]] = {}
    for raw_node_id, raw_timestamp in _iter_samples(samples):
        node_id = _node_id(raw_node_id)
        if node_id in parsed:
            raise _InvalidInput(f"duplicate node id after stripping: {node_id!r}")
        timestamp = (
            None if raw_timestamp is None else _timestamp_utc(raw_timestamp)
        )
        parsed[node_id] = (raw_timestamp, timestamp)

    healthy: list[str] = []
    stale: list[str] = []
    missing: list[str] = []
    nodes: list[_NodeHeartbeat] = []

    for node_id in sorted(parsed):
        raw_timestamp, timestamp = parsed[node_id]
        if timestamp is None:
            status = "missing"
            age_seconds = None
            missing.append(node_id)
        else:
            age = (evaluation_time - timestamp).total_seconds()
            age_seconds = int(age) if age.is_integer() else age
            if age <= max_age_s:
                status = "healthy"
                healthy.append(node_id)
            else:
                status = "stale"
                stale.append(node_id)
        nodes.append(_NodeHeartbeat(node_id, status, age_seconds, raw_timestamp))

    total = len(nodes)
    availability_pct = round(100.0 * len(healthy) / total, 2) if total else 0.0
    return _HeartbeatResult(
        healthy,
        stale,
        missing,
        availability_pct,
        nodes,
        now_utc,
        max_age_s,
    )
