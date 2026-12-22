"""SQLite-to-PostgreSQL staging parity report for cutover checks (pure stdlib).

Before cutting the private repo's radar store over from SQLite to a staging
PostgreSQL database, every table is compared on three axes:

* **Row counts** must match exactly.
* **BIGSERIAL watermarks**: the PostgreSQL sequence must hand out an id
  strictly greater than the largest SQLite ``rowid``, otherwise the first
  insert after cutover collides with a migrated row. Following PostgreSQL
  semantics, the next value is ``last_value + 1`` when ``is_called`` is true
  and ``last_value`` otherwise.
* **Trigger event histories**: the ordered ``(trigger, operation)`` events
  recorded on each side must be identical; per-pair count deltas and the
  first diverging position are reported.

Snapshots map table name to a mapping. SQLite tables carry ``row_count``,
``max_rowid`` and ``trigger_events``; PostgreSQL tables carry ``row_count``,
``sequence_last_value``, optional ``sequence_is_called`` (default ``True``)
and ``trigger_events``. Each trigger event is a mapping with ``trigger`` and
``operation`` (``INSERT``, ``UPDATE`` or ``DELETE``, case-insensitive).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

OPERATIONS = ("INSERT", "UPDATE", "DELETE")
SIGNATURE = "The Ormas team"

TriggerEvent = Tuple[str, str]


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field}: expected an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field}: must be non-negative, got {value}")
    return value


def _table_name(name: Any, side: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{side}: table names must be non-empty strings, got {name!r}")
    return name


def _trigger_events(raw: Any, field: str) -> List[TriggerEvent]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{field}: expected a sequence of trigger events")
    events: List[TriggerEvent] = []
    for index, event in enumerate(raw):
        where = f"{field}[{index}]"
        if not isinstance(event, Mapping):
            raise TypeError(f"{where}: expected a mapping")
        trigger = event.get("trigger")
        if not isinstance(trigger, str) or not trigger.strip():
            raise ValueError(f"{where}.trigger: must be a non-empty string")
        operation = event.get("operation")
        if not isinstance(operation, str) or operation.upper() not in OPERATIONS:
            raise ValueError(f"{where}.operation: must be one of {', '.join(OPERATIONS)}, got {operation!r}")
        events.append((trigger, operation.upper()))
    return events


def _table_entry(entry: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(entry, Mapping):
        raise TypeError(f"{field}: expected a mapping")
    return entry


def _normalize_sqlite(snapshot: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(snapshot, Mapping):
        raise TypeError("sqlite_snapshot: expected a mapping of table name to table stats")
    tables: Dict[str, Dict[str, Any]] = {}
    for name, raw in snapshot.items():
        field = f"sqlite_snapshot[{_table_name(name, 'sqlite_snapshot')!r}]"
        entry = _table_entry(raw, field)
        tables[name] = {
            "row_count": _non_negative_int(entry.get("row_count"), f"{field}.row_count"),
            "max_rowid": _non_negative_int(entry.get("max_rowid"), f"{field}.max_rowid"),
            "trigger_events": _trigger_events(entry.get("trigger_events", ()), f"{field}.trigger_events"),
        }
    return tables


def _normalize_postgres(snapshot: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(snapshot, Mapping):
        raise TypeError("postgres_snapshot: expected a mapping of table name to table stats")
    tables: Dict[str, Dict[str, Any]] = {}
    for name, raw in snapshot.items():
        field = f"postgres_snapshot[{_table_name(name, 'postgres_snapshot')!r}]"
        entry = _table_entry(raw, field)
        last_value = entry.get("sequence_last_value")
        if isinstance(last_value, bool) or not isinstance(last_value, int):
            raise TypeError(f"{field}.sequence_last_value: expected an int")
        if last_value < 1:
            raise ValueError(f"{field}.sequence_last_value: BIGSERIAL sequences start at 1, got {last_value}")
        is_called = entry.get("sequence_is_called", True)
        if not isinstance(is_called, bool):
            raise TypeError(f"{field}.sequence_is_called: expected a bool")
        tables[name] = {
            "row_count": _non_negative_int(entry.get("row_count"), f"{field}.row_count"),
            "next_sequence_value": last_value + 1 if is_called else last_value,
            "trigger_events": _trigger_events(entry.get("trigger_events", ()), f"{field}.trigger_events"),
        }
    return tables


def _event_counts(events: Sequence[TriggerEvent]) -> Dict[TriggerEvent, int]:
    counts: Dict[TriggerEvent, int] = {}
    for event in events:
        counts[event] = counts.get(event, 0) + 1
    return counts


def _first_divergence(source: Sequence[TriggerEvent], target: Sequence[TriggerEvent]) -> Optional[int]:
    for index, (left, right) in enumerate(zip(source, target)):
        if left != right:
            return index
    if len(source) != len(target):
        return min(len(source), len(target))
    return None


def _compare_table(name: str, source: Dict[str, Any], target: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[Dict[str, str]] = []

    row_delta = target["row_count"] - source["row_count"]
    if row_delta:
        issues.append({
            "table": name,
            "check": "row_count",
            "detail": f"{name}: SQLite has {source['row_count']} rows, PostgreSQL has {target['row_count']}.",
        })

    headroom = target["next_sequence_value"] - source["max_rowid"] - 1
    if headroom < 0:
        issues.append({
            "table": name,
            "check": "sequence_watermark",
            "detail": (
                f"{name}: next BIGSERIAL value {target['next_sequence_value']} does not exceed "
                f"SQLite max rowid {source['max_rowid']}."
            ),
        })

    source_counts = _event_counts(source["trigger_events"])
    target_counts = _event_counts(target["trigger_events"])
    trigger_deltas = [
        {
            "trigger": trigger,
            "operation": operation,
            "sqlite": source_counts.get((trigger, operation), 0),
            "postgres": target_counts.get((trigger, operation), 0),
        }
        for trigger, operation in sorted(set(source_counts) | set(target_counts))
        if source_counts.get((trigger, operation), 0) != target_counts.get((trigger, operation), 0)
    ]
    divergence = _first_divergence(source["trigger_events"], target["trigger_events"])
    if divergence is not None:
        issues.append({
            "table": name,
            "check": "trigger_history",
            "detail": f"{name}: trigger event histories diverge at position {divergence}.",
        })

    return {
        "table": name,
        "sqlite_rows": source["row_count"],
        "postgres_rows": target["row_count"],
        "row_delta": row_delta,
        "sqlite_max_rowid": source["max_rowid"],
        "postgres_next_sequence_value": target["next_sequence_value"],
        "sequence_headroom": headroom,
        "trigger_events_sqlite": len(source["trigger_events"]),
        "trigger_events_postgres": len(target["trigger_events"]),
        "trigger_count_deltas": trigger_deltas,
        "first_trigger_divergence": divergence,
        "in_parity": not issues,
        "issues": issues,
    }


def build_parity_report(sqlite_snapshot: Mapping[str, Any], postgres_snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    """Compare SQLite and staging PostgreSQL snapshots table by table.

    Raises ``TypeError``/``ValueError`` on malformed snapshots. Tables are
    reported in sorted order; a table present on only one side is reported as
    a ``table_missing`` issue. ``ready`` is true only when every check passes.
    """
    source = _normalize_sqlite(sqlite_snapshot)
    target = _normalize_postgres(postgres_snapshot)

    tables: List[Dict[str, Any]] = []
    issues: List[Dict[str, str]] = []
    for name in sorted(set(source) | set(target)):
        if name not in target:
            issues.append({"table": name, "check": "table_missing", "detail": f"{name}: missing from PostgreSQL."})
            continue
        if name not in source:
            issues.append({"table": name, "check": "table_missing", "detail": f"{name}: missing from SQLite."})
            continue
        table = _compare_table(name, source[name], target[name])
        tables.append(table)
        issues.extend(table["issues"])

    return {
        "ready": not issues,
        "tables_compared": len(tables),
        "tables_in_parity": sum(1 for table in tables if table["in_parity"]),
        "tables": tables,
        "issues": issues,
    }


def render_parity_markdown(report: Mapping[str, Any]) -> str:
    """Render a report from :func:`build_parity_report` as Graded Markdown."""
    verdict = "READY" if report["ready"] else "BLOCKED"
    lines = [
        "# Graded cutover parity report: SQLite to PostgreSQL staging",
        "",
        f"Verdict: **{verdict}** ({report['tables_in_parity']}/{report['tables_compared']} tables in parity)",
        "",
        "| Table | Rows (SQLite/PostgreSQL) | Max rowid | Next sequence | Trigger events | Parity |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for table in report["tables"]:
        lines.append(
            f"| {table['table']} | {table['sqlite_rows']}/{table['postgres_rows']} "
            f"| {table['sqlite_max_rowid']} | {table['postgres_next_sequence_value']} "
            f"| {table['trigger_events_sqlite']}/{table['trigger_events_postgres']} "
            f"| {'ok' if table['in_parity'] else 'mismatch'} |"
        )
    if report["issues"]:
        lines += ["", "## Issues", ""]
        lines += [f"- [{issue['check']}] {issue['detail']}" for issue in report["issues"]]
    lines += [
        "",
        "Generated from private repo staging snapshots; publish only this summary to the public repo.",
        "",
        f"-- {SIGNATURE}",
    ]
    return "\n".join(lines) + "\n"
