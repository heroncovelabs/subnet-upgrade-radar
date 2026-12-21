"""Audit PostgreSQL serialization-failure retry logs.

PostgreSQL aborts ``SERIALIZABLE`` transactions with SQLSTATE ``40001``
(``serialization_failure``) and deadlocked ones with ``40P01``
(``deadlock_detected``); well-behaved clients retry both. This module turns a
retry log into a per-table contention summary with nearest-rank p50/p95 retry
counts so operators can spot hot tables.

Each log event is one failed attempt, given either as a mapping or as a
``key=value`` line such as ``txn=t1 table=public.orders sqlstate=40001``.
The retry count of a transaction is the number of failed attempts logged for
it. Events with any other SQLSTATE are counted as ignored, not rejected.

Stdlib only, deterministic, and side-effect free. Output contains only table
names, SQLSTATEs and counts, so reports are safe to publish from the public
repo as well as the private repo.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SERIALIZATION_FAILURE = "40001"
DEADLOCK_DETECTED = "40P01"

#: SQLSTATEs that signal a retryable serialization conflict.
RETRYABLE_SQLSTATES: frozenset[str] = frozenset({SERIALIZATION_FAILURE, DEADLOCK_DETECTED})

SIGNATURE = "The Ormas team"

_SQLSTATE_RE = re.compile(r"^[0-9A-Z]{5}$")
_REQUIRED_FIELDS = ("txn", "table", "sqlstate")


@dataclass(frozen=True)
class RetryEvent:
    """One failed transaction attempt taken from the retry log."""

    txn: str
    table: str
    sqlstate: str


@dataclass(frozen=True)
class TableContention:
    """Serialization-failure statistics for a single table."""

    table: str
    failures: int
    serialization_failures: int
    deadlocks: int
    transactions: int
    share: float
    p50_retries: int
    p95_retries: int
    max_retries: int
    high_contention: bool


@dataclass(frozen=True)
class RetryAuditReport:
    """Summary of a retry log.

    ``tables`` is ordered by failures (descending), then table name.
    """

    total_events: int
    ignored_events: int
    transactions: int
    p50_retries: int
    p95_retries: int
    tables: tuple[TableContention, ...]

    @property
    def high_contention_tables(self) -> tuple[str, ...]:
        """Names of tables flagged as high contention, in report order."""
        return tuple(entry.table for entry in self.tables if entry.high_contention)


def percentile(values: Iterable[int], pct: float) -> int:
    """Return the nearest-rank ``pct`` percentile of ``values``.

    ``pct`` must lie in ``(0, 100]``. An empty input yields ``0``.
    """
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError("pct must be a number")
    if not math.isfinite(pct) or not 0 < pct <= 100:
        raise ValueError("pct must be within (0, 100]")
    ordered = sorted(values)
    if not ordered:
        return 0
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def parse_retry_log_line(line: str) -> RetryEvent:
    """Parse a ``key=value`` retry-log line into a :class:`RetryEvent`.

    Keys may appear in any order; unknown keys are ignored. ``txn``, ``table``
    and ``sqlstate`` are required.
    """
    if not isinstance(line, str):
        raise TypeError("log line must be a str")
    fields: dict[str, str] = {}
    for token in line.split():
        key, sep, value = token.partition("=")
        if not sep or not key:
            raise ValueError(f"malformed token in log line: {token!r}")
        fields[key] = value
    return _event_from_mapping(fields)


def _event_from_mapping(record: Mapping[str, object]) -> RetryEvent:
    values: dict[str, str] = {}
    for name in _REQUIRED_FIELDS:
        if name not in record:
            raise ValueError(f"retry event is missing {name!r}")
        value = record[name]
        if not isinstance(value, str):
            raise TypeError(f"retry event field {name!r} must be a str")
        value = value.strip()
        if not value:
            raise ValueError(f"retry event field {name!r} must not be empty")
        values[name] = value
    sqlstate = values["sqlstate"].upper()
    if not _SQLSTATE_RE.fullmatch(sqlstate):
        raise ValueError(f"invalid SQLSTATE: {values['sqlstate']!r}")
    return RetryEvent(txn=values["txn"], table=values["table"], sqlstate=sqlstate)


def _coerce_event(record: object) -> RetryEvent:
    if isinstance(record, RetryEvent):
        return record
    if isinstance(record, str):
        return parse_retry_log_line(record)
    if isinstance(record, Mapping):
        return _event_from_mapping(record)
    raise TypeError("retry events must be RetryEvent, mapping, or str")


def _validate_thresholds(min_failures: int, min_share: float) -> None:
    if isinstance(min_failures, bool) or not isinstance(min_failures, int):
        raise TypeError("min_failures must be an int")
    if min_failures < 1:
        raise ValueError("min_failures must be >= 1")
    if isinstance(min_share, bool) or not isinstance(min_share, (int, float)):
        raise TypeError("min_share must be a number")
    if not math.isfinite(min_share) or not 0 <= min_share <= 1:
        raise ValueError("min_share must be within [0, 1]")


def audit_retry_log(
    events: Iterable[RetryEvent | Mapping[str, object] | str],
    *,
    min_failures: int = 3,
    min_share: float = 0.25,
) -> RetryAuditReport:
    """Summarise serialization retries and flag high-contention tables.

    A table is high contention when it has at least ``min_failures`` retryable
    failures and accounts for at least ``min_share`` of all of them.
    """
    if isinstance(events, (str, bytes)) or isinstance(events, Mapping):
        raise TypeError("events must be an iterable of retry events")
    _validate_thresholds(min_failures, min_share)

    total = 0
    ignored = 0
    txn_retries: dict[str, int] = {}
    table_txn_retries: dict[str, dict[str, int]] = {}
    table_sqlstates: dict[str, dict[str, int]] = {}
    for record in events:
        event = _coerce_event(record)
        total += 1
        if event.sqlstate not in RETRYABLE_SQLSTATES:
            ignored += 1
            continue
        txn_retries[event.txn] = txn_retries.get(event.txn, 0) + 1
        per_txn = table_txn_retries.setdefault(event.table, {})
        per_txn[event.txn] = per_txn.get(event.txn, 0) + 1
        states = table_sqlstates.setdefault(event.table, {})
        states[event.sqlstate] = states.get(event.sqlstate, 0) + 1

    retryable = total - ignored
    tables: list[TableContention] = []
    for table, per_txn in table_txn_retries.items():
        counts = list(per_txn.values())
        failures = sum(counts)
        share = failures / retryable
        states = table_sqlstates[table]
        tables.append(
            TableContention(
                table=table,
                failures=failures,
                serialization_failures=states.get(SERIALIZATION_FAILURE, 0),
                deadlocks=states.get(DEADLOCK_DETECTED, 0),
                transactions=len(counts),
                share=round(share, 4),
                p50_retries=percentile(counts, 50),
                p95_retries=percentile(counts, 95),
                max_retries=max(counts),
                high_contention=failures >= min_failures and share >= min_share,
            )
        )
    tables.sort(key=lambda entry: (-entry.failures, entry.table))

    overall = list(txn_retries.values())
    return RetryAuditReport(
        total_events=total,
        ignored_events=ignored,
        transactions=len(overall),
        p50_retries=percentile(overall, 50),
        p95_retries=percentile(overall, 95),
        tables=tuple(tables),
    )


def render_markdown(report: RetryAuditReport) -> str:
    """Render ``report`` as a Markdown summary signed by the Ormas team."""
    if not isinstance(report, RetryAuditReport):
        raise TypeError("report must be a RetryAuditReport")
    lines = [
        "# PostgreSQL serialization retry audit",
        "",
        f"- Events: {report.total_events} ({report.ignored_events} ignored)",
        f"- Transactions retried: {report.transactions}",
        f"- Retries per transaction: p50={report.p50_retries} p95={report.p95_retries}",
        "",
    ]
    if report.tables:
        lines += [
            "| Table | Failures | 40001 | 40P01 | Txns | Share | p50 | p95 | Hot |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for entry in report.tables:
            lines.append(
                f"| {entry.table} | {entry.failures} | {entry.serialization_failures}"
                f" | {entry.deadlocks} | {entry.transactions} | {entry.share:.1%}"
                f" | {entry.p50_retries} | {entry.p95_retries}"
                f" | {'yes' if entry.high_contention else 'no'} |"
            )
    else:
        lines.append("No serialization retries recorded.")
    lines += ["", f"— {SIGNATURE}"]
    return "\n".join(lines) + "\n"
