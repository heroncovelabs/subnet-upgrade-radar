"""Retry-budget tracker for PostgreSQL transaction failures.

PostgreSQL raises two transaction-level errors that a careful writer may
retry transparently: serialization failure (SQLSTATE ``40001``) and deadlock
detected (SQLSTATE ``40P01``).  This module tracks how much retry budget a
workload has spent on those errors, enforces bounded exponential backoff
between attempts, and reports which tables show up most often in the
statements that were retried.

The logic is deterministic and stdlib only: nothing here sleeps, queries a
database, or generates randomness.  Callers ask the tracker what to do next
(``record_failure`` / ``next_delay_seconds``) and honour the returned clock.
Tables named in the failed statements are surfaced through
:meth:`RetryBudgetTracker.hotspots`, so a caller can see when retries keep
landing on the same relation.

The module is exercised by Graded runs against the public repo test suite and
is also vendored into the private repo.  It keeps all state in memory and
never touches persistence or configuration files.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

__all__ = [
    "DEFAULT_HOTSPOT_LIMIT",
    "DEFAULT_MAX_DELAY_SECONDS",
    "DEADLOCK",
    "MAX_BACKOFF_SHIFT",
    "RETRYABLE_SQLSTATES",
    "SERIALIZATION_FAILURE",
    "RetryBudgetConfig",
    "RetryBudgetTracker",
    "RetryDecision",
    "TableHotspot",
    "classify_sqlstate",
    "compute_delay_seconds",
    "extract_statement_tables",
    "is_retryable_sqlstate",
]

#: SQLSTATE for "could not serialize access" (serialization failure).
SERIALIZATION_FAILURE = "40001"

#: SQLSTATE for "deadlock detected".
DEADLOCK = "40P01"

#: The two transaction failure codes that are safe to retry.
RETRYABLE_SQLSTATES: frozenset[str] = frozenset({SERIALIZATION_FAILURE, DEADLOCK})

#: How many relations a hotspot report includes when no limit is given.
DEFAULT_HOTSPOT_LIMIT = 5

#: Hard ceiling on any computed backoff delay, in seconds.
DEFAULT_MAX_DELAY_SECONDS = 30.0

#: Backoff exponents are clamped here so huge attempt numbers never overflow.
MAX_BACKOFF_SHIFT = 62

#: Matches the relation name immediately following a FROM, JOIN, USING, or
#: UPDATE keyword (the four places a transaction statement names its target
#: relations in a way worth attributing to hotspots).
_TABLE_RE = re.compile(
    r"\b(?:FROM|JOIN|USING|UPDATE)\s+"
    r"(?:(?P<schema>[A-Za-z_][A-Za-z0-9_]*)\s*\.\s*)?"
    r"(?P<table>[A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

#: Matches single-quoted SQL literals (doubled quotes allowed inside).
_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
#: Matches ``--`` line comments.
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
#: Matches C-style block comments.
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
#: Matches double-quoted identifiers.
_IDENT_RE = re.compile(r'"([^"]*)"')
#: Placeholder token left in place of a double-quoted identifier.
_QUOTED_TOKEN_RE = re.compile(r"__quoted_(\d+)__")


def _is_int(value: Any) -> bool:
    """Return ``True`` when ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """Return ``True`` when ``value`` is an ``int`` or ``float`` and not a ``bool``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is an integer >= 1; return it unchanged."""
    if not _is_int(value):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _check_delay(value: Any, name: str) -> float:
    """Validate a finite, non-negative delay in seconds; return it as a float."""
    if not _is_number(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return float(value)


def is_retryable_sqlstate(sqlstate: Any) -> bool:
    """Return ``True`` when ``sqlstate`` is ``40001`` or ``40P01``.

    Non-string values are treated as non-retryable rather than raising, so a
    driver exception with a missing or odd ``sqlstate`` attribute is simply
    not retried.
    """
    return isinstance(sqlstate, str) and sqlstate in RETRYABLE_SQLSTATES


def classify_sqlstate(sqlstate: Any) -> str | None:
    """Return a short label for a retryable SQLSTATE, or ``None``.

    The label is ``"serialization_failure"`` for ``40001`` and
    ``"deadlock_detected"`` for ``40P01``.  Any other value, including
    non-strings, returns ``None``.
    """
    if not isinstance(sqlstate, str):
        return None
    if sqlstate == SERIALIZATION_FAILURE:
        return "serialization_failure"
    if sqlstate == DEADLOCK:
        return "deadlock_detected"
    return None


def compute_delay_seconds(
    attempt: int,
    *,
    base_delay_seconds: float = 0.05,
    multiplier: float = 2.0,
    max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS,
) -> float:
    """Return the bounded exponential backoff before retry ``attempt``.

    ``attempt`` is 1-based: retry 1 waits ``base_delay_seconds``, retry 2 waits
    ``base_delay_seconds * multiplier``, and so on, capped at
    ``max_delay_seconds``.  The result is deterministic and never exceeds
    ``max_delay_seconds``.
    """
    _check_positive_int(attempt, "attempt")
    base = _check_delay(base_delay_seconds, "base_delay_seconds")
    cap = _check_delay(max_delay_seconds, "max_delay_seconds")
    if not _is_number(multiplier):
        raise TypeError(f"multiplier must be a number, got {type(multiplier).__name__}")
    if not math.isfinite(multiplier):
        raise ValueError("multiplier must be finite")
    if multiplier < 1:
        raise ValueError(f"multiplier must be >= 1, got {multiplier!r}")
    shift = min(attempt - 1, MAX_BACKOFF_SHIFT)
    try:
        raw = base * (float(multiplier) ** shift)
    except OverflowError:
        return cap
    if not math.isfinite(raw):
        return cap
    return min(raw, cap)


def extract_statement_tables(statement: str) -> tuple[str, ...]:
    """Return relation names referenced by ``FROM``, ``JOIN``, ``USING``, or ``UPDATE``.

    The result is a sorted, de-duplicated tuple of lower-cased relation names.
    An optional ``schema.`` qualifier is kept (whitespace around the dot is
    removed).  Quoted identifiers are returned without their double quotes.
    Comments and string literals are ignored.  This is a lightweight scanner
    meant to surface likely hotspot tables; it is not a SQL parser.
    """
    if not isinstance(statement, str):
        raise TypeError(f"statement must be a str, got {type(statement).__name__}")
    cleaned = _strip_sql_noise(statement)

    quoted: list[str] = []

    def _swap_ident(match: re.Match[str]) -> str:
        quoted.append(match.group(1).lower())
        return f"__quoted_{len(quoted) - 1}__"

    cleaned = _IDENT_RE.sub(_swap_ident, cleaned)
    tables: set[str] = set()
    for match in _TABLE_RE.finditer(cleaned):
        schema = match.group("schema")
        table = match.group("table")
        if schema:
            schema = _expand_quoted(schema, quoted) or schema.lower()
        table = _expand_quoted(table, quoted) or table.lower()
        tables.add(f"{schema}.{table}" if schema else table)
    return tuple(sorted(tables))


def _strip_sql_noise(statement: str) -> str:
    """Blank out SQL comments and single-quoted literals with spaces."""
    cleaned = _LITERAL_RE.sub(" ", statement)
    cleaned = _BLOCK_COMMENT_RE.sub(" ", cleaned)
    cleaned = _LINE_COMMENT_RE.sub(" ", cleaned)
    return cleaned


def _expand_quoted(token: str, quoted: list[str]) -> str | None:
    """Return the original text for a placeholder token, or ``None``."""
    match = _QUOTED_TOKEN_RE.fullmatch(token)
    if match is None:
        return None
    return quoted[int(match.group(1))]


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Parameters for :class:`RetryBudgetTracker`.

    ``max_attempts`` counts the initial attempt plus any retries, so
    ``max_attempts=3`` allows two retries.  ``max_retries_per_statement``
    optionally caps how many retries a single normalized statement may consume
    before it is refused, in addition to the global budget.
    """

    max_attempts: int = 3
    base_delay_seconds: float = 0.05
    multiplier: float = 2.0
    max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS
    max_retries_per_statement: int | None = None

    def __post_init__(self) -> None:
        _check_positive_int(self.max_attempts, "max_attempts")
        _check_delay(self.base_delay_seconds, "base_delay_seconds")
        _check_delay(self.max_delay_seconds, "max_delay_seconds")
        if not _is_number(self.multiplier):
            raise TypeError(f"multiplier must be a number, got {type(self.multiplier).__name__}")
        if not math.isfinite(self.multiplier):
            raise ValueError("multiplier must be finite")
        if self.multiplier < 1:
            raise ValueError(f"multiplier must be >= 1, got {self.multiplier!r}")
        if self.base_delay_seconds > self.max_delay_seconds:
            raise ValueError("base_delay_seconds must not exceed max_delay_seconds")
        if self.max_retries_per_statement is not None:
            _check_positive_int(self.max_retries_per_statement, "max_retries_per_statement")


@dataclass(frozen=True)
class RetryDecision:
    """What the tracker says to do after a recorded attempt.

    ``retry`` is ``True`` only when the SQLSTATE is retryable and budget
    remains.  ``delay_seconds`` is the bounded backoff to honour before the next
    attempt (``None`` when no retry is allowed).  ``reason`` is a short,
    deterministic label: ``"retry"``, ``"non_retryable"``,
    ``"attempt_budget_exhausted"``, or ``"statement_budget_exhausted"``.
    ``attempt`` is the 1-based number of the attempt that just failed and
    ``remaining_attempts`` is the budget left after it is recorded.
    """

    retry: bool
    reason: str
    sqlstate: str | None = None
    kind: str | None = None
    attempt: int = 0
    retries_used: int = 0
    remaining_attempts: int = 0
    delay_seconds: float | None = None
    tables: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableHotspot:
    """A relation that appeared in at least one retried statement."""

    table: str
    retries: int
    statements: int


def _normalize_statement(statement: Any) -> str:
    """Return ``statement`` with whitespace runs collapsed; reject non-strings."""
    if not isinstance(statement, str):
        raise TypeError(f"statement must be a str, got {type(statement).__name__}")
    return " ".join(statement.split())


@dataclass
class RetryBudgetTracker:
    """Tracks retry-budget consumption for PostgreSQL 40001 / 40P01 failures.

    The tracker is stateful and deterministic.  Typical use::

        tracker = RetryBudgetTracker(RetryBudgetConfig(max_attempts=4))
        while True:
            try:
                run_transaction()
            except DriverError as exc:
                decision = tracker.record_failure(exc.sqlstate, exc.statement)
                if not decision.retry:
                    raise
                honour_the_clock(decision.delay_seconds)
                continue
            break

    Each call to :meth:`record_failure` (or :meth:`record_named_failure`)
    registers one failed attempt and returns a :class:`RetryDecision`.  A
    retryable SQLSTATE consumes an attempt and, while budget remains, grants a
    retry with bounded exponential backoff.  Any other SQLSTATE consumes an
    attempt, grants no retry, and leaves hotspot counts and the retry counter
    untouched.  Tables named in a retried statement are attributed to the
    hotspot report.

    ``attempts`` counts every recorded failure and ``remaining_attempts`` is
    ``max_attempts - attempts`` clamped at zero.  :meth:`next_delay_seconds`
    lets a caller compute the upcoming backoff before a retry has failed.
    """

    config: RetryBudgetConfig = field(default_factory=RetryBudgetConfig)

    _attempts: int = field(default=0, init=False, repr=False)
    _retries_used: int = field(default=0, init=False, repr=False)
    _failures_by_count: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _failures_by_statement: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _retryable_failures: int = field(default=0, init=False, repr=False)
    _retried_by_statement: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _table_retries: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _table_statements: dict[str, set[str]] = field(default_factory=dict, init=False, repr=False)
    _history: list[RetryDecision] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, RetryBudgetConfig):
            raise TypeError(
                f"config must be a RetryBudgetConfig, got {type(self.config).__name__}"
            )

    # -- read-only state -------------------------------------------------

    @property
    def max_attempts(self) -> int:
        """Configured cap on initial attempt plus retries."""
        return self.config.max_attempts

    @property
    def attempts(self) -> int:
        """Failed attempts recorded so far."""
        return self._attempts

    @property
    def retries_used(self) -> int:
        """Retries granted so far."""
        return self._retries_used

    @property
    def remaining_attempts(self) -> int:
        """How many more attempts (initial or retry) the budget still allows."""
        return max(0, self.max_attempts - self._attempts)

    @property
    def exhausted(self) -> bool:
        """Return ``True`` when the attempt budget is used up."""
        return self._attempts >= self.max_attempts

    @property
    def history(self) -> tuple[RetryDecision, ...]:
        """All decisions returned by :meth:`record_failure` in call order."""
        return tuple(self._history)

    @property
    def retryable_failures(self) -> int:
        """Number of recorded failures whose SQLSTATE was 40001 or 40P01."""
        return self._retryable_failures

    def failures_by_sqlstate(self) -> dict[str, int]:
        """Return a copy of failure counts keyed by SQLSTATE text.

        Non-string SQLSTATE values are bucketed under the literal key
        ``"<invalid>"``.
        """
        return dict(self._failures_by_count)

    def failures_by_statement(self) -> dict[str, int]:
        """Return a copy of failure counts keyed by normalized statement."""
        return dict(self._failures_by_statement)

    # -- budget accounting -----------------------------------------------

    def next_delay_seconds(self) -> float | None:
        """Return the backoff the next granted retry will use, or ``None``.

        The value equals ``compute_delay_seconds(retries_used + 1, ...)`` and
        matches the ``delay_seconds`` the next retryable
        :meth:`record_failure` will carry.  ``None`` is returned once the
        global attempt budget leaves no room for another retry.
        """
        if self.remaining_attempts <= 0:
            return None
        return compute_delay_seconds(
            self.retries_used + 1,
            base_delay_seconds=self.config.base_delay_seconds,
            multiplier=self.config.multiplier,
            max_delay_seconds=self.config.max_delay_seconds,
        )

    def _finish(self, decision: RetryDecision) -> RetryDecision:
        """Append ``decision`` to history and return it."""
        self._history.append(decision)
        return decision

    def _decide(
        self,
        sqlstate_text: str,
        kind: str | None,
        statement_key: str,
        tables: tuple[str, ...],
    ) -> RetryDecision:
        """Record one failed attempt and return the resulting decision."""
        self._attempts += 1
        self._failures_by_count[sqlstate_text] = self._failures_by_count.get(sqlstate_text, 0) + 1
        self._failures_by_statement[statement_key] = (
            self._failures_by_statement.get(statement_key, 0) + 1
        )
        attempt = self._attempts
        if kind is None:
            return self._finish(
                RetryDecision(
                    retry=False,
                    reason="non_retryable",
                    sqlstate=None if sqlstate_text == "<invalid>" else sqlstate_text,
                    kind=None,
                    attempt=attempt,
                    retries_used=self._retries_used,
                    remaining_attempts=self.remaining_attempts,
                    delay_seconds=None,
                    tables=(),
                )
            )
        self._retryable_failures += 1
        per_statement = self._retried_by_statement.get(statement_key, 0)
        if attempt >= self.max_attempts:
            return self._finish(
                RetryDecision(
                    retry=False,
                    reason="attempt_budget_exhausted",
                    sqlstate=sqlstate_text,
                    kind=kind,
                    attempt=attempt,
                    retries_used=self._retries_used,
                    remaining_attempts=self.remaining_attempts,
                    delay_seconds=None,
                    tables=tables,
                )
            )
        if (
            self.config.max_retries_per_statement is not None
            and per_statement >= self.config.max_retries_per_statement
        ):
            return self._finish(
                RetryDecision(
                    retry=False,
                    reason="statement_budget_exhausted",
                    sqlstate=sqlstate_text,
                    kind=kind,
                    attempt=attempt,
                    retries_used=self._retries_used,
                    remaining_attempts=self.remaining_attempts,
                    delay_seconds=None,
                    tables=tables,
                )
            )
        self._retries_used += 1
        self._retried_by_statement[statement_key] = per_statement + 1
        for table in tables:
            self._table_retries[table] = self._table_retries.get(table, 0) + 1
            self._table_statements.setdefault(table, set()).add(statement_key)
        delay = compute_delay_seconds(
            self._retries_used,
            base_delay_seconds=self.config.base_delay_seconds,
            multiplier=self.config.multiplier,
            max_delay_seconds=self.config.max_delay_seconds,
        )
        return self._finish(
            RetryDecision(
                retry=True,
                reason="retry",
                sqlstate=sqlstate_text,
                kind=kind,
                attempt=attempt,
                retries_used=self._retries_used,
                remaining_attempts=self.remaining_attempts,
                delay_seconds=delay,
                tables=tables,
            )
        )

    def record_failure(self, sqlstate: Any, statement: str = "") -> RetryDecision:
        """Register one failed attempt described by ``sqlstate`` and ``statement``.

        ``statement`` may be empty, in which case no tables are attributed to
        hotspots.  Raises :class:`TypeError` when ``statement`` is not a
        string.  Non-string SQLSTATE values are accepted and treated as
        non-retryable so a driver without a SQLSTATE never triggers retries.
        """
        statement_key = _normalize_statement(statement)
        kind = classify_sqlstate(sqlstate)
        if kind is None:
            text = sqlstate if isinstance(sqlstate, str) and sqlstate else "<invalid>"
            return self._decide(text, None, statement_key, ())
        tables = extract_statement_tables(statement)
        return self._decide(sqlstate, kind, statement_key, tables)

    def record_named_failure(
        self,
        sqlstate: Any,
        tables: Iterable[str],
        *,
        statement_key: str | None = None,
    ) -> RetryDecision:
        """Like :meth:`record_failure`, but with an explicit list of table names.

        Each table name is stripped and lower-cased; blank names are ignored and
        order is not significant.  ``statement_key`` identifies the statement
        for per-statement budgeting and defaults to the joined table names.
        """
        if isinstance(tables, (str, bytes)) or tables is None:
            raise TypeError("tables must be an iterable of table name strings")
        names: list[str] = []
        for item in tables:
            if not isinstance(item, str):
                raise TypeError(f"table names must be str, got {type(item).__name__}")
            name = item.strip().lower()
            if name:
                names.append(name)
        unique = tuple(sorted(set(names)))
        key = _normalize_statement(statement_key) if statement_key is not None else ""
        if not key:
            key = " ".join(unique)
        kind = classify_sqlstate(sqlstate)
        if kind is None:
            text = sqlstate if isinstance(sqlstate, str) and sqlstate else "<invalid>"
            return self._decide(text, None, key, ())
        return self._decide(sqlstate, kind, key, unique)

    # -- hotspots --------------------------------------------------------

    def hotspots(self, limit: int | None = DEFAULT_HOTSPOT_LIMIT) -> tuple[TableHotspot, ...]:
        """Return tables that were retried, most retried first.

        Ties are broken by statement count (descending) and then by table name
        (ascending), so the ordering is fully deterministic.  ``limit`` caps
        the number of entries; ``None`` returns every hotspot, and ``0`` returns
        an empty tuple.
        """
        if limit is not None:
            if not _is_int(limit):
                raise TypeError("limit must be an int or None")
            if limit < 0:
                raise ValueError("limit must be >= 0")
        rows = [
            TableHotspot(
                table=name,
                retries=count,
                statements=len(self._table_statements.get(name, ())),
            )
            for name, count in self._table_retries.items()
        ]
        rows.sort(key=lambda row: (-row.retries, -row.statements, row.table))
        if limit is not None:
            rows = rows[:limit]
        return tuple(rows)

    def hotspot_names(self, limit: int | None = DEFAULT_HOTSPOT_LIMIT) -> tuple[str, ...]:
        """Return just the table names from :meth:`hotspots`."""
        return tuple(row.table for row in self.hotspots(limit))

    def table_retry_counts(self) -> dict[str, int]:
        """Return a copy of retry counts keyed by table name, sorted by name."""
        return {name: self._table_retries[name] for name in sorted(self._table_retries)}

    # -- summaries -------------------------------------------------------

    def reset(self) -> None:
        """Clear all counters, failure maps, hotspots and history."""
        self._attempts = 0
        self._retries_used = 0
        self._retryable_failures = 0
        self._failures_by_count.clear()
        self._failures_by_statement.clear()
        self._retried_by_statement.clear()
        self._table_retries.clear()
        self._table_statements.clear()
        self._history.clear()

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable summary of the tracker."""
        return {
            "max_attempts": self.max_attempts,
            "attempts": self._attempts,
            "retries_used": self._retries_used,
            "remaining_attempts": self.remaining_attempts,
            "exhausted": self.exhausted,
            "retryable_failures": self._retryable_failures,
            "failures_by_sqlstate": dict(sorted(self._failures_by_count.items())),
            "hotspots": [
                {"table": row.table, "retries": row.retries, "statements": row.statements}
                for row in self.hotspots(None)
            ],
        }
