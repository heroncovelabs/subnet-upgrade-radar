"""Turso query-inspect read-storm detection (stdlib only).

Turso's query inspection lists, per SQL statement, how many rows it read and
wrote.  This module turns that listing into a ranked view of the SQL patterns
that read the most rows, the read-to-write ratio of the database and of each
pattern, and alerts for runaway full-table scans.

Input is either the tabular text printed by the inspection command (see
:func:`parse_query_inspect`) or an iterable of :class:`QueryStat` records or
mappings with ``"query"``, ``"rows_read"``, ``"rows_written"`` and an
optional ``"executions"`` key (see :func:`coerce_query_stats`).

Statements are grouped into *patterns* by :func:`normalize_sql`: string and
numeric literals become ``?``, ``IN (?, ?, ...)`` lists collapse to
``in (?)``, whitespace collapses and the text is lower-cased.

A pattern raises a :class:`ScanAlert` when it reads at least
``min_rows_per_execution`` rows per execution and either

* it covers at least ``coverage`` of its table's known row count
  (``table_rows``), or
* it is an unfiltered ``SELECT`` -- it reads ``FROM`` a table with neither a
  ``WHERE`` nor a ``LIMIT`` clause.

An alert is ``"critical"`` when the pattern accounts for at least
``critical_share`` of all rows read, otherwise ``"warning"``.

Everything is deterministic: ties are broken by pattern text, ratios and
shares are rounded half-to-even to :data:`RATIO_DECIMALS` places, and no
clock, randomness or I/O is involved.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_COVERAGE",
    "DEFAULT_CRITICAL_SHARE",
    "DEFAULT_MIN_ROWS_PER_EXECUTION",
    "DEFAULT_TOP_N",
    "RATIO_DECIMALS",
    "SEVERITY_CRITICAL",
    "SEVERITY_WARNING",
    "SIGNATURE",
    "QueryPattern",
    "QueryStat",
    "ReadStormReport",
    "ScanAlert",
    "coerce_query_stats",
    "detect_read_storms",
    "normalize_sql",
    "parse_query_inspect",
    "rank_read_patterns",
    "render_report",
]

DEFAULT_TOP_N = 10
"""Default number of patterns kept in :attr:`ReadStormReport.top_patterns`."""

DEFAULT_MIN_ROWS_PER_EXECUTION = 1_000
"""Default rows read per execution below which no scan alert is raised."""

DEFAULT_COVERAGE = 0.9
"""Default fraction of a table's rows that one execution must read to count as a scan."""

DEFAULT_CRITICAL_SHARE = 0.5
"""Default share of all rows read that makes a scan alert critical."""

RATIO_DECIMALS = 4
"""Decimal places kept on ratios and shares."""

SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

SIGNATURE = "The Ormas team"
"""Signature appended to rendered reports."""

_COLUMN_ALIASES = {
    "query": ("query", "statement", "sql"),
    "rows_read": ("rows_read",),
    "rows_written": ("rows_written",),
    "executions": ("executions", "count", "calls"),
}
_REQUIRED_COLUMNS = ("query", "rows_read", "rows_written")
_CELL_SPLIT = re.compile(r"\t+| {2,}")
_SEPARATOR_LINE = re.compile(r"^[\s\-=+|]+$")
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_NUMBER_LITERAL = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_IN_LIST = re.compile(r"\bin\s*\(\s*\?(?:\s*,\s*\?)*\s*\)")
_WHITESPACE = re.compile(r"\s+")
_FROM_TABLE = re.compile(r"\bfrom\s+([\w.\"`\[\]]+)")
_WHERE_OR_LIMIT = re.compile(r"\b(?:where|limit)\b")


@dataclass(frozen=True)
class QueryStat:
    """Rows read and written by one SQL statement in a query-inspect listing.

    Attributes:
        query: The SQL text (non-empty).
        rows_read: Total rows read (non-negative int).
        rows_written: Total rows written (non-negative int).
        executions: Number of executions the totals cover (positive int).
    """

    query: str
    rows_read: int
    rows_written: int
    executions: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be a non-empty string")
        _check_count(self.rows_read, "rows_read", minimum=0)
        _check_count(self.rows_written, "rows_written", minimum=0)
        _check_count(self.executions, "executions", minimum=1)


@dataclass(frozen=True)
class QueryPattern:
    """Aggregated read/write totals for one normalized SQL pattern.

    Attributes:
        pattern: Normalized SQL text (see :func:`normalize_sql`).
        rows_read: Rows read by every statement matching the pattern.
        rows_written: Rows written by every statement matching the pattern.
        executions: Executions summed across matching statements.
        read_share: ``rows_read`` as a fraction of all rows read (``0.0`` when
            nothing was read).
        read_write_ratio: ``rows_read / rows_written``, or ``None`` when the
            pattern wrote no rows.
    """

    pattern: str
    rows_read: int
    rows_written: int
    executions: int
    read_share: float
    read_write_ratio: float | None

    @property
    def rows_per_execution(self) -> float:
        """Average rows read per execution."""
        return _ratio(self.rows_read, self.executions)


@dataclass(frozen=True)
class ScanAlert:
    """A pattern flagged as a runaway full-table scan.

    Attributes:
        pattern: Normalized SQL text of the offending pattern.
        table: Table the pattern reads from, or ``None`` if not found.
        rows_read: Total rows read by the pattern.
        rows_per_execution: Average rows read per execution.
        read_share: Share of all rows read taken by the pattern.
        severity: ``"warning"`` or ``"critical"``.
        reasons: Why the pattern was flagged, in a stable order.
    """

    pattern: str
    table: str | None
    rows_read: int
    rows_per_execution: float
    read_share: float
    severity: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ReadStormReport:
    """Summary of a query-inspect listing.

    Attributes:
        total_rows_read: Rows read across all statements.
        total_rows_written: Rows written across all statements.
        read_write_ratio: ``total_rows_read / total_rows_written``, or
            ``None`` when nothing was written.
        top_patterns: Highest row-reading patterns, most rows read first.
        scan_alerts: Runaway scan alerts, most rows read first.
    """

    total_rows_read: int
    total_rows_written: int
    read_write_ratio: float | None
    top_patterns: tuple[QueryPattern, ...]
    scan_alerts: tuple[ScanAlert, ...]

    @property
    def has_critical(self) -> bool:
        """``True`` when any scan alert is critical."""
        return any(alert.severity == SEVERITY_CRITICAL for alert in self.scan_alerts)


def _check_count(value: Any, field: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")


def _check_fraction(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    if not 0 < value <= 1:
        raise ValueError(f"{field} must be in (0, 1], got {value!r}")
    return float(value)


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, RATIO_DECIMALS)


def _optional_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else _ratio(numerator, denominator)


def normalize_sql(query: str) -> str:
    """Return the pattern of ``query`` with literals replaced by ``?``.

    >>> normalize_sql("SELECT * FROM users WHERE id IN (1, 2, 3) AND name = 'x'")
    'select * from users where id in (?) and name = ?'
    """
    if not isinstance(query, str):
        raise TypeError(f"query must be a str, got {type(query).__name__}")
    text = _STRING_LITERAL.sub("?", query)
    text = _NUMBER_LITERAL.sub("?", text)
    text = _WHITESPACE.sub(" ", text).strip().rstrip(";").strip().lower()
    return _IN_LIST.sub("in (?)", text)


def _parse_count(cell: str, field: str, line_number: int) -> int:
    digits = cell.replace(",", "").replace("_", "")
    if not digits.isdigit():
        raise ValueError(f"line {line_number}: {field} must be a non-negative integer, got {cell!r}")
    return int(digits)


def _header_columns(cells: list[str]) -> dict[str, int]:
    columns: dict[str, int] = {}
    for index, cell in enumerate(cells):
        name = _WHITESPACE.sub("_", cell.strip().lower())
        for column, aliases in _COLUMN_ALIASES.items():
            if name in aliases:
                if column in columns:
                    raise ValueError(f"duplicate {column} column in header")
                columns[column] = index
    missing = [column for column in _REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"header is missing column(s): {', '.join(missing)}")
    return columns


def _split_row(line: str, width: int, query_index: int) -> list[str]:
    """Split a row into ``width`` cells, folding extra cells into the query."""
    cells = _CELL_SPLIT.split(line.strip())
    if len(cells) < width:
        return cells
    tail = width - query_index - 1
    query = "  ".join(cells[query_index : len(cells) - tail])
    return cells[:query_index] + [query] + cells[len(cells) - tail :]


def parse_query_inspect(text: str) -> list[QueryStat]:
    """Parse tabular query-inspect output into :class:`QueryStat` records.

    The first non-blank line is the header; cells are separated by tabs or
    runs of two or more spaces.  Recognised (case-insensitive) headers are
    ``QUERY`` (or ``STATEMENT``/``SQL``), ``ROWS READ``, ``ROWS WRITTEN`` and
    an optional ``EXECUTIONS`` (or ``COUNT``/``CALLS``).  Counts may use
    ``,`` or ``_`` digit separators.  Blank lines and ruler lines made of
    ``-``, ``=``, ``+`` or ``|`` are skipped.  Empty text yields ``[]``.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        ValueError: for a missing header column, a row with the wrong number
            of cells, an empty query or a malformed count.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    columns: dict[str, int] | None = None
    width = 0
    stats: list[QueryStat] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or _SEPARATOR_LINE.match(line):
            continue
        if columns is None:
            header = _CELL_SPLIT.split(line.strip())
            columns = _header_columns(header)
            width = len(header)
            continue
        cells = _split_row(line, width, columns["query"])
        if len(cells) != width:
            raise ValueError(f"line {line_number}: expected {width} cells, got {len(cells)}")
        query = cells[columns["query"]].strip()
        if not query:
            raise ValueError(f"line {line_number}: query is empty")
        executions = 1
        if "executions" in columns:
            executions = _parse_count(cells[columns["executions"]], "executions", line_number)
            if executions < 1:
                raise ValueError(f"line {line_number}: executions must be >= 1")
        stats.append(
            QueryStat(
                query=query,
                rows_read=_parse_count(cells[columns["rows_read"]], "rows_read", line_number),
                rows_written=_parse_count(
                    cells[columns["rows_written"]], "rows_written", line_number
                ),
                executions=executions,
            )
        )
    return stats


def coerce_query_stats(items: Iterable[QueryStat | Mapping[str, Any]]) -> list[QueryStat]:
    """Validate ``items`` and return them as :class:`QueryStat` records.

    Each item is a :class:`QueryStat` or a mapping with ``"query"``,
    ``"rows_read"`` and ``"rows_written"`` keys and an optional
    ``"executions"`` key (default ``1``).

    Raises:
        TypeError: for a non-iterable input, an item of the wrong type or a
            badly typed field.
        ValueError: for missing keys, empty queries or out-of-range counts.
    """
    if isinstance(items, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"items must be an iterable of records, got {type(items).__name__}")
    stats: list[QueryStat] = []
    for index, item in enumerate(items):
        if isinstance(item, QueryStat):
            stats.append(item)
        elif isinstance(item, Mapping):
            missing = [key for key in _REQUIRED_COLUMNS if key not in item]
            if missing:
                raise ValueError(f"items[{index}] is missing key(s): {', '.join(missing)}")
            stats.append(
                QueryStat(
                    query=item["query"],
                    rows_read=item["rows_read"],
                    rows_written=item["rows_written"],
                    executions=item.get("executions", 1),
                )
            )
        else:
            raise TypeError(
                f"items[{index}] must be a QueryStat or mapping, got {type(item).__name__}"
            )
    return stats


def _aggregate(stats: list[QueryStat]) -> list[QueryPattern]:
    """Group statements by pattern, sorted by rows read desc then pattern."""
    totals: dict[str, list[int]] = {}
    for stat in stats:
        entry = totals.setdefault(normalize_sql(stat.query), [0, 0, 0])
        entry[0] += stat.rows_read
        entry[1] += stat.rows_written
        entry[2] += stat.executions
    total_read = sum(entry[0] for entry in totals.values())
    patterns = [
        QueryPattern(
            pattern=pattern,
            rows_read=read,
            rows_written=written,
            executions=executions,
            read_share=_ratio(read, total_read) if total_read else 0.0,
            read_write_ratio=_optional_ratio(read, written),
        )
        for pattern, (read, written, executions) in totals.items()
    ]
    patterns.sort(key=lambda item: (-item.rows_read, item.pattern))
    return patterns


def rank_read_patterns(
    stats: Iterable[QueryStat | Mapping[str, Any]], *, top_n: int = DEFAULT_TOP_N
) -> list[QueryPattern]:
    """Return the ``top_n`` patterns reading the most rows, most first.

    Ties on rows read are broken by pattern text so the order is stable.
    """
    _check_count(top_n, "top_n", minimum=1)
    return _aggregate(coerce_query_stats(stats))[:top_n]


def _table_of(pattern: str) -> str | None:
    match = _FROM_TABLE.search(pattern)
    if match is None:
        return None
    return match.group(1).strip("\"`[]")


def _is_unfiltered_select(pattern: str) -> bool:
    return (
        pattern.startswith("select ")
        and _FROM_TABLE.search(pattern) is not None
        and _WHERE_OR_LIMIT.search(pattern) is None
    )


def _scan_alert(
    pattern: QueryPattern,
    *,
    min_rows_per_execution: int,
    table_rows: Mapping[str, int],
    coverage: float,
    critical_share: float,
) -> ScanAlert | None:
    per_execution = pattern.rows_read / pattern.executions
    if per_execution < min_rows_per_execution:
        return None
    table = _table_of(pattern.pattern)
    reasons: list[str] = []
    known_rows = table_rows.get(table) if table is not None else None
    if known_rows and per_execution >= coverage * known_rows:
        reasons.append(f"reads {per_execution / known_rows:.0%} of table {table} per execution")
    if _is_unfiltered_select(pattern.pattern):
        reasons.append("SELECT without WHERE or LIMIT")
    if not reasons:
        return None
    severity = SEVERITY_CRITICAL if pattern.read_share >= critical_share else SEVERITY_WARNING
    return ScanAlert(
        pattern=pattern.pattern,
        table=table,
        rows_read=pattern.rows_read,
        rows_per_execution=pattern.rows_per_execution,
        read_share=pattern.read_share,
        severity=severity,
        reasons=tuple(reasons),
    )


def _check_table_rows(table_rows: Mapping[str, int] | None) -> dict[str, int]:
    if table_rows is None:
        return {}
    if not isinstance(table_rows, Mapping):
        raise TypeError(f"table_rows must be a mapping, got {type(table_rows).__name__}")
    checked: dict[str, int] = {}
    for table, rows in table_rows.items():
        if not isinstance(table, str) or not table:
            raise ValueError("table_rows keys must be non-empty strings")
        _check_count(rows, f"table_rows[{table!r}]", minimum=0)
        checked[table.lower()] = rows
    return checked


def detect_read_storms(
    stats: Iterable[QueryStat | Mapping[str, Any]] | str,
    *,
    top_n: int = DEFAULT_TOP_N,
    min_rows_per_execution: int = DEFAULT_MIN_ROWS_PER_EXECUTION,
    table_rows: Mapping[str, int] | None = None,
    coverage: float = DEFAULT_COVERAGE,
    critical_share: float = DEFAULT_CRITICAL_SHARE,
) -> ReadStormReport:
    """Rank read-heavy patterns and flag runaway full-table scans.

    Args:
        stats: Query-inspect text (parsed with :func:`parse_query_inspect`)
            or records accepted by :func:`coerce_query_stats`.
        top_n: Number of patterns kept in ``top_patterns`` (>= 1).  Scan
            alerts consider every pattern, not only the top ones.
        min_rows_per_execution: Rows read per execution a pattern must reach
            before it can be flagged (>= 0).
        table_rows: Optional known row count per table (matched
            case-insensitively); enables the coverage rule.
        coverage: Fraction of a table's rows, in ``(0, 1]``, that one
            execution must read to count as a full scan.
        critical_share: Share of all rows read, in ``(0, 1]``, at which an
            alert becomes critical.

    Raises:
        TypeError: for badly typed inputs or options.
        ValueError: for malformed records or out-of-range options.
    """
    _check_count(top_n, "top_n", minimum=1)
    _check_count(min_rows_per_execution, "min_rows_per_execution", minimum=0)
    coverage = _check_fraction(coverage, "coverage")
    critical_share = _check_fraction(critical_share, "critical_share")
    known_rows = _check_table_rows(table_rows)
    records = parse_query_inspect(stats) if isinstance(stats, str) else coerce_query_stats(stats)

    patterns = _aggregate(records)
    total_read = sum(pattern.rows_read for pattern in patterns)
    total_written = sum(pattern.rows_written for pattern in patterns)
    alerts = [
        alert
        for pattern in patterns
        if (
            alert := _scan_alert(
                pattern,
                min_rows_per_execution=min_rows_per_execution,
                table_rows=known_rows,
                coverage=coverage,
                critical_share=critical_share,
            )
        )
        is not None
    ]
    return ReadStormReport(
        total_rows_read=total_read,
        total_rows_written=total_written,
        read_write_ratio=_optional_ratio(total_read, total_written),
        top_patterns=tuple(patterns[:top_n]),
        scan_alerts=tuple(alerts),
    )


def _format_ratio(ratio: float | None) -> str:
    return "n/a (no writes)" if ratio is None else f"{ratio:g}"


def render_report(report: ReadStormReport) -> str:
    """Render ``report`` as plain text signed by :data:`SIGNATURE`."""
    if not isinstance(report, ReadStormReport):
        raise TypeError(f"report must be a ReadStormReport, got {type(report).__name__}")
    lines = [
        "Turso read-storm report",
        f"Rows read: {report.total_rows_read}",
        f"Rows written: {report.total_rows_written}",
        f"Read/write ratio: {_format_ratio(report.read_write_ratio)}",
        "",
        "Top row-reading patterns:",
    ]
    if not report.top_patterns:
        lines.append("  (none)")
    for rank, pattern in enumerate(report.top_patterns, start=1):
        lines.append(
            f"  {rank}. {pattern.rows_read} rows read ({pattern.read_share:.1%}), "
            f"r/w {_format_ratio(pattern.read_write_ratio)}: {pattern.pattern}"
        )
    lines.extend(["", "Full-table scan alerts:"])
    if not report.scan_alerts:
        lines.append("  (none)")
    for alert in report.scan_alerts:
        lines.append(
            f"  [{alert.severity.upper()}] {alert.pattern} -- "
            f"{alert.rows_per_execution:g} rows/execution; {'; '.join(alert.reasons)}"
        )
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines)
