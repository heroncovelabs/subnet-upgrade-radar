"""Verify table-level storage parity after a SQLite/Turso to PostgreSQL migration.

A snapshot is a mapping of table name to an iterable of rows, where each row
is a sequence of column values, for example::

    {
        "subnets": [(1, "apex", 0.5), (2, "text", 0.25)],
        "alerts": [],
    }

For every table :func:`fingerprint_table` computes the row count and a
rolling SHA-256 checksum. Each row is encoded canonically (see below) and
folded into a running digest::

    digest_0 = 32 zero bytes
    digest_i = sha256(digest_{i-1} || encode(row_i))

The checksum is the hex form of the final digest, so an empty table has the
checksum ``"0" * 64``. By default rows are folded in sorted order of their
encodings, which makes the checksum independent of the physical row order
each engine returns; pass ``order_sensitive=True`` to fold rows in input
order instead (useful when both sides are read with the same ``ORDER BY``).

Values are normalized so that the same logical data stored in SQLite/Turso
and in PostgreSQL produces the same encoding:

* ``None`` is SQL ``NULL``;
* ``bool`` is encoded as the integer ``0`` / ``1`` (SQLite has no boolean
  storage class);
* ``int`` is encoded by its decimal text;
* ``float`` must be finite and is encoded with :meth:`float.hex`; ``-0.0`` is
  folded into ``0.0``. Non-finite floats raise :class:`ValueError` because
  SQLite stores ``NaN`` as ``NULL`` and the value cannot round-trip;
* ``str`` is encoded as UTF-8;
* ``bytes``, ``bytearray`` and ``memoryview`` are encoded as raw bytes.

Any other value type raises :class:`TypeError`. Every encoded value carries a
one-byte type tag and an eight-byte big-endian length, so no two different
rows can share an encoding.

:func:`verify_parity` compares a source snapshot against a target snapshot
and returns a :class:`ParityReport`; :func:`render_report` turns it into a
Markdown summary suitable for a public repo or private repo pull request.
All functions are pure: they perform no I/O, never read the clock and never
mutate their input.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "EMPTY_CHECKSUM",
    "MATCH",
    "MISSING_IN_SOURCE",
    "MISSING_IN_TARGET",
    "ROW_COUNT_MISMATCH",
    "CHECKSUM_MISMATCH",
    "STATUSES",
    "SIGNATURE",
    "ParityReport",
    "TableFingerprint",
    "TableParity",
    "encode_row",
    "fingerprint_snapshot",
    "fingerprint_table",
    "render_report",
    "verify_parity",
]

MATCH = "match"
MISSING_IN_TARGET = "missing_in_target"
MISSING_IN_SOURCE = "missing_in_source"
ROW_COUNT_MISMATCH = "row_count_mismatch"
CHECKSUM_MISMATCH = "checksum_mismatch"

#: Every possible :attr:`TableParity.status` value.
STATUSES: tuple[str, ...] = (
    MATCH,
    MISSING_IN_TARGET,
    MISSING_IN_SOURCE,
    ROW_COUNT_MISMATCH,
    CHECKSUM_MISMATCH,
)

#: Checksum of a table with no rows (the all-zero seed digest).
EMPTY_CHECKSUM = "0" * 64
#: Sign-off line appended to rendered reports.
SIGNATURE = "The Ormas team"

_SEED = bytes(32)
_TAG_NULL = b"N"
_TAG_INT = b"I"
_TAG_FLOAT = b"F"
_TAG_TEXT = b"T"
_TAG_BLOB = b"B"


@dataclass(frozen=True)
class TableFingerprint:
    """Row count and rolling SHA-256 checksum of one table."""

    table: str
    row_count: int
    checksum: str


@dataclass(frozen=True)
class TableParity:
    """Comparison of one table between the source and target snapshots.

    ``source`` or ``target`` is ``None`` when the table is absent on that side.
    """

    table: str
    status: str
    source: TableFingerprint | None
    target: TableFingerprint | None

    @property
    def ok(self) -> bool:
        """``True`` when the table matches on both sides."""
        return self.status == MATCH


@dataclass(frozen=True)
class ParityReport:
    """Outcome of :func:`verify_parity`; ``tables`` is sorted by table name."""

    tables: tuple[TableParity, ...]

    @property
    def ok(self) -> bool:
        """``True`` when every table matches."""
        return all(entry.ok for entry in self.tables)

    @property
    def mismatches(self) -> tuple[TableParity, ...]:
        """Tables whose status is not :data:`MATCH`, in table-name order."""
        return tuple(entry for entry in self.tables if not entry.ok)


def _frame(tag: bytes, payload: bytes) -> bytes:
    return tag + len(payload).to_bytes(8, "big") + payload


def _encode_value(value: Any) -> bytes:
    if value is None:
        return _frame(_TAG_NULL, b"")
    if isinstance(value, bool):
        return _frame(_TAG_INT, b"1" if value else b"0")
    if isinstance(value, int):
        return _frame(_TAG_INT, str(value).encode("ascii"))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float {value!r} cannot round-trip between engines")
        return _frame(_TAG_FLOAT, (value + 0.0).hex().encode("ascii"))
    if isinstance(value, str):
        return _frame(_TAG_TEXT, value.encode("utf-8"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _frame(_TAG_BLOB, bytes(value))
    raise TypeError(f"unsupported column value type: {type(value).__name__}")


def encode_row(row: Sequence[Any]) -> bytes:
    """Return the canonical byte encoding of ``row``.

    Raises:
        TypeError: ``row`` is not a sequence (``str`` and bytes-like values are
            rejected too) or holds an unsupported value type.
        ValueError: ``row`` holds a non-finite float.
    """
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
        raise TypeError(f"row must be a sequence of column values, got {type(row).__name__}")
    parts = [len(row).to_bytes(8, "big")]
    parts.extend(_encode_value(value) for value in row)
    return b"".join(parts)


def _check_table_name(table: Any) -> str:
    if not isinstance(table, str):
        raise TypeError(f"table name must be a str, got {type(table).__name__}")
    if not table.strip():
        raise ValueError("table name must be a non-empty string")
    return table


def _check_snapshot(snapshot: Any) -> None:
    if not isinstance(snapshot, Mapping):
        raise TypeError(
            f"snapshot must be a mapping of table name to rows, got {type(snapshot).__name__}"
        )


def fingerprint_table(
    table: str, rows: Iterable[Sequence[Any]], *, order_sensitive: bool = False
) -> TableFingerprint:
    """Return the row count and rolling SHA-256 checksum of ``rows``.

    Raises:
        TypeError: ``table`` is not a str, ``rows`` is not iterable (or is a
            str / bytes-like value), or a row is invalid (see :func:`encode_row`).
        ValueError: ``table`` is blank, rows have differing column counts, or a
            row holds a non-finite float.
    """
    name = _check_table_name(table)
    if isinstance(rows, (str, bytes, bytearray)) or not isinstance(rows, Iterable):
        raise TypeError(f"rows of table {name!r} must be an iterable of rows")
    encoded: list[bytes] = []
    width: int | None = None
    for index, row in enumerate(rows):
        data = encode_row(row)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(
                f"table {name!r} row {index} has {len(row)} columns, expected {width}"
            )
        encoded.append(data)
    if not order_sensitive:
        encoded.sort()
    digest = _SEED
    for data in encoded:
        digest = hashlib.sha256(digest + data).digest()
    return TableFingerprint(table=name, row_count=len(encoded), checksum=digest.hex())


def fingerprint_snapshot(
    snapshot: Mapping[str, Iterable[Sequence[Any]]], *, order_sensitive: bool = False
) -> dict[str, TableFingerprint]:
    """Fingerprint every table of ``snapshot``, keyed and ordered by table name.

    Raises:
        TypeError: ``snapshot`` is not a mapping, or a table is invalid.
        ValueError: a table is invalid (see :func:`fingerprint_table`).
    """
    _check_snapshot(snapshot)
    for table in snapshot:
        _check_table_name(table)
    return {
        table: fingerprint_table(table, snapshot[table], order_sensitive=order_sensitive)
        for table in sorted(snapshot)
    }


def _compare(table: str, source: TableFingerprint | None, target: TableFingerprint | None) -> TableParity:
    if target is None:
        status = MISSING_IN_TARGET
    elif source is None:
        status = MISSING_IN_SOURCE
    elif source.row_count != target.row_count:
        status = ROW_COUNT_MISMATCH
    elif source.checksum != target.checksum:
        status = CHECKSUM_MISMATCH
    else:
        status = MATCH
    return TableParity(table=table, status=status, source=source, target=target)


def verify_parity(
    source: Mapping[str, Iterable[Sequence[Any]]],
    target: Mapping[str, Iterable[Sequence[Any]]],
    *,
    order_sensitive: bool = False,
    ignore_tables: Iterable[str] = (),
) -> ParityReport:
    """Compare a SQLite/Turso ``source`` snapshot with a PostgreSQL ``target``.

    Tables named in ``ignore_tables`` (for example engine bookkeeping such as
    ``sqlite_sequence``) are skipped on both sides without being validated.

    Raises:
        TypeError: a snapshot or table is invalid, or ``ignore_tables`` is a
            single str instead of an iterable of names.
        ValueError: a table is invalid (see :func:`fingerprint_table`).
    """
    if isinstance(ignore_tables, str):
        raise TypeError("ignore_tables must be an iterable of table names, not a str")
    ignored = {_check_table_name(table) for table in ignore_tables}
    _check_snapshot(source)
    _check_snapshot(target)
    source_prints = fingerprint_snapshot(
        {table: rows for table, rows in source.items() if table not in ignored},
        order_sensitive=order_sensitive,
    )
    target_prints = fingerprint_snapshot(
        {table: rows for table, rows in target.items() if table not in ignored},
        order_sensitive=order_sensitive,
    )
    tables = sorted(set(source_prints) | set(target_prints))
    return ParityReport(
        tables=tuple(
            _compare(table, source_prints.get(table), target_prints.get(table))
            for table in tables
        )
    )


def _cell(fingerprint: TableFingerprint | None, field: str) -> str:
    if fingerprint is None:
        return "-"
    if field == "rows":
        return str(fingerprint.row_count)
    return f"`{fingerprint.checksum[:12]}`"


def render_report(report: ParityReport, *, repo: str = "public repo") -> str:
    """Render ``report`` as a Markdown summary for a Graded storage review.

    ``repo`` names where the summary is posted and must be ``"public repo"``
    or ``"private repo"``. Checksums are shortened to their first 12 hex
    characters.

    Raises:
        ValueError: ``repo`` is not one of the supported values.
    """
    if repo not in ("public repo", "private repo"):
        raise ValueError(f"repo must be 'public repo' or 'private repo', got {repo!r}")
    verdict = "PASS" if report.ok else "FAIL"
    lines = [
        f"## Graded storage parity check ({repo}): {verdict}",
        "",
        f"{len(report.tables)} table(s) compared, {len(report.mismatches)} mismatch(es).",
        "",
        "| Table | Status | Source rows | Target rows | Source checksum | Target checksum |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for entry in report.tables:
        lines.append(
            f"| {entry.table} | {entry.status} "
            f"| {_cell(entry.source, 'rows')} | {_cell(entry.target, 'rows')} "
            f"| {_cell(entry.source, 'checksum')} | {_cell(entry.target, 'checksum')} |"
        )
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"
