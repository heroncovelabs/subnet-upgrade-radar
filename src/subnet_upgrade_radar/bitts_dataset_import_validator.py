"""Validate and normalize Bitts (SN114) dataset import fixtures (stdlib only).

A Bitts dataset import fixture is a list of row mappings. Each row describes
one subnet emission snapshot::

    {
        "subnet_id": 114,                        # required, non-negative int
        "validators": 64,                        # required, non-negative int
        "miners": 256,                           # required, non-negative int
        "emission_rate": 0.42,                   # required, number in [0, 1]
        "timestamp": "2026-12-18T12:00:00Z",     # required, ISO-8601 string
        "label": "sn114-baseline",               # optional, str (defaults to "")
    }

:func:`validate_import` checks rows one at a time and collects every problem
it finds as an :class:`ImportIssue` carrying the zero-based ``row_index``, the
offending ``field`` and one of four issue codes:

* ``missing_field`` -- a required field is absent or ``None``;
* ``wrong_type`` -- a value has the wrong Python type (``bool`` is never
  accepted as an ``int`` or float, a ``label`` that is neither ``str`` nor
  ``None`` is wrong, and a row that is not a mapping is reported once as
  ``wrong_type`` with the empty field name);
* ``out_of_range`` -- a correctly typed value falls outside its bounds: a
  negative ``subnet_id``, ``validators`` or ``miners``, an ``emission_rate``
  outside ``[0, 1]`` (non-finite floats included), or a timestamp with the
  right shape but an impossible calendar value, time of day or UTC offset;
* ``bad_timestamp`` -- a string timestamp that is not shaped like an ISO-8601
  date-time (``YYYY-MM-DDTHH:MM[:SS[.fff]][Z|±HH[:MM]]``; the separator is
  ``T`` or ``t``).

A field reports at most one issue, checked in the order above. Issues are
ordered by row index, then by field: the required fields in the order they
are listed above, then the optional ``label``. A row with no issues becomes a
:class:`DatasetRow`; rows with any issue are left out of ``valid_rows`` and
``normalized``.

:func:`normalize_rows` sorts rows by ``(subnet_id, timestamp)``,
deduplicates rows with an identical ``(subnet_id, timestamp)`` keeping the
last occurrence in input order, and fills a missing optional ``label`` with
``""``. Both functions are pure: they never read the clock, never mutate
their input and perform no I/O.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "BAD_TIMESTAMP",
    "CODES",
    "DEFAULT_LABEL",
    "ISSUE_CODES",
    "MISSING_FIELD",
    "OUT_OF_RANGE",
    "REQUIRED_FIELDS",
    "WRONG_TYPE",
    "DatasetRow",
    "ImportIssue",
    "ImportResult",
    "normalize_rows",
    "validate_import",
]

MISSING_FIELD = "missing_field"
WRONG_TYPE = "wrong_type"
OUT_OF_RANGE = "out_of_range"
BAD_TIMESTAMP = "bad_timestamp"

#: Every issue code, in the order a single field can be checked.
CODES: tuple[str, ...] = (MISSING_FIELD, WRONG_TYPE, OUT_OF_RANGE, BAD_TIMESTAMP)
#: Alias of :data:`CODES`, the four possible :attr:`ImportIssue.code` values.
ISSUE_CODES = CODES

#: Required fields, in the order they are validated within a row.
REQUIRED_FIELDS: tuple[str, ...] = (
    "subnet_id",
    "validators",
    "miners",
    "emission_rate",
    "timestamp",
)
#: Value given to an omitted optional ``label``.
DEFAULT_LABEL = ""

# ISO-8601 calendar date followed by a "T" or "t" time. The time needs at
# least hours and minutes and may carry seconds, a fraction, and a "Z" or
# "+HH[:MM]" / "-HH[:MM]" UTC offset that is only allowed when a full
# HH:MM[:SS] time of day precedes it.
_TIMESTAMP_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}"
    r"(?:(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}(?::?[0-9]{2})?)|:[0-9]{2}(?:\.[0-9]+)?)?"
)


@dataclass(frozen=True)
class DatasetRow:
    """One validated Bitts (SN114) dataset row.

    Attributes:
        subnet_id: Netuid of the subnet; non-negative int.
        validators: Number of validators; non-negative int.
        miners: Number of miners; non-negative int.
        emission_rate: Emission share; number in ``[0, 1]``.
        timestamp: ISO-8601 timestamp string (timezone optional).
        label: Optional fixture label; an omitted label becomes ``""``.
    """

    subnet_id: int
    validators: int
    miners: int
    emission_rate: float
    timestamp: str
    label: str = DEFAULT_LABEL


@dataclass(frozen=True)
class ImportIssue:
    """One validation problem on ``field`` of the row at ``row_index``.

    ``row_index`` is the zero-based position of the row in the input fixture.
    For a row that is not a mapping at all, ``field`` is ``""``.
    """

    code: str
    row_index: int
    field: str


@dataclass(frozen=True)
class ImportResult:
    """Outcome of validating a dataset import fixture.

    Attributes:
        valid_rows: Rows without issues, in input order.
        issues: Every problem found, ordered by row index then by field.
        normalized: :func:`normalize_rows` applied to ``valid_rows``.
    """

    valid_rows: list[DatasetRow]
    issues: list[ImportIssue]
    normalized: list[DatasetRow]

    @property
    def ok(self) -> bool:
        """``True`` when the fixture produced no issues."""
        return not self.issues


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_timestamp(value: str) -> datetime | None:
    """Return the parsed timestamp, or ``None`` when ``value`` is not ISO-8601."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _timestamp_sort_key(value: str) -> tuple[int, datetime, str]:
    """Order timestamps chronologically, then by text.

    Naive timestamps are treated as UTC and aware ones are converted to UTC,
    so the same moment written with different offsets compares equal and the
    raw text decides. Unparseable values (possible only on hand-built rows)
    sort last.
    """
    parsed = _parse_timestamp(value)
    if parsed is None:
        return (1, datetime.max.replace(tzinfo=timezone.utc), value)
    if parsed.tzinfo is None:
        return (0, parsed.replace(tzinfo=timezone.utc), value)
    return (0, parsed.astimezone(timezone.utc), value)


def _check_int_field(row_index: int, field: str, value: Any) -> ImportIssue | None:
    if not _is_int(value):
        return ImportIssue(WRONG_TYPE, row_index, field)
    if value < 0:
        return ImportIssue(OUT_OF_RANGE, row_index, field)
    return None


def _check_emission_rate(row_index: int, value: Any) -> ImportIssue | None:
    if not _is_number(value):
        return ImportIssue(WRONG_TYPE, row_index, "emission_rate")
    if isinstance(value, float) and not math.isfinite(value):
        return ImportIssue(OUT_OF_RANGE, row_index, "emission_rate")
    # Compared as an exact number: huge ints overflow float conversion but are
    # simply outside [0, 1].
    if value < 0 or value > 1:
        return ImportIssue(OUT_OF_RANGE, row_index, "emission_rate")
    return None


def _check_timestamp(row_index: int, value: Any) -> ImportIssue | None:
    if not isinstance(value, str):
        return ImportIssue(WRONG_TYPE, row_index, "timestamp")
    if not _TIMESTAMP_RE.fullmatch(value):
        return ImportIssue(BAD_TIMESTAMP, row_index, "timestamp")
    parsed = _parse_timestamp(value)
    if parsed is None:
        # The shape is right; the calendar value or UTC offset is not.
        return ImportIssue(OUT_OF_RANGE, row_index, "timestamp")
    return None


def _check_required_field(row_index: int, field: str, value: Any) -> ImportIssue | None:
    if field == "emission_rate":
        return _check_emission_rate(row_index, value)
    if field == "timestamp":
        return _check_timestamp(row_index, value)
    return _check_int_field(row_index, field, value)


def _check_label(row_index: int, value: Any) -> ImportIssue | None:
    if value is None or isinstance(value, str):
        return None
    return ImportIssue(WRONG_TYPE, row_index, "label")


def _check_row(row_index: int, raw: Any) -> tuple[DatasetRow | None, list[ImportIssue]]:
    """Validate one row; return ``(dataset_row_or_none, issues)``."""
    if not isinstance(raw, Mapping):
        return None, [ImportIssue(WRONG_TYPE, row_index, "")]

    issues: list[ImportIssue] = []
    for field in REQUIRED_FIELDS:
        value = raw.get(field)
        if value is None:
            issues.append(ImportIssue(MISSING_FIELD, row_index, field))
            continue
        issue = _check_required_field(row_index, field, value)
        if issue is not None:
            issues.append(issue)

    label = raw.get("label")
    label_issue = _check_label(row_index, label)
    if label_issue is not None:
        issues.append(label_issue)

    if issues:
        return None, issues

    row = DatasetRow(
        subnet_id=raw["subnet_id"],
        validators=raw["validators"],
        miners=raw["miners"],
        emission_rate=raw["emission_rate"],
        timestamp=raw["timestamp"],
        label="" if label is None else label,
    )
    return row, []


def _coerce_row(raw: Any) -> DatasetRow:
    """Turn one :func:`normalize_rows` input into a :class:`DatasetRow`."""
    if isinstance(raw, DatasetRow):
        return raw
    if isinstance(raw, Mapping):
        row, issues = _check_row(0, raw)
        if issues:
            first = issues[0]
            raise ValueError(
                f"cannot normalize row: {first.code} on field {first.field!r}"
            )
        assert row is not None
        return row
    raise TypeError(
        f"rows must contain DatasetRow objects or row mappings, got {type(raw).__name__}"
    )


def _materialize_rows(rows: Any) -> list[Any]:
    """Return ``rows`` as a list, rejecting values that are not row iterables."""
    if isinstance(rows, (str, bytes, bytearray, Mapping)) or not isinstance(rows, Iterable):
        raise TypeError(
            f"rows must be an iterable of row mappings, got {type(rows).__name__}"
        )
    return list(rows)


def validate_import(rows: Iterable[Any]) -> ImportResult:
    """Validate a Bitts (SN114) dataset import fixture.

    ``rows`` is an iterable of row mappings; it is consumed once, in order.
    Required fields, in the order they are checked within each row:

    * ``subnet_id``, ``validators`` and ``miners``: non-negative ``int``
      (``bool`` is rejected as ``wrong_type``);
    * ``emission_rate``: finite ``int`` or ``float`` in ``[0, 1]``;
    * ``timestamp``: valid ISO-8601 ``str``.

    The optional ``label`` must be a ``str`` (or ``None``/omitted, which both
    become ``""``); any other type is reported as ``wrong_type`` on ``label``
    after the required fields. A value of ``None`` or an absent key counts as
    ``missing_field``. A row that is not a mapping is reported once as
    ``wrong_type`` with the empty field name. Valid rows are returned as
    :class:`DatasetRow` objects in input order, alongside every issue (ordered
    by row index then field) and the normalized copy of the valid rows.

    Raises:
        TypeError: If ``rows`` is not an iterable of rows (strings, bytes,
            mappings and non-iterables are rejected).
    """
    materialized = _materialize_rows(rows)
    valid_rows: list[DatasetRow] = []
    issues: list[ImportIssue] = []
    for row_index, raw in enumerate(materialized):
        row, row_issues = _check_row(row_index, raw)
        if row is not None:
            valid_rows.append(row)
        issues.extend(row_issues)
    return ImportResult(
        valid_rows=valid_rows,
        issues=issues,
        normalized=normalize_rows(valid_rows),
    )


def normalize_rows(rows: Iterable[Any]) -> list[DatasetRow]:
    """Sort rows by ``(subnet_id, timestamp)`` and deduplicate by that pair.

    ``rows`` may mix :class:`DatasetRow` objects with row mappings shaped as
    in :func:`validate_import`; a mapping is checked against the same rules
    and a failing one raises ``ValueError``. Every row gets the optional
    ``label`` defaulted to ``""`` when it is missing (mapping key absent or
    ``None``, or ``DatasetRow.label is None``).

    Rows with identical ``(subnet_id, timestamp)`` are collapsed to a single
    row: the last one in input order wins, even when its other fields differ.
    The survivors are ordered by ``subnet_id`` ascending, then by timestamp
    chronologically (naive timestamps are treated as UTC, offsets are
    converted to UTC, and the raw text breaks ties). The input is not mutated.

    Raises:
        TypeError: If ``rows`` is not an iterable of rows.
        ValueError: If a row mapping fails :func:`validate_import` checks.
    """
    materialized = _materialize_rows(rows)
    by_key: dict[tuple[int, str], DatasetRow] = {}
    for raw in materialized:
        row = _coerce_row(raw)
        key = (row.subnet_id, row.timestamp)
        # Re-insert so the newest occurrence of a key also comes last among
        # survivors should two distinct keys ever compare as equal.
        by_key.pop(key, None)
        if row.label is None:
            row = replace(row, label=DEFAULT_LABEL)
        by_key[key] = row

    return sorted(
        by_key.values(),
        key=lambda row: (row.subnet_id, _timestamp_sort_key(row.timestamp)),
    )
