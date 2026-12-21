"""Estimate reclaimable payload-blob bytes per retention window (stdlib only).

The radar archives a payload blob for every job row it tracks.  Once a row
reaches a *terminal* status its blob is only kept for auditing and may be
pruned after a retention window; rows in an *active* status still need their
blob and are never pruned, whatever their age.

Each :class:`BlobRow` names its status, the size of its payload blob in bytes
and, for terminal rows, the Unix timestamp (integer seconds) at which it
finished.  :func:`estimate_blob_pruning` reports, for every retention window
in days (:data:`DEFAULT_WINDOWS_DAYS` is 7, 14 and 30), how many terminal rows
and bytes are reclaimable.  A terminal row is reclaimable under a window of
``d`` days when it finished at least ``d * 86400`` seconds before ``now``
(the boundary is inclusive).

The estimate is a pure function of its inputs: no clock is read, the input is
never mutated and windows are always reported in ascending order.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ACTIVE_STATUSES",
    "DEFAULT_WINDOWS_DAYS",
    "SECONDS_PER_DAY",
    "TERMINAL_STATUSES",
    "BlobRow",
    "PruningEstimate",
    "WindowEstimate",
    "estimate_blob_pruning",
]

SECONDS_PER_DAY = 86_400

DEFAULT_WINDOWS_DAYS: tuple[int, ...] = (7, 14, 30)
"""Retention windows, in days, reported when none are given."""

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "expired"})
"""Statuses whose payload blob may be pruned once the retention window passes."""

ACTIVE_STATUSES = frozenset({"pending", "queued", "running"})
"""Statuses whose payload blob is always preserved."""


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class BlobRow:
    """One archived job row and the size of its payload blob.

    Attributes:
        row_id: Non-empty identifier, unique within one estimate.
        status: One of :data:`TERMINAL_STATUSES` or :data:`ACTIVE_STATUSES`.
        payload_bytes: Size of the row's payload blob (non-negative int).
        finished_at: Unix timestamp in seconds at which a terminal row
            finished; required for terminal rows and ``None`` for active rows.
    """

    row_id: str
    status: str
    payload_bytes: int
    finished_at: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.row_id, str):
            raise TypeError(f"row_id must be a str, got {type(self.row_id).__name__}")
        if not self.row_id.strip():
            raise ValueError("row_id must be a non-empty string")
        if not isinstance(self.status, str):
            raise TypeError(f"status must be a str, got {type(self.status).__name__}")
        if self.status not in TERMINAL_STATUSES | ACTIVE_STATUSES:
            raise ValueError(f"row {self.row_id!r} has unknown status {self.status!r}")
        _non_negative_int(self.payload_bytes, "payload_bytes")
        if self.is_terminal:
            if self.finished_at is None:
                raise ValueError(f"terminal row {self.row_id!r} requires finished_at")
            _non_negative_int(self.finished_at, "finished_at")
        elif self.finished_at is not None:
            raise ValueError(f"active row {self.row_id!r} must not have finished_at")

    @property
    def is_terminal(self) -> bool:
        """``True`` when the row's status is terminal."""
        return self.status in TERMINAL_STATUSES

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> BlobRow:
        """Build a row from a mapping with the same keys as the attributes."""
        if not isinstance(data, Mapping):
            raise TypeError(f"row must be a mapping, got {type(data).__name__}")
        missing = [key for key in ("row_id", "status", "payload_bytes") if key not in data]
        if missing:
            raise ValueError(f"row is missing key(s): {', '.join(missing)}")
        return cls(
            row_id=data["row_id"],
            status=data["status"],
            payload_bytes=data["payload_bytes"],
            finished_at=data.get("finished_at"),
        )


@dataclass(frozen=True)
class WindowEstimate:
    """Reclaimable rows and bytes for one retention window.

    Attributes:
        window_days: Retention window in days.
        prunable_rows: Terminal rows older than the window.
        reclaimable_bytes: Total payload bytes of ``prunable_rows``.
        retained_terminal_rows: Terminal rows still inside the window.
        retained_terminal_bytes: Total payload bytes of those rows.
    """

    window_days: int
    prunable_rows: int
    reclaimable_bytes: int
    retained_terminal_rows: int
    retained_terminal_bytes: int


@dataclass(frozen=True)
class PruningEstimate:
    """Pruning estimate for a set of rows at one point in time.

    Attributes:
        now: Unix timestamp in seconds the estimate was computed for.
        active_rows: Rows in an active status (never pruned).
        active_bytes: Total payload bytes of active rows.
        terminal_rows: Rows in a terminal status.
        terminal_bytes: Total payload bytes of terminal rows.
        windows: One :class:`WindowEstimate` per window, ascending by days.
    """

    now: int
    active_rows: int
    active_bytes: int
    terminal_rows: int
    terminal_bytes: int
    windows: tuple[WindowEstimate, ...]

    @property
    def total_bytes(self) -> int:
        """Total payload bytes across all rows."""
        return self.active_bytes + self.terminal_bytes

    def for_window(self, window_days: int) -> WindowEstimate:
        """Return the estimate for ``window_days``; ``KeyError`` if absent."""
        for window in self.windows:
            if window.window_days == window_days:
                return window
        raise KeyError(window_days)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view with a stable key order."""
        return {
            "now": self.now,
            "active_rows": self.active_rows,
            "active_bytes": self.active_bytes,
            "terminal_rows": self.terminal_rows,
            "terminal_bytes": self.terminal_bytes,
            "total_bytes": self.total_bytes,
            "windows": [
                {
                    "window_days": window.window_days,
                    "prunable_rows": window.prunable_rows,
                    "reclaimable_bytes": window.reclaimable_bytes,
                    "retained_terminal_rows": window.retained_terminal_rows,
                    "retained_terminal_bytes": window.retained_terminal_bytes,
                }
                for window in self.windows
            ],
        }


def _normalize_windows(windows_days: Iterable[int]) -> tuple[int, ...]:
    if isinstance(windows_days, (str, bytes, Mapping)):
        raise TypeError("windows_days must be an iterable of ints")
    windows = list(windows_days)
    if not windows:
        raise ValueError("windows_days must not be empty")
    for days in windows:
        if isinstance(days, bool) or not isinstance(days, int):
            raise TypeError(f"window days must be an int, got {type(days).__name__}")
        if days <= 0:
            raise ValueError(f"window days must be > 0, got {days}")
    if len(set(windows)) != len(windows):
        raise ValueError("windows_days must not contain duplicates")
    return tuple(sorted(windows))


def _normalize_rows(rows: Iterable[BlobRow | Mapping[str, Any]], now: int) -> list[BlobRow]:
    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows must be an iterable of BlobRow records or mappings")
    result: list[BlobRow] = []
    seen: set[str] = set()
    for index, item in enumerate(rows):
        if isinstance(item, BlobRow):
            row = item
        elif isinstance(item, Mapping):
            row = BlobRow.from_mapping(item)
        else:
            raise TypeError(
                f"rows[{index}] must be a BlobRow or mapping, got {type(item).__name__}"
            )
        if row.row_id in seen:
            raise ValueError(f"duplicate row_id {row.row_id!r}")
        seen.add(row.row_id)
        if row.finished_at is not None and row.finished_at > now:
            raise ValueError(f"row {row.row_id!r} finished after now ({row.finished_at} > {now})")
        result.append(row)
    return result


def estimate_blob_pruning(
    rows: Iterable[BlobRow | Mapping[str, Any]],
    *,
    now: int,
    windows_days: Iterable[int] = DEFAULT_WINDOWS_DAYS,
) -> PruningEstimate:
    """Estimate reclaimable payload bytes for each retention window.

    Args:
        rows: :class:`BlobRow` records or mappings accepted by
            :meth:`BlobRow.from_mapping`.  Active rows are always preserved.
        now: Unix timestamp in seconds to measure row age against.
        windows_days: Positive, distinct retention windows in days.

    Raises:
        TypeError: for badly typed rows, fields, ``now`` or windows.
        ValueError: for unknown statuses, negative sizes or timestamps,
            duplicate row ids, rows finished after ``now``, or empty,
            non-positive or duplicate windows.
    """
    _non_negative_int(now, "now")
    windows = _normalize_windows(windows_days)
    parsed = _normalize_rows(rows, now)

    terminal = [row for row in parsed if row.is_terminal]
    active = [row for row in parsed if not row.is_terminal]
    terminal_bytes = sum(row.payload_bytes for row in terminal)

    estimates = []
    for days in windows:
        cutoff = now - days * SECONDS_PER_DAY
        # Terminal rows always carry finished_at; the None check narrows the type.
        prunable = [
            row
            for row in terminal
            if row.finished_at is not None and row.finished_at <= cutoff
        ]
        reclaimable = sum(row.payload_bytes for row in prunable)
        estimates.append(
            WindowEstimate(
                window_days=days,
                prunable_rows=len(prunable),
                reclaimable_bytes=reclaimable,
                retained_terminal_rows=len(terminal) - len(prunable),
                retained_terminal_bytes=terminal_bytes - reclaimable,
            )
        )

    return PruningEstimate(
        now=now,
        active_rows=len(active),
        active_bytes=sum(row.payload_bytes for row in active),
        terminal_rows=len(terminal),
        terminal_bytes=terminal_bytes,
        windows=tuple(estimates),
    )
