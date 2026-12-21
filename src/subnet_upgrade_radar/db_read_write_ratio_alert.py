"""SQLite/Turso read-to-write ratio anomaly detector (stdlib only).

Input is an iterable of query statistics samples, each a mapping with:

* ``fingerprint`` -- non-empty ``str`` identifying the normalized query;
* ``rows_read`` -- non-negative ``int`` (``bool`` rejected);
* ``rows_written`` -- non-negative ``int`` (default ``0``);
* ``calls`` -- optional positive ``int`` execution count (default ``1``).

Samples are aggregated per fingerprint. The ratio is
``rows_read / max(rows_written, 1)``. A fingerprint is flagged when its ratio
reaches ``ratio_threshold`` and it read at least ``min_rows_read`` rows. Flagged
fingerprints are ranked by rows read (descending, fingerprint as tie-break) and
truncated to ``top_n`` so they can be triaged first for query-plan review.
Output is deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

DEFAULT_RATIO_THRESHOLD = 100.0
DEFAULT_MIN_ROWS_READ = 1000
DEFAULT_TOP_N = 5

SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"
CRITICAL_MULTIPLIER = 10.0


@dataclass(frozen=True)
class FingerprintStat:
    fingerprint: str
    rows_read: int
    rows_written: int
    calls: int
    ratio: float
    flagged: bool
    severity: str  # "ok", "warning" or "critical"


@dataclass(frozen=True)
class RatioReport:
    top: tuple
    flagged_count: int
    total_fingerprints: int
    total_rows_read: int
    total_rows_written: int
    overall_ratio: float


def _int_field(sample: Mapping[str, Any], key: str, default: int, minimum: int) -> int:
    value = sample.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value}")
    return value


def compute_ratio(rows_read: int, rows_written: int) -> float:
    """Read-to-write ratio; a zero write count is treated as one."""
    return rows_read / max(rows_written, 1)


def aggregate(samples: Iterable[Mapping[str, Any]]) -> dict:
    """Sum samples per fingerprint into ``{fp: [read, written, calls]}``."""
    totals: dict = {}
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise ValueError("each sample must be a mapping")
        fp = sample.get("fingerprint")
        if not isinstance(fp, str) or not fp.strip():
            raise ValueError("fingerprint must be a non-empty string")
        if "rows_read" not in sample:
            raise ValueError("rows_read is required")
        read = _int_field(sample, "rows_read", 0, 0)
        written = _int_field(sample, "rows_written", 0, 0)
        calls = _int_field(sample, "calls", 1, 1)
        acc = totals.setdefault(fp, [0, 0, 0])
        acc[0] += read
        acc[1] += written
        acc[2] += calls
    return totals


def detect(
    samples: Iterable[Mapping[str, Any]],
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_rows_read: int = DEFAULT_MIN_ROWS_READ,
    top_n: int = DEFAULT_TOP_N,
) -> RatioReport:
    if isinstance(ratio_threshold, bool) or not isinstance(ratio_threshold, (int, float)) or ratio_threshold <= 0:
        raise ValueError("ratio_threshold must be a positive number")
    if isinstance(min_rows_read, bool) or not isinstance(min_rows_read, int) or min_rows_read < 0:
        raise ValueError("min_rows_read must be a non-negative int")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive int")

    totals = aggregate(samples)
    stats = []
    for fp, (read, written, calls) in totals.items():
        ratio = compute_ratio(read, written)
        flagged = ratio >= ratio_threshold and read >= min_rows_read
        if not flagged:
            severity = "ok"
        elif ratio >= ratio_threshold * CRITICAL_MULTIPLIER:
            severity = SEVERITY_CRITICAL
        else:
            severity = SEVERITY_WARNING
        stats.append(FingerprintStat(fp, read, written, calls, ratio, flagged, severity))

    flagged_stats = sorted((s for s in stats if s.flagged), key=lambda s: (-s.rows_read, s.fingerprint))
    total_read = sum(s.rows_read for s in stats)
    total_written = sum(s.rows_written for s in stats)
    return RatioReport(
        top=tuple(flagged_stats[:top_n]),
        flagged_count=len(flagged_stats),
        total_fingerprints=len(stats),
        total_rows_read=total_read,
        total_rows_written=total_written,
        overall_ratio=compute_ratio(total_read, total_written),
    )


def render_report(report: RatioReport) -> str:
    """Plain-text triage summary."""
    lines = [
        f"Read/write ratio alert: {report.flagged_count} of "
        f"{report.total_fingerprints} fingerprints flagged "
        f"(overall ratio {report.overall_ratio:.2f})"
    ]
    for rank, s in enumerate(report.top, 1):
        lines.append(
            f"{rank}. [{s.severity}] {s.fingerprint} read={s.rows_read} "
            f"written={s.rows_written} calls={s.calls} ratio={s.ratio:.2f}"
        )
    return "\n".join(lines)
