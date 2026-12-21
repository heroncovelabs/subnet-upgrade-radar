"""Check systemd timer cadence across ops hosts (stdlib only).

Each run is a mapping with ``host`` (str), ``unit`` (str), ``start`` (finite
number of seconds, ``bool`` rejected) and optional ``end`` (>= ``start``).
Runs are grouped per ``(host, unit)`` and ordered by ``start``.  For a timer
with expected ``interval_s`` the checker reports, per consecutive pair:

* ``skipped`` -- the gap holds one or more whole missing ticks
  (``round(gap / interval_s) - 1`` of them, when the gap is at least
  ``skip_factor * interval_s``);
* ``overlap`` -- the earlier run ended after the next one started;
* ``slow`` -- the gap exceeds ``interval_s`` by more than ``drift_tolerance_s``
  but is not a skip.

Output is deterministic and sorted by host, unit, start.  Graded status is
``"ok"`` when no finding exists, else ``"fail"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

KINDS = ("skipped", "overlap", "slow")
DEFAULT_SKIP_FACTOR = 1.5


@dataclass(frozen=True)
class Run:
    host: str
    unit: str
    start: float
    end: float | None = None


@dataclass(frozen=True)
class Finding:
    host: str
    unit: str
    kind: str
    at: float
    detail: str
    missed_ticks: int = 0
    drift_s: float = 0.0


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _fmt(value: float) -> str:
    """Format seconds exactly, without exponent or precision loss."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def parse_runs(runs: Iterable[Mapping[str, Any]]) -> list[Run]:
    """Validate raw run mappings and return them sorted deterministically."""
    out: list[Run] = []
    for i, raw in enumerate(runs):
        if not isinstance(raw, Mapping):
            raise ValueError(f"run {i} must be a mapping")
        start = _number(raw.get("start"), f"run {i} start")
        end = raw.get("end")
        end_v = None if end is None else _number(end, f"run {i} end")
        if end_v is not None and end_v < start:
            raise ValueError(f"run {i} end precedes start")
        out.append(Run(_text(raw.get("host"), f"run {i} host"),
                       _text(raw.get("unit"), f"run {i} unit"), start, end_v))
    out.sort(key=lambda r: (r.host, r.unit, r.start, -1 if r.end is None else r.end))
    return out


def check_cadence(
    runs: Iterable[Mapping[str, Any]],
    interval_s: float,
    *,
    skip_factor: float = DEFAULT_SKIP_FACTOR,
    drift_tolerance_s: float = 0.0,
) -> list[Finding]:
    """Return findings for skipped ticks, overlaps and slow-tick drift."""
    interval = _number(interval_s, "interval_s")
    if interval <= 0:
        raise ValueError("interval_s must be positive")
    factor = _number(skip_factor, "skip_factor")
    if factor <= 1:
        raise ValueError("skip_factor must be greater than 1")
    tol = _number(drift_tolerance_s, "drift_tolerance_s")
    if tol < 0:
        raise ValueError("drift_tolerance_s must be non-negative")

    findings: list[Finding] = []
    prev: Run | None = None
    for run in parse_runs(runs):
        if prev is not None and (prev.host, prev.unit) == (run.host, run.unit):
            gap = run.start - prev.start
            if prev.end is not None and prev.end > run.start:
                findings.append(Finding(
                    run.host, run.unit, "overlap", run.start,
                    f"previous run overlaps next start by {_fmt(prev.end - run.start)}s"))
            if gap >= factor * interval:
                missed = max(1, round(gap / interval) - 1)
                findings.append(Finding(
                    run.host, run.unit, "skipped", run.start,
                    f"{missed} tick(s) skipped over a {_fmt(gap)}s gap",
                    missed_ticks=missed))
            elif gap - interval > tol:
                findings.append(Finding(
                    run.host, run.unit, "slow", run.start,
                    f"tick arrived {_fmt(gap - interval)}s late",
                    drift_s=gap - interval))
        prev = run
    return findings


def summarize(findings: Iterable[Finding]) -> dict[str, Any]:
    """Summarise findings per kind and host with a Graded status."""
    items = list(findings)
    counts = {k: 0 for k in KINDS}
    hosts: dict[str, int] = {}
    for f in items:
        counts[f.kind] += 1
        hosts[f.host] = hosts.get(f.host, 0) + 1
    return {
        "status": "fail" if items else "ok",
        "counts": counts,
        "hosts": dict(sorted(hosts.items())),
        "total": len(items),
    }


def render_markdown(findings: Iterable[Finding]) -> str:
    """Render a Markdown report signed by The Ormas team."""
    items = list(findings)
    summary = summarize(items)
    lines = ["# Timer cadence report", "", f"Graded status: {summary['status']}", ""]
    if items:
        lines += ["| Host | Unit | Kind | At | Detail |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {f.host} | {f.unit} | {f.kind} | {_fmt(f.at)} | {f.detail} |"
                  for f in items]
    else:
        lines.append("No cadence findings.")
    lines += ["", "The Ormas team"]
    return "\n".join(lines) + "\n"
