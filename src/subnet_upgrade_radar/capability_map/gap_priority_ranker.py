"""Rank open ecosystem structural gaps on the Bittensor capability stack.

Each gap sits on one layer of the 8-layer stack (``GAP_LAYERS``) and carries:

* ``demand_weight`` -- buyer demand for closing the gap, in ``[0, 1]``;
* ``readiness`` -- verification readiness (how testable a fix is), in ``[0, 1]``;
* ``depends_on`` -- ids of other open gaps that must close first.

A gap's *fan-out* is the number of other gaps that depend on it, directly or
transitively; closing it unblocks all of them. The priority score is::

    0.5 * demand_weight + 0.3 * fan_out / (n - 1) + 0.2 * readiness

rounded to four decimals (the fan-out term is 0 when there is a single gap).

The roadmap is a dependency-respecting order: a gap is only placed after every
gap it depends on, and among the gaps that are unblocked at each step the
highest score wins, with ties broken by fan-out, layer rank and id. The result
never depends on input ordering.

Gap records carry no owner or contributor fields, and titles mentioning an
``@handle`` are rejected, so roadmaps stay free of personal names.
"""
from __future__ import annotations

import heapq
import re
from collections.abc import Iterable
from dataclasses import dataclass

GAP_LAYERS: tuple[str, ...] = (
    "compute",
    "inference",
    "memory-data",
    "verification",
    "orchestration",
    "developer-ux",
    "security-custody",
    "settlement",
)
_LAYER_RANK = {layer: rank for rank, layer in enumerate(GAP_LAYERS, start=1)}

DEMAND_WEIGHT = 0.5
FAN_OUT_WEIGHT = 0.3
READINESS_WEIGHT = 0.2

_ID_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_HANDLE_RE = re.compile(r"(?<![\w.])@\w+")


@dataclass(frozen=True)
class GapItem:
    """One open structural gap on the capability stack."""

    id: str
    layer: str
    title: str
    demand_weight: float
    readiness: float
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class RankedGap:
    """A gap with its roadmap position and the inputs behind its score."""

    rank: int
    gap: GapItem
    fan_out: int
    score: float


def _require_unit(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{what} must be between 0 and 1")
    return float(value)


def _validate(gap: object) -> None:
    if not isinstance(gap, GapItem):
        raise ValueError("gap must be a GapItem")
    if not isinstance(gap.id, str) or not _ID_RE.match(gap.id):
        raise ValueError(f"gap id {gap.id!r} must be a lowercase slug")
    if gap.layer not in _LAYER_RANK:
        raise ValueError(f"gap {gap.id!r}: unknown layer {gap.layer!r}")
    if not isinstance(gap.title, str) or not gap.title.strip():
        raise ValueError(f"gap {gap.id!r}: title must be a non-empty string")
    if _HANDLE_RE.search(gap.title):
        raise ValueError(f"gap {gap.id!r}: title must not mention personal handles")
    _require_unit(gap.demand_weight, f"gap {gap.id!r}: demand_weight")
    _require_unit(gap.readiness, f"gap {gap.id!r}: readiness")
    if not isinstance(gap.depends_on, tuple):
        raise ValueError(f"gap {gap.id!r}: depends_on must be a tuple")
    if gap.id in gap.depends_on:
        raise ValueError(f"gap {gap.id!r} cannot depend on itself")


def _fan_out(gap_id: str, dependents: dict[str, set[str]]) -> int:
    seen: set[str] = set()
    stack = [gap_id]
    while stack:
        for child in dependents[stack.pop()]:
            if child not in seen:
                seen.add(child)
                stack.append(child)
    seen.discard(gap_id)
    return len(seen)


def rank_capability_gaps(gaps: Iterable[GapItem]) -> tuple[RankedGap, ...]:
    """Return a deterministic, dependency-respecting roadmap of ``gaps``.

    Raises ``ValueError`` for malformed gaps, duplicate ids, dependencies on
    unknown gaps and dependency cycles.
    """
    by_id: dict[str, GapItem] = {}
    for gap in gaps:
        _validate(gap)
        if gap.id in by_id:
            raise ValueError(f"duplicate gap id {gap.id!r}")
        by_id[gap.id] = gap

    dependents: dict[str, set[str]] = {gap_id: set() for gap_id in by_id}
    for gap in by_id.values():
        for dep in gap.depends_on:
            if dep not in by_id:
                raise ValueError(f"gap {gap.id!r} depends on unknown gap {dep!r}")
            dependents[dep].add(gap.id)

    span = max(len(by_id) - 1, 1)
    fan_outs = {gap_id: _fan_out(gap_id, dependents) for gap_id in by_id}
    scores = {
        gap_id: round(
            DEMAND_WEIGHT * gap.demand_weight
            + FAN_OUT_WEIGHT * fan_outs[gap_id] / span
            + READINESS_WEIGHT * gap.readiness,
            4,
        )
        for gap_id, gap in by_id.items()
    }

    def _key(gap_id: str) -> tuple[float, int, int, str]:
        return (-scores[gap_id], -fan_outs[gap_id], _LAYER_RANK[by_id[gap_id].layer], gap_id)

    pending = {gap_id: len(set(gap.depends_on)) for gap_id, gap in by_id.items()}
    ready = [_key(gap_id) for gap_id, count in pending.items() if count == 0]
    heapq.heapify(ready)
    ranked: list[RankedGap] = []
    while ready:
        gap_id = heapq.heappop(ready)[-1]
        ranked.append(RankedGap(len(ranked) + 1, by_id[gap_id], fan_outs[gap_id], scores[gap_id]))
        for child in dependents[gap_id]:
            pending[child] -= 1
            if pending[child] == 0:
                heapq.heappush(ready, _key(child))

    if len(ranked) != len(by_id):
        stuck = sorted(gap_id for gap_id, count in pending.items() if count > 0)
        raise ValueError(f"dependency cycle among gaps: {', '.join(stuck)}")
    return tuple(ranked)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def render_gap_priority_markdown(ranked: Iterable[RankedGap]) -> str:
    """Render a ranked roadmap as a Markdown table ending with a newline."""
    lines = ["# Capability Gap Priority Roadmap", ""]
    rows = list(ranked)
    if not rows:
        lines.append("_No open gaps._")
        return "\n".join(lines) + "\n"
    lines.append("| Rank | Gap | Layer | Score | Demand | Unblocks | Readiness | Depends on |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        gap = row.gap
        depends = ", ".join(f"`{dep}`" for dep in sorted(gap.depends_on)) or "-"
        lines.append(
            f"| {row.rank} | `{gap.id}` {_cell(gap.title)} | {gap.layer} | {row.score:.4f} "
            f"| {gap.demand_weight:.2f} | {row.fan_out} | {gap.readiness:.2f} | {depends} |"
        )
    return "\n".join(lines) + "\n"
