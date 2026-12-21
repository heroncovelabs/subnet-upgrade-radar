"""External miner ramp scorecard for Graded jobs (stdlib only).

Each Graded attempt is a mapping with:

* ``slot_id`` (required): neutral slot identifier matching ``slot-<digits>``
  (for example ``slot-07``); personal names or handles are rejected.
* ``status`` (required): ``"accepted"`` or ``"rejected"``.
* ``wall_time_s`` (required): finite, non-negative wall time in seconds.

:func:`build_ramp_scorecard` groups attempts by slot and reports the accepted
count, rejection rate, median wall time and whether the slot is ready for a cap
raise under :class:`RampThresholds`. Only the allow-listed fields above are
read, so the output carries public repo summary data and no private repo
internals.
:func:`render_ramp_scorecard_md` produces a Markdown table ordered by slot ID
and signed by :data:`SIGNATURE`; it never reads the clock, so repeated renders
are byte-identical.
"""
from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SIGNATURE",
    "STATUSES",
    "RampThresholds",
    "SlotScorecard",
    "build_ramp_scorecard",
    "render_ramp_scorecard_md",
]

SIGNATURE = "The Ormas team"
STATUSES = ("accepted", "rejected")
_SLOT_ID_RE = re.compile(r"slot-[0-9]+")


@dataclass(frozen=True)
class RampThresholds:
    """Gates a slot must clear before its Graded job cap may be raised."""

    min_accepted: int = 5
    max_rejection_rate: float = 0.2
    max_median_wall_time_s: float = 1800.0

    def __post_init__(self) -> None:
        if isinstance(self.min_accepted, bool) or not isinstance(self.min_accepted, int):
            raise TypeError("min_accepted must be an int")
        if self.min_accepted < 1:
            raise ValueError("min_accepted must be at least 1")
        rate = _require_number(self.max_rejection_rate, "max_rejection_rate")
        if not 0.0 <= rate <= 1.0:
            raise ValueError("max_rejection_rate must be within [0, 1]")
        wall = _require_number(self.max_median_wall_time_s, "max_median_wall_time_s")
        if wall <= 0:
            raise ValueError("max_median_wall_time_s must be positive")


@dataclass(frozen=True)
class SlotScorecard:
    slot_id: str
    accepted: int
    rejected: int
    rejection_rate: float
    median_wall_time_s: float
    cap_raise_ready: bool
    blockers: tuple[str, ...]

    @property
    def total(self) -> int:
        return self.accepted + self.rejected


def _require_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


def _parse_attempt(index: int, attempt: Any) -> tuple[str, str, float]:
    if not isinstance(attempt, Mapping):
        raise TypeError(f"attempt {index} must be a mapping")
    for field in ("slot_id", "status", "wall_time_s"):
        if field not in attempt:
            raise ValueError(f"attempt {index} is missing {field!r}")
    slot_id = attempt["slot_id"]
    if not isinstance(slot_id, str) or not _SLOT_ID_RE.fullmatch(slot_id):
        raise ValueError(f"attempt {index} slot_id must match 'slot-<digits>'")
    status = attempt["status"]
    if status not in STATUSES:
        raise ValueError(f"attempt {index} status must be one of {STATUSES}")
    wall_time_s = _require_number(attempt["wall_time_s"], f"attempt {index} wall_time_s")
    if wall_time_s < 0:
        raise ValueError(f"attempt {index} wall_time_s must be non-negative")
    return slot_id, status, wall_time_s


def _slot_sort_key(slot_id: str) -> tuple[int, str]:
    return int(slot_id[len("slot-"):]), slot_id


def _score_slot(
    slot_id: str, statuses: list[str], wall_times: list[float], thresholds: RampThresholds
) -> SlotScorecard:
    accepted = statuses.count("accepted")
    rejected = len(statuses) - accepted
    rejection_rate = rejected / len(statuses)
    median_wall_time_s = float(statistics.median(wall_times))
    blockers: list[str] = []
    if accepted < thresholds.min_accepted:
        blockers.append(f"accepted {accepted} < {thresholds.min_accepted}")
    if rejection_rate > thresholds.max_rejection_rate:
        blockers.append(
            f"rejection rate {rejection_rate:.2f} > {thresholds.max_rejection_rate:.2f}"
        )
    if median_wall_time_s > thresholds.max_median_wall_time_s:
        blockers.append(
            f"median wall time {median_wall_time_s:.1f}s > "
            f"{thresholds.max_median_wall_time_s:.1f}s"
        )
    return SlotScorecard(
        slot_id=slot_id,
        accepted=accepted,
        rejected=rejected,
        rejection_rate=rejection_rate,
        median_wall_time_s=median_wall_time_s,
        cap_raise_ready=not blockers,
        blockers=tuple(blockers),
    )


def build_ramp_scorecard(
    attempts: Iterable[Mapping[str, Any]],
    thresholds: RampThresholds | None = None,
) -> list[SlotScorecard]:
    """Summarize Graded attempts per slot, ordered by numeric slot ID.

    The median wall time covers every attempt in the slot, accepted or not.
    Raises ``TypeError`` / ``ValueError`` on malformed input.
    """
    if isinstance(attempts, (str, bytes, Mapping)):
        raise TypeError("attempts must be an iterable of mappings")
    thresholds = thresholds if thresholds is not None else RampThresholds()
    statuses: dict[str, list[str]] = {}
    wall_times: dict[str, list[float]] = {}
    for index, attempt in enumerate(attempts):
        slot_id, status, wall_time_s = _parse_attempt(index, attempt)
        statuses.setdefault(slot_id, []).append(status)
        wall_times.setdefault(slot_id, []).append(wall_time_s)
    return [
        _score_slot(slot_id, statuses[slot_id], wall_times[slot_id], thresholds)
        for slot_id in sorted(statuses, key=_slot_sort_key)
    ]


def render_ramp_scorecard_md(scorecards: Iterable[SlotScorecard]) -> str:
    """Render scorecards as a signed Markdown table for the public repo."""
    lines = [
        "# External miner ramp scorecard",
        "",
        "Graded attempts per neutral slot ID.",
        "",
    ]
    rows = list(scorecards)
    if not rows:
        lines.append("No Graded attempts recorded.")
    else:
        lines += [
            "| Slot | Accepted | Rejected | Rejection rate | Median wall time (s) | Cap raise |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for card in rows:
            readiness = "ready" if card.cap_raise_ready else "hold: " + "; ".join(card.blockers)
            lines.append(
                f"| {card.slot_id} | {card.accepted} | {card.rejected} | "
                f"{card.rejection_rate:.2%} | {card.median_wall_time_s:.1f} | {readiness} |"
            )
    lines += ["", f"-- {SIGNATURE}", ""]
    return "\n".join(lines)
