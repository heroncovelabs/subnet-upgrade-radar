"""Single-validator platform-error hotspot detection (stdlib only).

Grading decisions are injected as an ordered iterable of mappings; input order
is chronological.  Each decision needs:

* ``seat`` -- non-empty string naming the validator seat that decided;
* ``slot`` -- non-empty string naming the grading slot it decided on;
* ``repo`` -- ``"public repo"`` or ``"private repo"``, constant per slot;
* ``outcome`` -- ``"graded"``, ``"rejected"`` or ``"error"``.

:func:`detectSingleValidatorErrorHotspots` scans each seat's own decisions and
reports one :class:`ErrorHotspotFinding` per run of at least ``minStreak``
consecutive ``"error"`` outcomes from that seat:

* ``stranded_slots`` lists the slots in the run that never receive a later
  ``"graded"`` or ``"rejected"`` decision from any seat;
* ``isolated`` is ``True`` when no other seat recorded an error between the
  first and last decision of the run, i.e. the fault looks seat-specific
  rather than platform-wide;
* ``severity`` is ``"critical"`` when any slot is stranded, else ``"warning"``.

Findings are ordered by severity (most severe first), streak length (longest
first), seat and first position, so equal inputs always give equal output.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_MIN_STREAK",
    "OUTCOMES",
    "REPO_KINDS",
    "ErrorHotspotFinding",
    "detectSingleValidatorErrorHotspots",
    "formatErrorHotspotReport",
]

OUTCOME_GRADED = "graded"
OUTCOME_REJECTED = "rejected"
OUTCOME_ERROR = "error"
OUTCOMES = frozenset({OUTCOME_GRADED, OUTCOME_REJECTED, OUTCOME_ERROR})
"""Accepted decision outcomes."""

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
REPO_KINDS = frozenset({PUBLIC_REPO, PRIVATE_REPO})
"""Accepted repository kinds."""

DEFAULT_MIN_STREAK = 3
"""Consecutive errors from one seat needed to report a hotspot."""

SIGNATURE = "The Ormas team"

_SEVERITY_RANK = {"critical": 0, "warning": 1}


@dataclass(frozen=True)
class _Decision:
    position: int
    seat: str
    slot: str
    repo: str
    outcome: str


@dataclass(frozen=True)
class ErrorHotspotFinding:
    """One run of consecutive error decisions from a single validator seat."""

    seat: str
    streak: int
    first_position: int
    last_position: int
    error_slots: tuple[str, ...]
    stranded_slots: tuple[str, ...]
    stranded_public_repo: int
    stranded_private_repo: int
    isolated: bool
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["error_slots"] = list(self.error_slots)
        data["stranded_slots"] = list(self.stranded_slots)
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _required_string(record: Mapping[str, Any], field: str, position: int) -> str:
    value = record[field]
    if not isinstance(value, str):
        raise TypeError(
            f"decision {position} field {field!r} must be a string, got {type(value).__name__}"
        )
    if not value.strip():
        raise ValueError(f"decision {position} field {field!r} must be non-empty")
    return value


def _normalize(decisions: Iterable[Mapping[str, Any]]) -> list[_Decision]:
    """Validate decision records and return them in chronological order."""
    if isinstance(decisions, (str, bytes, Mapping)) or not isinstance(decisions, Iterable):
        raise TypeError("decisions must be an iterable of decision mappings")
    normalized: list[_Decision] = []
    slot_repos: dict[str, str] = {}
    for position, record in enumerate(decisions):
        if not isinstance(record, Mapping):
            raise TypeError(f"decision {position} must be a mapping, got {type(record).__name__}")
        missing = [f for f in ("seat", "slot", "repo", "outcome") if f not in record]
        if missing:
            raise ValueError(f"decision {position} is missing {', '.join(missing)}")
        seat = _required_string(record, "seat", position)
        slot = _required_string(record, "slot", position)
        repo = _required_string(record, "repo", position)
        outcome = _required_string(record, "outcome", position)
        if repo not in REPO_KINDS:
            raise ValueError(f"decision {position} repo must be 'public repo' or 'private repo'")
        if outcome not in OUTCOMES:
            raise ValueError(f"decision {position} has unknown outcome {outcome!r}")
        if slot_repos.setdefault(slot, repo) != repo:
            raise ValueError(f"slot {slot!r} is listed under both public repo and private repo")
        normalized.append(_Decision(position, seat, slot, repo, outcome))
    return normalized


def _streaks(decisions: list[_Decision], min_streak: int) -> list[list[_Decision]]:
    """Return every per-seat run of at least ``min_streak`` consecutive errors."""
    open_runs: dict[str, list[_Decision]] = {}
    streaks: list[list[_Decision]] = []
    for decision in decisions:
        if decision.outcome == OUTCOME_ERROR:
            open_runs.setdefault(decision.seat, []).append(decision)
            continue
        run = open_runs.pop(decision.seat, [])
        if len(run) >= min_streak:
            streaks.append(run)
    streaks.extend(run for run in open_runs.values() if len(run) >= min_streak)
    return streaks


def _finding(run: list[_Decision], decisions: list[_Decision]) -> ErrorHotspotFinding:
    seat = run[0].seat
    first, last = run[0].position, run[-1].position
    resolved_after: dict[str, int] = {}
    for decision in decisions:
        if decision.outcome != OUTCOME_ERROR:
            resolved_after[decision.slot] = decision.position
    stranded: dict[str, str] = {}
    for decision in run:
        if resolved_after.get(decision.slot, -1) < decision.position:
            stranded[decision.slot] = decision.repo
    isolated = not any(
        d.outcome == OUTCOME_ERROR and d.seat != seat for d in decisions[first : last + 1]
    )
    public = sum(1 for repo in stranded.values() if repo == PUBLIC_REPO)
    private = len(stranded) - public
    severity = "critical" if stranded else "warning"
    scope = "isolated to this seat" if isolated else "overlapping errors from other seats"
    return ErrorHotspotFinding(
        seat=seat,
        streak=len(run),
        first_position=first,
        last_position=last,
        error_slots=tuple(d.slot for d in run),
        stranded_slots=tuple(sorted(stranded)),
        stranded_public_repo=public,
        stranded_private_repo=private,
        isolated=isolated,
        severity=severity,
        detail=(
            f"Validator seat {seat} returned {len(run)} consecutive error decisions "
            f"(positions {first}-{last}, {scope}); {len(stranded)} grading slots stranded "
            f"({public} public repo, {private} private repo)."
        ),
    )


def detectSingleValidatorErrorHotspots(
    decisions: Iterable[Mapping[str, Any]], minStreak: int = DEFAULT_MIN_STREAK
) -> list[ErrorHotspotFinding]:
    """Report every run of ``minStreak``+ consecutive error decisions from one seat.

    Raises ``TypeError`` for non-iterable input, non-mapping records,
    non-string fields or a non-integer ``minStreak``, and ``ValueError`` for
    missing or empty fields, unknown outcomes or repo kinds, a slot listed
    under both repo kinds, and a ``minStreak`` below 1.
    """
    if isinstance(minStreak, bool) or not isinstance(minStreak, int):
        raise TypeError(f"minStreak must be an int, got {type(minStreak).__name__}")
    if minStreak < 1:
        raise ValueError(f"minStreak must be at least 1, got {minStreak}")
    normalized = _normalize(decisions)
    findings = [_finding(run, normalized) for run in _streaks(normalized, minStreak)]
    return sorted(
        findings,
        key=lambda f: (_SEVERITY_RANK[f.severity], -f.streak, f.seat, f.first_position),
    )


def formatErrorHotspotReport(findings: Iterable[ErrorHotspotFinding]) -> str:
    """Render findings as a signed Markdown summary for Graded operators."""
    findings = list(findings)
    for finding in findings:
        if not isinstance(finding, ErrorHotspotFinding):
            raise TypeError(
                f"findings must be ErrorHotspotFinding instances, got {type(finding).__name__}"
            )
    lines = ["# Single-validator error hotspots", ""]
    if findings:
        lines.extend(f"- **{f.severity}**: {f.detail}" for f in findings)
    else:
        lines.append("No validator seat exceeded the consecutive error threshold.")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"
