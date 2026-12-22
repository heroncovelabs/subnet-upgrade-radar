"""Detect grading jobs stranded past their expected SLA window.

Every job is classified into exactly one bucket:

* ``graded``          - grading finished; nothing to do.
* ``active``          - still in flight and within its SLA window (or it sent a
  recent heartbeat), so it must be left alone.
* ``stale``           - still in flight but past its SLA window with no recent
  heartbeat; the slot is likely stranded.
* ``retryable_error`` - failed with a transient platform error and is safe to
  resubmit.
* ``terminal_error``  - failed with an error that a retry will not fix.

Stdlib only and side-effect free: the caller supplies ``now`` as epoch seconds,
so identical inputs always produce identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

IN_FLIGHT_STATES: frozenset[str] = frozenset({"queued", "running", "grading"})
GRADED_STATE = "graded"
FAILED_STATE = "failed"
KNOWN_STATES: frozenset[str] = IN_FLIGHT_STATES | {GRADED_STATE, FAILED_STATE}

#: Platform error codes that indicate a transient failure worth retrying.
RETRYABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "platform_timeout",
        "worker_lost",
        "sandbox_unavailable",
        "rate_limited",
        "upstream_unavailable",
    }
)

#: Repository visibilities and their human-readable labels.
REPO_LABELS: Mapping[str, str] = {"public": "public repo", "private": "private repo"}

ACTIVE = "active"
STALE = "stale"
GRADED = "graded"
RETRYABLE_ERROR = "retryable_error"
TERMINAL_ERROR = "terminal_error"
CLASSIFICATIONS: tuple[str, ...] = (ACTIVE, STALE, GRADED, RETRYABLE_ERROR, TERMINAL_ERROR)

SIGNATURE = "The Ormas team"


def _default_sla() -> dict[str, float]:
    return {"queued": 900.0, "running": 3600.0, "grading": 1800.0}


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


@dataclass(frozen=True)
class SlaConfig:
    """Per-state SLA windows in seconds plus the heartbeat freshness window.

    A job whose last heartbeat is at most ``heartbeat_grace_s`` old is treated
    as active even when its state window has elapsed.
    """

    state_windows_s: Mapping[str, float] = field(default_factory=_default_sla)
    heartbeat_grace_s: float = 300.0

    def __post_init__(self) -> None:
        if not isinstance(self.state_windows_s, Mapping):
            raise TypeError("state_windows_s must be a mapping")
        missing = sorted(IN_FLIGHT_STATES - set(self.state_windows_s))
        if missing:
            raise ValueError(f"state_windows_s is missing states: {', '.join(missing)}")
        for state, window in self.state_windows_s.items():
            if state not in IN_FLIGHT_STATES:
                raise ValueError(f"unknown in-flight state: {state!r}")
            _require_positive(f"window for {state}", window)
        _require_positive("heartbeat_grace_s", self.heartbeat_grace_s)


def _require_positive(name: str, value: object) -> None:
    if not _is_number(value):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be a finite, positive number")


@dataclass(frozen=True)
class GradingJob:
    """A validated snapshot of one grading job."""

    job_id: str
    state: str
    state_entered_at: float
    repo: str = "public"
    last_heartbeat_at: float | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        if self.state not in KNOWN_STATES:
            raise ValueError(f"job {self.job_id}: unknown state {self.state!r}")
        if self.repo not in REPO_LABELS:
            raise ValueError(f"job {self.job_id}: repo must be 'public' or 'private'")
        _require_timestamp(self.job_id, "state_entered_at", self.state_entered_at)
        if self.last_heartbeat_at is not None:
            _require_timestamp(self.job_id, "last_heartbeat_at", self.last_heartbeat_at)
        if self.error_code is not None and not isinstance(self.error_code, str):
            raise TypeError(f"job {self.job_id}: error_code must be a string or None")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> GradingJob:
        """Build a job from a plain mapping, rejecting unknown keys."""
        if not isinstance(raw, Mapping):
            raise TypeError("job record must be a mapping")
        allowed = {
            "job_id",
            "state",
            "state_entered_at",
            "repo",
            "last_heartbeat_at",
            "error_code",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unknown job fields: {', '.join(map(str, unknown))}")
        for key in ("job_id", "state", "state_entered_at"):
            if key not in raw:
                raise ValueError(f"job record missing required field: {key}")
        return cls(**raw)


def _require_timestamp(job_id: str, name: str, value: object) -> None:
    if not _is_number(value):
        raise TypeError(f"job {job_id}: {name} must be a number")
    if not math.isfinite(value) or value < 0:  # type: ignore[arg-type]
        raise ValueError(f"job {job_id}: {name} must be a finite, non-negative number")


@dataclass(frozen=True)
class JobAssessment:
    """Classification of one job at a given ``now``."""

    job_id: str
    repo: str
    state: str
    classification: str
    age_s: float
    overdue_s: float
    reason: str


def classify_job(job: GradingJob, now: float, config: SlaConfig | None = None) -> JobAssessment:
    """Classify a single job relative to ``now`` (epoch seconds)."""
    if not isinstance(job, GradingJob):
        raise TypeError("job must be a GradingJob")
    _require_timestamp(job.job_id, "now", now)
    config = config if config is not None else SlaConfig()
    if not isinstance(config, SlaConfig):
        raise TypeError("config must be an SlaConfig")
    if job.state_entered_at > now:
        raise ValueError(f"job {job.job_id}: state_entered_at is in the future")
    if job.last_heartbeat_at is not None and job.last_heartbeat_at > now:
        raise ValueError(f"job {job.job_id}: last_heartbeat_at is in the future")

    age = float(now - job.state_entered_at)

    def assess(classification: str, reason: str, overdue: float = 0.0) -> JobAssessment:
        return JobAssessment(job.job_id, job.repo, job.state, classification, age, overdue, reason)

    if job.state == GRADED_STATE:
        return assess(GRADED, "grading complete")
    if job.state == FAILED_STATE:
        code = (job.error_code or "").strip()
        if code in RETRYABLE_ERROR_CODES:
            return assess(RETRYABLE_ERROR, f"retryable platform error: {code}")
        return assess(TERMINAL_ERROR, f"non-retryable error: {code or 'unspecified'}")

    window = float(config.state_windows_s[job.state])
    overdue = max(age - window, 0.0)
    if overdue == 0.0:
        return assess(ACTIVE, f"within {job.state} SLA window")
    if (
        job.last_heartbeat_at is not None
        and now - job.last_heartbeat_at <= config.heartbeat_grace_s
    ):
        return assess(ACTIVE, "past SLA window but heartbeat is recent", overdue)
    return assess(STALE, f"{job.state} exceeded SLA window by {overdue:.0f}s", overdue)


@dataclass(frozen=True)
class StaleSlotReport:
    """Assessments for a batch of jobs, sorted for stable output."""

    assessments: tuple[JobAssessment, ...]

    def by_classification(self, classification: str) -> tuple[JobAssessment, ...]:
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"unknown classification: {classification!r}")
        return tuple(a for a in self.assessments if a.classification == classification)

    def counts(self) -> dict[str, int]:
        return {c: len(self.by_classification(c)) for c in CLASSIFICATIONS}

    @property
    def stale(self) -> tuple[JobAssessment, ...]:
        return self.by_classification(STALE)

    @property
    def retryable(self) -> tuple[JobAssessment, ...]:
        return self.by_classification(RETRYABLE_ERROR)


def detect_stale_slots(
    jobs: Iterable[GradingJob | Mapping[str, Any]],
    now: float,
    config: SlaConfig | None = None,
) -> StaleSlotReport:
    """Classify every job; stale jobs sort first, most overdue first.

    Raises ``ValueError`` on duplicate job ids.
    """
    if isinstance(jobs, (str, bytes, Mapping)) or not isinstance(jobs, Iterable):
        raise TypeError("jobs must be an iterable of job records")
    parsed = [j if isinstance(j, GradingJob) else GradingJob.from_mapping(j) for j in jobs]
    seen: set[str] = set()
    for job in parsed:
        if job.job_id in seen:
            raise ValueError(f"duplicate job_id: {job.job_id}")
        seen.add(job.job_id)
    order = {c: i for i, c in enumerate((STALE, RETRYABLE_ERROR, TERMINAL_ERROR, ACTIVE, GRADED))}
    assessments = sorted(
        (classify_job(job, now, config) for job in parsed),
        key=lambda a: (order[a.classification], -a.overdue_s, a.job_id),
    )
    return StaleSlotReport(tuple(assessments))


def render_summary(report: StaleSlotReport) -> str:
    """Render a short plain-text summary listing stale and retryable jobs."""
    if not isinstance(report, StaleSlotReport):
        raise TypeError("report must be a StaleSlotReport")
    counts = report.counts()
    lines = [
        "Stale grading slot summary",
        ", ".join(f"{name}: {counts[name]}" for name in CLASSIFICATIONS),
    ]
    for title, items in (("Stale jobs", report.stale), ("Retryable jobs", report.retryable)):
        if items:
            lines.append(f"{title}:")
            lines.extend(
                f"- {a.job_id} ({REPO_LABELS[a.repo]}, {a.state}): {a.reason}" for a in items
            )
    if not report.stale and not report.retryable:
        lines.append("No stranded or retryable jobs; all slots are Graded or active.")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
