"""Gateway outage postmortem timeline builder (pure stdlib).

Correlates the gateway's store timeout onset, the validator fallback, the
recovery timestamp and the number of affected jobs into one structured,
deterministic timeline.

Input events are mappings with:
  - ``timestamp``: ISO-8601 string or ``datetime``. Naive values are taken as UTC.
  - ``kind``: one of ``EVENT_KINDS``.
  - ``scope`` (optional): ``"public repo"`` or ``"private repo"``
    (default ``"public repo"``).
  - ``affected_jobs`` (optional): non-negative int of jobs hit by the event.
  - ``graded_jobs`` (optional): non-negative int of Graded jobs among
    ``affected_jobs``.
  - ``note`` (optional): human readable text.

Correlation rules:
  - The outage onset is the first ``store_timeout`` event.
  - The fallback is the first ``validator_fallback`` at or after the onset and
    at or before the recovery.
  - The recovery is the first ``recovered`` event at or after the onset.
  - Affected job counts are summed over events inside the outage window
    (onset to recovery, or onset onward while the outage is ongoing).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

STORE_TIMEOUT = "store_timeout"
VALIDATOR_FALLBACK = "validator_fallback"
RECOVERED = "recovered"
JOB_IMPACT = "job_impact"
EVENT_KINDS = (STORE_TIMEOUT, VALIDATOR_FALLBACK, RECOVERED, JOB_IMPACT)

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
SCOPES = (PUBLIC_REPO, PRIVATE_REPO)

STATUS_NO_OUTAGE = "no_outage"
STATUS_ONGOING = "ongoing"
STATUS_RESOLVED = "resolved"

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class OutageEvent:
    """One normalised gateway event."""

    timestamp: datetime
    kind: str
    scope: str
    affected_jobs: int
    graded_jobs: int
    note: str
    in_window: bool


@dataclass(frozen=True)
class OutageTimeline:
    """Correlated outage timeline with derived durations and job counts."""

    events: tuple[OutageEvent, ...]
    status: str
    timeout_onset: datetime | None
    fallback_at: datetime | None
    recovered_at: datetime | None
    seconds_to_fallback: int | None
    seconds_to_recover: int | None
    public_repo_jobs: int
    private_repo_jobs: int
    graded_jobs: int

    @property
    def total_affected_jobs(self) -> int:
        return self.public_repo_jobs + self.private_repo_jobs

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation with stable key order."""
        return {
            "status": self.status,
            "timeout_onset": _format_optional(self.timeout_onset),
            "fallback_at": _format_optional(self.fallback_at),
            "recovered_at": _format_optional(self.recovered_at),
            "seconds_to_fallback": self.seconds_to_fallback,
            "seconds_to_recover": self.seconds_to_recover,
            "affected_jobs": {
                PUBLIC_REPO: self.public_repo_jobs,
                PRIVATE_REPO: self.private_repo_jobs,
                "total": self.total_affected_jobs,
                "graded": self.graded_jobs,
            },
            "events": [
                {
                    "timestamp": _format_timestamp(event.timestamp),
                    "kind": event.kind,
                    "scope": event.scope,
                    "affected_jobs": event.affected_jobs,
                    "graded_jobs": event.graded_jobs,
                    "note": event.note,
                    "in_window": event.in_window,
                }
                for event in self.events
            ],
        }


def _parse_timestamp(value: Any, index: int) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"event {index} has invalid timestamp: {value!r}") from exc
    else:
        raise ValueError(f"event {index} has invalid timestamp: {value!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_optional(value: datetime | None) -> str | None:
    return _format_timestamp(value) if value is not None else None


def _job_count(raw: Mapping[str, Any], field: str, index: int) -> int:
    value = raw.get(field, 0)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"event {index} field {field!r} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"event {index} field {field!r} must be non-negative, got {value}")
    return value


def _normalise(index: int, raw: Any) -> tuple[datetime, str, str, int, int, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"event {index} must be a mapping, got {type(raw).__name__}")
    for field in ("timestamp", "kind"):
        if field not in raw:
            raise ValueError(f"event {index} is missing {field!r}")
    kind = raw["kind"]
    if kind not in EVENT_KINDS:
        raise ValueError(f"event {index} has unknown kind {kind!r}")
    scope = raw.get("scope", PUBLIC_REPO)
    if scope not in SCOPES:
        raise ValueError(f"event {index} has unknown scope {scope!r}")
    affected = _job_count(raw, "affected_jobs", index)
    graded = _job_count(raw, "graded_jobs", index)
    if graded > affected:
        raise ValueError(
            f"event {index} has graded_jobs ({graded}) above affected_jobs ({affected})"
        )
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise ValueError(f"event {index} field 'note' must be a string")
    return _parse_timestamp(raw["timestamp"], index), kind, scope, affected, graded, note


def _first_at_or_after(
    rows: list[tuple[datetime, str, str, int, int, str]],
    kind: str,
    start: datetime,
    end: datetime | None = None,
) -> datetime | None:
    for when, row_kind, *_ in rows:
        if row_kind == kind and when >= start and (end is None or when <= end):
            return when
    return None


def _seconds_between(start: datetime | None, end: datetime | None) -> int | None:
    if start is None or end is None:
        return None
    return int((end - start).total_seconds())


def build_outage_timeline(events: Iterable[Mapping[str, Any]]) -> OutageTimeline:
    """Validate, sort and correlate gateway events into an ``OutageTimeline``.

    Raises ``ValueError`` for malformed events. Events with equal timestamps
    keep their input order, so the result is fully deterministic.
    """
    indexed = [(index, _normalise(index, raw)) for index, raw in enumerate(events)]
    indexed.sort(key=lambda item: (item[1][0], item[0]))
    rows = [row for _, row in indexed]

    onset = next((row[0] for row in rows if row[1] == STORE_TIMEOUT), None)
    recovered = fallback = None
    if onset is not None:
        recovered = _first_at_or_after(rows, RECOVERED, onset)
        fallback = _first_at_or_after(rows, VALIDATOR_FALLBACK, onset, recovered)

    if onset is None:
        status = STATUS_NO_OUTAGE
    elif recovered is None:
        status = STATUS_ONGOING
    else:
        status = STATUS_RESOLVED

    jobs = {PUBLIC_REPO: 0, PRIVATE_REPO: 0}
    graded_total = 0
    timeline_events = []
    for when, kind, scope, affected, graded, note in rows:
        in_window = (
            onset is not None and when >= onset and (recovered is None or when <= recovered)
        )
        if in_window:
            jobs[scope] += affected
            graded_total += graded
        timeline_events.append(
            OutageEvent(when, kind, scope, affected, graded, note, in_window)
        )

    return OutageTimeline(
        events=tuple(timeline_events),
        status=status,
        timeout_onset=onset,
        fallback_at=fallback,
        recovered_at=recovered,
        seconds_to_fallback=_seconds_between(onset, fallback),
        seconds_to_recover=_seconds_between(onset, recovered),
        public_repo_jobs=jobs[PUBLIC_REPO],
        private_repo_jobs=jobs[PRIVATE_REPO],
        graded_jobs=graded_total,
    )


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _optional_text(value: Any) -> str:
    return "n/a" if value is None else str(value)


def render_postmortem_markdown(timeline: OutageTimeline) -> str:
    """Render an ``OutageTimeline`` as a markdown postmortem log."""
    lines = [
        "# Gateway Outage Postmortem",
        "",
        "## Summary",
        "",
        f"- Status: {timeline.status}",
        f"- Store timeout onset: {_optional_text(_format_optional(timeline.timeout_onset))}",
        f"- Validator fallback: {_optional_text(_format_optional(timeline.fallback_at))}",
        f"- Recovered at: {_optional_text(_format_optional(timeline.recovered_at))}",
        f"- Seconds to fallback: {_optional_text(timeline.seconds_to_fallback)}",
        f"- Seconds to recover: {_optional_text(timeline.seconds_to_recover)}",
        f"- Affected public repo jobs: {timeline.public_repo_jobs}",
        f"- Affected private repo jobs: {timeline.private_repo_jobs}",
        f"- Affected Graded jobs: {timeline.graded_jobs}",
        "",
        "## Timeline",
        "",
    ]
    if not timeline.events:
        lines.append("_No events recorded._")
    else:
        lines.append("| Time (UTC) | Kind | Scope | Jobs | Graded | In window | Note |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for event in timeline.events:
            lines.append(
                f"| {_format_timestamp(event.timestamp)} | {event.kind} | {event.scope} "
                f"| {event.affected_jobs} | {event.graded_jobs} "
                f"| {'yes' if event.in_window else 'no'} | {_escape_cell(event.note)} |"
            )
    lines.extend(["", f"Signed: {SIGNATURE}"])
    return "\n".join(lines) + "\n"
