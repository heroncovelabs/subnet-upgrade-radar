"""Deterministic dead-letter recovery planning for the feeder queue.

Stdlib only and side-effect free: nothing here touches a queue or the network.
Each dead-lettered feeder message is classified as:

* ``requeue`` -- a transient failure (``503``/gateway errors, timeouts,
  "unavailable" messages) that is safe to replay;
* ``drop`` -- a permanent validation failure that will fail identically on
  every replay;
* ``review`` -- anything unrecognised, or a transient failure that has already
  exhausted its attempt budget, which needs an operator decision.

Permanent signals win over transient ones: a payload that failed validation
must never be requeued, even if the same delivery also reported a ``503``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: Statuses describing a temporarily unavailable upstream.
TRANSIENT_STATUSES: frozenset[int] = frozenset({408, 429, 502, 503, 504})

#: Statuses describing a request the upstream will reject on every replay.
PERMANENT_STATUSES: frozenset[int] = frozenset({400, 404, 409, 410, 413, 415, 422})

#: Lower-cased substrings marking a transient error message.
TRANSIENT_MARKERS: tuple[str, ...] = (
    "503",
    "timeout",
    "timed out",
    "unavailable",
    "temporarily",
    "connection reset",
)

#: Lower-cased substrings marking a permanent validation failure.
PERMANENT_MARKERS: tuple[str, ...] = (
    "validation",
    "invalid",
    "schema",
    "malformed",
    "missing required",
)

REQUEUE = "requeue"
DROP = "drop"
REVIEW = "review"

DEFAULT_MAX_ATTEMPTS = 5

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class DeadLetterEntry:
    """A single dead-lettered feeder message."""

    entry_id: str
    error: str
    status_code: int | None = None
    attempts: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.entry_id, str) or not self.entry_id.strip():
            raise ValueError("entry_id must be a non-empty string")
        if not isinstance(self.error, str):
            raise TypeError("error must be a string")
        if self.status_code is not None:
            if isinstance(self.status_code, bool) or not isinstance(self.status_code, int):
                raise TypeError("status_code must be an int or None")
            if not 100 <= self.status_code <= 599:
                raise ValueError("status_code must be within [100, 599]")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int):
            raise TypeError("attempts must be an int")
        if self.attempts < 0:
            raise ValueError("attempts must be >= 0")


@dataclass(frozen=True)
class RecoveryDecision:
    """The action chosen for one entry and the fixed-string reason behind it."""

    entry_id: str
    action: str
    reason: str


@dataclass(frozen=True)
class RecoveryPlan:
    """Decisions for a batch, in ``entry_id`` order, plus per-action id lists."""

    decisions: tuple[RecoveryDecision, ...]

    def _ids(self, action: str) -> tuple[str, ...]:
        return tuple(d.entry_id for d in self.decisions if d.action == action)

    @property
    def requeue(self) -> tuple[str, ...]:
        return self._ids(REQUEUE)

    @property
    def drop(self) -> tuple[str, ...]:
        return self._ids(DROP)

    @property
    def review(self) -> tuple[str, ...]:
        return self._ids(REVIEW)


def classify_error(status_code: int | None, error: str) -> str:
    """Return ``"permanent"``, ``"transient"`` or ``"unknown"`` for one failure."""
    message = error.lower()
    if status_code in PERMANENT_STATUSES or any(m in message for m in PERMANENT_MARKERS):
        return "permanent"
    if status_code in TRANSIENT_STATUSES or any(m in message for m in TRANSIENT_MARKERS):
        return "transient"
    return "unknown"


def decide(entry: DeadLetterEntry, *, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> RecoveryDecision:
    """Choose the recovery action for a single entry."""
    _check_max_attempts(max_attempts)
    kind = classify_error(entry.status_code, entry.error)
    if kind == "permanent":
        return RecoveryDecision(entry.entry_id, DROP, "permanent_validation_failure")
    if kind == "transient":
        if entry.attempts >= max_attempts:
            return RecoveryDecision(entry.entry_id, REVIEW, "attempts_exhausted")
        return RecoveryDecision(entry.entry_id, REQUEUE, "transient_failure")
    return RecoveryDecision(entry.entry_id, REVIEW, "unclassified_failure")


def parse_entry(raw: Mapping[str, Any]) -> DeadLetterEntry:
    """Build a :class:`DeadLetterEntry` from a mapping with ``id``/``error`` keys.

    ``status_code`` and ``attempts`` are optional. Raises ``TypeError`` or
    ``ValueError`` for missing or malformed fields.
    """
    if not isinstance(raw, Mapping):
        raise TypeError("dead-letter entry must be a mapping")
    if "id" not in raw:
        raise ValueError("dead-letter entry is missing 'id'")
    if "error" not in raw:
        raise ValueError("dead-letter entry is missing 'error'")
    return DeadLetterEntry(
        entry_id=raw["id"],
        error=raw["error"],
        status_code=raw.get("status_code"),
        attempts=raw.get("attempts", 1),
    )


def plan_recovery(
    entries: Iterable[DeadLetterEntry | Mapping[str, Any]],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> RecoveryPlan:
    """Classify a batch of dead-letter entries into a :class:`RecoveryPlan`.

    Entries may be :class:`DeadLetterEntry` instances or raw mappings (see
    :func:`parse_entry`). Duplicate ids raise ``ValueError`` because replaying
    the same message twice is never safe. Output order is sorted by id, so the
    plan is independent of input order.
    """
    _check_max_attempts(max_attempts)
    if isinstance(entries, (str, bytes, Mapping)):
        raise TypeError("entries must be an iterable of dead-letter entries")
    parsed: dict[str, DeadLetterEntry] = {}
    for raw in entries:
        entry = raw if isinstance(raw, DeadLetterEntry) else parse_entry(raw)
        if entry.entry_id in parsed:
            raise ValueError(f"duplicate dead-letter entry id: {entry.entry_id}")
        parsed[entry.entry_id] = entry
    decisions = tuple(
        decide(parsed[entry_id], max_attempts=max_attempts) for entry_id in sorted(parsed)
    )
    return RecoveryPlan(decisions=decisions)


def render_summary(plan: RecoveryPlan) -> str:
    """Render a plan as a short Markdown summary signed by the team."""
    lines = [
        "## Feeder dead-letter recovery plan",
        "",
        f"- Requeue: {len(plan.requeue)}",
        f"- Drop: {len(plan.drop)}",
        f"- Review: {len(plan.review)}",
        "",
    ]
    for decision in plan.decisions:
        lines.append(f"- `{decision.entry_id}`: {decision.action} ({decision.reason})")
    if plan.decisions:
        lines.append("")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"


def _check_max_attempts(max_attempts: int) -> None:
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise TypeError("max_attempts must be an int")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
