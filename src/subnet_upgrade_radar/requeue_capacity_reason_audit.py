"""Classify the ``capacity_reason`` of provisional-requeue records.

A Graded job can be provisionally requeued when there is no capacity to take
it right now. That can mean two very different things:

* ``public_acceptance_capacity`` -- the public repo acceptance check has no
  free slots, so the delivery cannot be checked yet. The miner is not at fault.
* ``miner_capacity`` -- the miner already runs as many jobs as it is allowed
  to, so it cannot take another one.

Each record states a free-text ``capacity_reason`` and may also carry
the counts behind it (``acceptance_in_flight`` / ``acceptance_limit`` and
``miner_active_jobs`` / ``miner_job_limit``). The reason picks the declared
class, the counts give the evidence class, and the audit reports when the two
disagree. Only public counts are read; nothing from the private repo is used.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

PUBLIC_ACCEPTANCE = "public_acceptance_capacity"
MINER = "miner_capacity"
BOTH = "both_capacity"
UNCLASSIFIED = "unclassified"
CLASSIFICATIONS = (PUBLIC_ACCEPTANCE, MINER, BOTH, UNCLASSIFIED)

SIGNATURE = "The Ormas team"

_PUBLIC_REASONS = frozenset({
    "public_acceptance_capacity",
    "acceptance_capacity",
    "acceptance_queue_full",
    "acceptance_slots_full",
    "acceptance_window_full",
})
_MINER_REASONS = frozenset({
    "miner_capacity",
    "miner_busy",
    "miner_concurrency_limit",
    "miner_job_limit",
    "miner_slots_full",
})
# (in-flight field, limit field, class reported when in-flight >= limit)
_COUNT_PAIRS = (
    ("acceptance_in_flight", "acceptance_limit", PUBLIC_ACCEPTANCE),
    ("miner_active_jobs", "miner_job_limit", MINER),
)


@dataclass(frozen=True)
class CapacityReasonVerdict:
    """Audit result for one provisional-requeue record."""

    job_id: str
    declared: str  # class implied by capacity_reason
    evidence: str | None  # class implied by the counts; None when no counts given
    classification: str  # final class: evidence wins over an unclassified reason
    consistent: bool
    detail: str


def normalize_reason(reason: str) -> str:
    """Lower-case ``reason`` and join its words with underscores."""
    return "_".join(reason.strip().lower().replace("-", " ").split())


def classify_reason(reason: str) -> str:
    """Map a free-text ``capacity_reason`` to one of :data:`CLASSIFICATIONS`."""
    if not isinstance(reason, str):
        raise ValueError("capacity_reason must be a string")
    key = normalize_reason(reason)
    if key in _PUBLIC_REASONS:
        return PUBLIC_ACCEPTANCE
    if key in _MINER_REASONS:
        return MINER
    return UNCLASSIFIED


def _count(record: Mapping[str, Any], field: str) -> int | None:
    """Return a non-negative integer count, or None when the field is absent."""
    value = record.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _evidence(record: Mapping[str, Any]) -> str | None:
    """Return the class implied by the record's counts, or None without counts."""
    saturated: list[str] = []
    seen_pair = False
    for used_field, limit_field, label in _COUNT_PAIRS:
        used, limit = _count(record, used_field), _count(record, limit_field)
        if (used is None) != (limit is None):
            raise ValueError(f"{used_field} and {limit_field} must be given together")
        if used is None or limit is None:
            continue
        if limit == 0:
            raise ValueError(f"{limit_field} must be positive")
        seen_pair = True
        if used >= limit:
            saturated.append(label)
    if not seen_pair:
        return None
    if len(saturated) == 2:
        return BOTH
    return saturated[0] if saturated else UNCLASSIFIED


def audit_record(record: Mapping[str, Any]) -> CapacityReasonVerdict:
    """Classify one provisional-requeue record.

    Raises ``ValueError`` for a non-mapping record, a missing or blank
    ``job_id``, a non-string ``capacity_reason``, negative, non-integer or
    half-given counts, and zero limits.
    """
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    job_id = record.get("job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string")
    job_id = job_id.strip()
    declared = classify_reason(record.get("capacity_reason"))
    evidence = _evidence(record)

    if evidence is None:
        classification, consistent = declared, True
        detail = "No capacity counts given; using the stated capacity_reason."
    elif declared == UNCLASSIFIED:
        classification, consistent = evidence, evidence != UNCLASSIFIED
        detail = "capacity_reason not recognised; classified from capacity counts."
    elif evidence == BOTH or evidence == declared:
        classification, consistent = declared, True
        detail = "capacity_reason matches the capacity counts."
    elif evidence == UNCLASSIFIED:
        classification, consistent = UNCLASSIFIED, False
        detail = f"capacity_reason says {declared} but no capacity limit was reached."
    else:
        classification, consistent = evidence, False
        detail = f"capacity_reason says {declared} but the capacity counts show {evidence}."
    return CapacityReasonVerdict(
        job_id=job_id, declared=declared, evidence=evidence,
        classification=classification, consistent=consistent, detail=detail,
    )


def audit_requeue_capacity_reasons(
    records: Iterable[Mapping[str, Any]],
) -> list[CapacityReasonVerdict]:
    """Audit every record; results are sorted by ``job_id``.

    Raises ``ValueError`` if ``records`` is a string or mapping, if any record
    is invalid, or if a ``job_id`` appears more than once.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")
    verdicts: dict[str, CapacityReasonVerdict] = {}
    for record in records:
        verdict = audit_record(record)
        if verdict.job_id in verdicts:
            raise ValueError(f"duplicate job_id: {verdict.job_id}")
        verdicts[verdict.job_id] = verdict
    return [verdicts[key] for key in sorted(verdicts)]


def summarize(verdicts: Iterable[CapacityReasonVerdict]) -> dict[str, int]:
    """Count verdicts per classification plus the number of inconsistent ones."""
    counts = dict.fromkeys(CLASSIFICATIONS, 0)
    counts["inconsistent"] = 0
    for verdict in verdicts:
        counts[verdict.classification] += 1
        if not verdict.consistent:
            counts["inconsistent"] += 1
    return counts


def render_markdown(verdicts: Iterable[CapacityReasonVerdict]) -> str:
    """Render a short public repo report of the verdicts, signed by the team."""
    verdicts = list(verdicts)
    counts = summarize(verdicts)
    lines = [
        "## Provisional requeue capacity reasons",
        "",
        f"- Public acceptance capacity: {counts[PUBLIC_ACCEPTANCE]}",
        f"- Miner capacity: {counts[MINER]}",
        f"- Both: {counts[BOTH]}",
        f"- Unclassified: {counts[UNCLASSIFIED]}",
        f"- Inconsistent capacity_reason: {counts['inconsistent']}",
    ]
    flagged = [v for v in verdicts if not v.consistent]
    if flagged:
        lines += ["", "| job_id | classification | detail |", "| --- | --- | --- |"]
        lines += [f"| {v.job_id} | {v.classification} | {v.detail} |" for v in flagged]
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"
