"""Plan consolidation of several miner workers onto one primary UID.

Pure, deterministic, stdlib-only. Nothing is submitted on chain; the planner
only reads the supplied snapshot and reports whether cutover from retiring
UIDs to the primary UID is safe.

Inputs:

* ``primary_uid`` -- the UID that remains after consolidation.
* ``workers`` -- mappings ``{"worker_id": str, "uid": int}`` giving the UID
  each worker currently serves.
* ``arrears`` -- mappings ``{"uid": int, "pending": int}`` with the pending
  arrears (integer units, ``>= 0``) still owed on a UID. Repeated entries for
  a UID are rejected.

A UID is *retiring* when it is not the primary UID and a worker serves it or
it has arrears. Cutover is ready only when no worker still serves a retiring
UID, every retiring UID has pending arrears at or below ``max_pending``
(default ``0``), and at least one worker serves the primary UID.
Findings in this output are informational; the public repo and private repo
are not touched. Signed: The Ormas team.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["plan_consolidation", "render_markdown"]

STATUS_READY = "ready"
STATUS_BLOCKED = "blocked"
LABEL = "Graded"


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _mapping(item: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(item, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return item


def plan_consolidation(
    primary_uid: int,
    workers: Sequence[Mapping[str, Any]],
    arrears: Sequence[Mapping[str, Any]] = (),
    *,
    max_pending: int = 0,
) -> dict[str, Any]:
    """Return a deterministic cutover readiness plan; raise ValueError on bad input."""
    primary = _int(primary_uid, "primary_uid")
    tolerance = _int(max_pending, "max_pending")
    if isinstance(workers, (str, bytes)) or not isinstance(workers, Sequence):
        raise ValueError("workers must be a sequence")
    if isinstance(arrears, (str, bytes)) or not isinstance(arrears, Sequence):
        raise ValueError("arrears must be a sequence")

    served: dict[int, list[str]] = {}
    seen_ids: set[str] = set()
    for i, raw in enumerate(workers):
        w = _mapping(raw, f"workers[{i}]")
        wid = w.get("worker_id")
        if not isinstance(wid, str) or not wid.strip():
            raise ValueError(f"workers[{i}].worker_id must be a non-empty string")
        if wid in seen_ids:
            raise ValueError(f"duplicate worker_id: {wid}")
        seen_ids.add(wid)
        uid = _int(w.get("uid"), f"workers[{i}].uid")
        served.setdefault(uid, []).append(wid)

    pending: dict[int, int] = {}
    for i, raw in enumerate(arrears):
        a = _mapping(raw, f"arrears[{i}]")
        uid = _int(a.get("uid"), f"arrears[{i}].uid")
        if uid in pending:
            raise ValueError(f"duplicate arrears uid: {uid}")
        pending[uid] = _int(a.get("pending"), f"arrears[{i}].pending")

    retiring_uids = sorted(
        u for u in set(served) | set(pending) if u != primary
    )
    retiring = []
    blockers: list[str] = []
    for uid in retiring_uids:
        ids = sorted(served.get(uid, []))
        owed = pending.get(uid, 0)
        retiring.append({"uid": uid, "workers": ids, "pending": owed})
        if ids:
            blockers.append(f"uid {uid} still served by: {', '.join(ids)}")
        if owed > tolerance:
            blockers.append(
                f"uid {uid} has pending arrears {owed} above limit {tolerance}"
            )
    primary_workers = sorted(served.get(primary, []))
    if not primary_workers:
        blockers.append(f"primary uid {primary} has no worker")

    return {
        "label": LABEL,
        "status": STATUS_BLOCKED if blockers else STATUS_READY,
        "primary_uid": primary,
        "primary_workers": primary_workers,
        "retiring": retiring,
        "total_pending": sum(r["pending"] for r in retiring),
        "max_pending": tolerance,
        "blockers": blockers,
    }


def render_markdown(plan: Mapping[str, Any]) -> str:
    """Render a plan as markdown, deterministically."""
    lines = [
        f"# Miner UID consolidation ({plan['label']})",
        "",
        f"- Status: {plan['status']}",
        f"- Primary UID: {plan['primary_uid']}",
        f"- Total pending arrears: {plan['total_pending']}",
        "",
    ]
    for r in plan["retiring"]:
        who = ", ".join(r["workers"]) or "none"
        lines.append(f"- Retiring UID {r['uid']}: pending {r['pending']}, workers {who}")
    if plan["blockers"]:
        lines.append("")
        lines.append("Blockers:")
        lines.extend(f"- {b}" for b in plan["blockers"])
    lines.extend(["", "The Ormas team", ""])
    return "\n".join(lines)
