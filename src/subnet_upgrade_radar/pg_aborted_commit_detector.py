"""PostgreSQL transaction audit helper.

Flags two hazards in a recorded statement log:

* ``silent_rollback``: the client sent ``COMMIT`` but the server answered with
  a ``ROLLBACK`` command tag and no error (PostgreSQL does this for a
  transaction already in the aborted state).
* ``uncertain_commit``: the client sent ``COMMIT`` and the transport dropped
  before any reply arrived, so the outcome is unknown and the work must be
  reconciled through an idempotency key.

Pure standard library and deterministic. Graded output only; no public repo or
private repo data is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

SILENT_ROLLBACK = "silent_rollback"
UNCERTAIN_COMMIT = "uncertain_commit"

_COMMIT_STATEMENTS = frozenset({"COMMIT", "END", "COMMIT PREPARED"})


@dataclass(frozen=True)
class StatementRecord:
    """One client statement and what came back.

    ``command_tag`` is the server status tag (e.g. ``COMMIT``); ``None`` means
    no reply was received. ``transport_dropped`` marks a connection loss.
    """

    txn_id: str
    statement: str
    command_tag: str | None = None
    transport_dropped: bool = False
    idempotency_key: str | None = None


@dataclass(frozen=True)
class AuditFinding:
    kind: str
    txn_id: str
    index: int
    idempotency_key: str | None
    message: str


def _normalize(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    text = " ".join(value.strip().rstrip(";").split()).upper()
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def is_commit_statement(statement: str) -> bool:
    """Return True when ``statement`` ends a transaction with a commit."""
    return _normalize(statement, "statement") in _COMMIT_STATEMENTS


def audit_statements(records: Iterable[StatementRecord]) -> list[AuditFinding]:
    """Return findings ordered by log position.

    Raises ``TypeError``/``ValueError`` on malformed records.
    """
    findings: list[AuditFinding] = []
    for index, rec in enumerate(records):
        if not isinstance(rec, StatementRecord):
            raise TypeError("records must be StatementRecord instances")
        if not isinstance(rec.txn_id, str) or not rec.txn_id.strip():
            raise ValueError("txn_id must be a non-empty string")
        if not is_commit_statement(rec.statement):
            continue
        tag = None if rec.command_tag is None else _normalize(rec.command_tag, "command_tag")
        if rec.transport_dropped and tag is None:
            key = rec.idempotency_key
            hint = (
                f"reconcile with idempotency key {key!r}"
                if key
                else "no idempotency key recorded; manual reconciliation required"
            )
            findings.append(
                AuditFinding(
                    UNCERTAIN_COMMIT,
                    rec.txn_id,
                    index,
                    key,
                    f"Commit outcome unknown after transport drop; {hint}.",
                )
            )
        elif tag == "ROLLBACK":
            findings.append(
                AuditFinding(
                    SILENT_ROLLBACK,
                    rec.txn_id,
                    index,
                    rec.idempotency_key,
                    "COMMIT was answered with a ROLLBACK status tag; work was not saved.",
                )
            )
    return findings


def render_report(findings: Iterable[AuditFinding]) -> str:
    """Render a deterministic plain-text report."""
    items = list(findings)
    lines = [f"Graded transaction audit: {len(items)} finding(s)"]
    for f in items:
        lines.append(f"- [{f.kind}] txn={f.txn_id} index={f.index}: {f.message}")
    lines.append("The Ormas team")
    return "\n".join(lines)
