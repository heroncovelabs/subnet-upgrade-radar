"""Single-UID multi-worker compliance auditor (stdlib only).

Each subnet expects one operator to run all of its workers behind a single
UID. This module detects operators that hold several UIDs on the same subnet
and recommends consolidating them onto one primary UID.

Input records are mappings with keys ``netuid`` and ``uid`` (non-negative
``int``, ``bool`` rejected), ``operator`` (non-empty ``str``), optional
``stake`` (finite non-negative number, default ``0``) and optional
``workers`` (positive ``int``, default ``1``). Repeated ``(netuid, uid)``
records are rejected.

The primary UID is the one with the highest stake; ties go to the most
workers, then the lowest UID. Output is fully deterministic and independent
of input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OperatorFinding",
    "AuditReport",
    "auditMultiWorkerUids",
    "renderReport",
]


@dataclass(frozen=True)
class OperatorFinding:
    netuid: int
    operator: str
    primary_uid: int
    duplicate_uids: tuple[int, ...]
    total_stake: float
    total_workers: int
    action: str


@dataclass(frozen=True)
class AuditReport:
    compliant: bool
    record_count: int
    operator_count: int
    findings: tuple[OperatorFinding, ...]


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}: {value!r}")
    return value


def _stake(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"stake must be a number: {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"stake must be finite and non-negative: {value!r}")
    return float(value)


def auditMultiWorkerUids(records: Iterable[Mapping[str, Any]]) -> AuditReport:
    """Audit ``records`` and return an :class:`AuditReport`."""
    seen: set[tuple[int, int]] = set()
    groups: dict[tuple[int, str], list[tuple[int, float, int]]] = {}
    count = 0
    for rec in records:
        if not isinstance(rec, Mapping):
            raise ValueError(f"record must be a mapping: {rec!r}")
        netuid = _int(rec.get("netuid"), "netuid", 0)
        uid = _int(rec.get("uid"), "uid", 0)
        operator = rec.get("operator")
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError(f"operator must be a non-empty str: {operator!r}")
        operator = operator.strip()
        stake = _stake(rec.get("stake", 0))
        workers = _int(rec.get("workers", 1), "workers", 1)
        if (netuid, uid) in seen:
            raise ValueError(f"duplicate record for netuid {netuid} uid {uid}")
        seen.add((netuid, uid))
        groups.setdefault((netuid, operator), []).append((uid, stake, workers))
        count += 1

    findings = []
    for netuid, operator in sorted(groups):
        entries = groups[(netuid, operator)]
        if len(entries) < 2:
            continue
        ranked = sorted(entries, key=lambda e: (-e[1], -e[2], e[0]))
        primary = ranked[0][0]
        dups = tuple(sorted(e[0] for e in entries if e[0] != primary))
        action = (
            f"Consolidate UIDs {', '.join(map(str, dups))} onto primary UID "
            f"{primary} on subnet {netuid} and deregister the extras."
        )
        findings.append(
            OperatorFinding(
                netuid=netuid,
                operator=operator,
                primary_uid=primary,
                duplicate_uids=dups,
                total_stake=math.fsum(e[1] for e in entries),
                total_workers=sum(e[2] for e in entries),
                action=action,
            )
        )
    return AuditReport(
        compliant=not findings,
        record_count=count,
        operator_count=len(groups),
        findings=tuple(findings),
    )


def renderReport(report: AuditReport) -> str:
    """Render a plain-text summary of ``report``."""
    if report.compliant:
        return (
            f"Graded audit: compliant ({report.record_count} UIDs, "
            f"{report.operator_count} operators)."
        )
    lines = [
        f"Graded audit: {len(report.findings)} operator(s) hold duplicate UIDs "
        f"({report.record_count} UIDs checked)."
    ]
    for f in report.findings:
        lines.append(f"- subnet {f.netuid} operator {f.operator}: {f.action}")
    return "\n".join(lines)
