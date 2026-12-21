"""Reconcile Nitro EC2 instance state against microVM heartbeat freshness.

A Nitro EC2 instance can report ``running`` while the microVMs it hosts have
silently stopped heartbeating. This module compares an EC2 inventory snapshot
with the latest microVM heartbeats and flags running instances whose microVMs
are stale (heartbeat older than the stale threshold) or missing (no heartbeat
at all once the launch grace period has elapsed).

All timestamps are UNIX epoch seconds and the evaluation time ``now`` is
always passed in explicitly, so results are fully deterministic. Output
ordering is sorted by identifiers and never depends on input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "EC2_STATES",
    "STATUS_FRESH",
    "STATUS_LAGGING",
    "STATUS_STALE",
    "STATUS_MISSING",
    "STATUS_PENDING",
    "Ec2Instance",
    "MicroVmHeartbeat",
    "StaleThresholds",
    "MicroVmFinding",
    "ReconcileReport",
    "reconcile_microvm_heartbeats",
    "format_report",
]

EC2_STATES = frozenset(
    {"pending", "running", "stopping", "stopped", "shutting-down", "terminated"}
)

STATUS_FRESH = "fresh"
STATUS_LAGGING = "lagging"
STATUS_STALE = "stale"
STATUS_MISSING = "missing"
STATUS_PENDING = "pending"

_FLAGGED_STATUSES = frozenset({STATUS_STALE, STATUS_MISSING})

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class Ec2Instance:
    """One EC2 instance from an inventory snapshot."""

    instance_id: str
    state: str
    launched_at: float | None = None


@dataclass(frozen=True)
class MicroVmHeartbeat:
    """The latest heartbeat observed from one microVM on a host instance."""

    microvm_id: str
    instance_id: str
    last_heartbeat: float


@dataclass(frozen=True)
class StaleThresholds:
    """Age limits in seconds.

    A heartbeat aged at least ``lagging_after_s`` is lagging; aged at least
    ``stale_after_s`` it is stale. A running instance with no heartbeat at
    all is only reported missing once ``launch_grace_s`` has elapsed since
    launch (instances without a launch time are reported immediately).
    """

    lagging_after_s: float = 60.0
    stale_after_s: float = 300.0
    launch_grace_s: float = 300.0

    def __post_init__(self) -> None:
        for name in ("lagging_after_s", "stale_after_s", "launch_grace_s"):
            value = _require_number(getattr(self, name), name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value!r}")
        if self.stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive")
        if self.lagging_after_s > self.stale_after_s:
            raise ValueError("lagging_after_s must not exceed stale_after_s")


@dataclass(frozen=True)
class MicroVmFinding:
    """Freshness verdict for one microVM (or a whole instance when missing).

    ``microvm_id`` and ``age_s`` are ``None`` for instance-level verdicts
    (``missing`` / ``pending``) where no heartbeat exists.
    """

    instance_id: str
    microvm_id: str | None
    status: str
    age_s: float | None


@dataclass(frozen=True)
class ReconcileReport:
    """Result of reconciling an EC2 snapshot with microVM heartbeats."""

    evaluated_at: float
    findings: tuple[MicroVmFinding, ...]
    flagged_instance_ids: tuple[str, ...]
    orphan_heartbeats: tuple[MicroVmHeartbeat, ...]

    @property
    def has_stale(self) -> bool:
        return bool(self.flagged_instance_ids)


def _require_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _require_id(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _index_instances(instances: Iterable[Ec2Instance]) -> dict[str, Ec2Instance]:
    indexed: dict[str, Ec2Instance] = {}
    for instance in instances:
        if not isinstance(instance, Ec2Instance):
            raise TypeError(f"expected Ec2Instance, got {type(instance).__name__}")
        instance_id = _require_id(instance.instance_id, "instance_id")
        if instance.state not in EC2_STATES:
            raise ValueError(f"unknown EC2 state {instance.state!r} for {instance_id}")
        if instance.launched_at is not None:
            _require_number(instance.launched_at, "launched_at")
        if instance_id in indexed:
            raise ValueError(f"duplicate instance_id {instance_id!r}")
        indexed[instance_id] = instance
    return indexed


def _latest_heartbeats(
    heartbeats: Iterable[MicroVmHeartbeat], now: float
) -> dict[str, MicroVmHeartbeat]:
    latest: dict[str, MicroVmHeartbeat] = {}
    for heartbeat in heartbeats:
        if not isinstance(heartbeat, MicroVmHeartbeat):
            raise TypeError(f"expected MicroVmHeartbeat, got {type(heartbeat).__name__}")
        microvm_id = _require_id(heartbeat.microvm_id, "microvm_id")
        _require_id(heartbeat.instance_id, "instance_id")
        seen = _require_number(heartbeat.last_heartbeat, "last_heartbeat")
        if seen > now:
            raise ValueError(f"heartbeat for {microvm_id!r} is later than now")
        previous = latest.get(microvm_id)
        if previous is None:
            latest[microvm_id] = heartbeat
            continue
        if previous.instance_id != heartbeat.instance_id:
            raise ValueError(
                f"microvm {microvm_id!r} reported on both "
                f"{previous.instance_id!r} and {heartbeat.instance_id!r}"
            )
        if seen > previous.last_heartbeat:
            latest[microvm_id] = heartbeat
    return latest


def _classify_age(age: float, thresholds: StaleThresholds) -> str:
    if age >= thresholds.stale_after_s:
        return STATUS_STALE
    if age >= thresholds.lagging_after_s:
        return STATUS_LAGGING
    return STATUS_FRESH


def reconcile_microvm_heartbeats(
    instances: Iterable[Ec2Instance],
    heartbeats: Iterable[MicroVmHeartbeat],
    now: float,
    thresholds: StaleThresholds | None = None,
) -> ReconcileReport:
    """Flag running instances whose microVMs are stale or never heartbeated.

    Only ``running`` instances are evaluated; heartbeats from instances in any
    other state are ignored, and heartbeats naming an instance absent from the
    snapshot are returned as orphans. Raises ``TypeError`` / ``ValueError`` on
    malformed input, duplicate instance ids, a microVM reported on two hosts,
    or a heartbeat later than ``now``.
    """
    now = _require_number(now, "now")
    if thresholds is None:
        thresholds = StaleThresholds()
    elif not isinstance(thresholds, StaleThresholds):
        raise TypeError("thresholds must be a StaleThresholds instance")

    indexed = _index_instances(instances)
    latest = _latest_heartbeats(heartbeats, now)

    by_instance: dict[str, list[MicroVmHeartbeat]] = {}
    orphans: list[MicroVmHeartbeat] = []
    for heartbeat in latest.values():
        if heartbeat.instance_id in indexed:
            by_instance.setdefault(heartbeat.instance_id, []).append(heartbeat)
        else:
            orphans.append(heartbeat)

    findings: list[MicroVmFinding] = []
    flagged: list[str] = []
    for instance_id in sorted(indexed):
        instance = indexed[instance_id]
        if instance.state != "running":
            continue
        hosted = sorted(by_instance.get(instance_id, []), key=lambda h: h.microvm_id)
        if hosted:
            instance_findings = [
                MicroVmFinding(
                    instance_id=instance_id,
                    microvm_id=h.microvm_id,
                    status=_classify_age(now - h.last_heartbeat, thresholds),
                    age_s=now - h.last_heartbeat,
                )
                for h in hosted
            ]
        else:
            in_grace = (
                instance.launched_at is not None
                and now - instance.launched_at < thresholds.launch_grace_s
            )
            status = STATUS_PENDING if in_grace else STATUS_MISSING
            instance_findings = [MicroVmFinding(instance_id, None, status, None)]
        findings.extend(instance_findings)
        if any(f.status in _FLAGGED_STATUSES for f in instance_findings):
            flagged.append(instance_id)

    return ReconcileReport(
        evaluated_at=now,
        findings=tuple(findings),
        flagged_instance_ids=tuple(flagged),
        orphan_heartbeats=tuple(
            sorted(orphans, key=lambda h: (h.instance_id, h.microvm_id))
        ),
    )


def format_report(report: ReconcileReport) -> str:
    """Render a plain-text summary suitable for public repo status notes."""
    lines = [f"Nitro microVM heartbeat reconciliation at t={report.evaluated_at:g}"]
    if report.flagged_instance_ids:
        lines.append(
            f"{len(report.flagged_instance_ids)} running instance(s) with stale microVMs:"
        )
        for finding in report.findings:
            if finding.status not in _FLAGGED_STATUSES:
                continue
            if finding.microvm_id is None:
                lines.append(f"- {finding.instance_id}: no microVM heartbeat")
            else:
                lines.append(
                    f"- {finding.instance_id}/{finding.microvm_id}: "
                    f"last heartbeat {finding.age_s:g}s ago"
                )
    else:
        lines.append("All running instances have fresh microVM heartbeats.")
    if report.orphan_heartbeats:
        lines.append(
            f"{len(report.orphan_heartbeats)} heartbeat(s) from unknown instances."
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
