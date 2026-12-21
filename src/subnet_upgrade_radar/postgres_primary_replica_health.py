"""Deterministic PostgreSQL primary-vs-replica health and replication-lag evaluation (stdlib only).

Evaluates pre-collected node samples (no database connections are made). Replication lag is the
byte distance between the primary's current WAL LSN (``pg_current_wal_lsn()``) and each replica's
replay LSN (``pg_last_wal_replay_lsn()``), plus an optional replay delay in seconds. Replicas that
exceed either threshold are flagged stale; when no replica is fit to serve reads, the evaluation
recommends falling back to the primary.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

NODE_ROLES = ("primary", "replica")

RECOMMEND_REPLICA = "read_from_replica"
RECOMMEND_PRIMARY_FALLBACK = "fallback_to_primary"
RECOMMEND_UNAVAILABLE = "unavailable"

STATUS_HEALTHY = "healthy"
STATUS_DEGRADED = "degraded"
STATUS_FALLBACK = "fallback"
STATUS_DOWN = "down"

DEFAULT_MAX_LAG_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_LAG_SECONDS = 30.0

SIGNATURE = "The Ormas team"

_LSN_PATTERN = re.compile(r"^([0-9A-Fa-f]{1,8})/([0-9A-Fa-f]{1,8})$")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (_is_int(value) or isinstance(value, float)) and math.isfinite(value)


def parse_lsn(text: str) -> int:
    """Convert a PostgreSQL ``pg_lsn`` string such as ``"16/B374D848"`` to an absolute byte offset.

    Raises ``TypeError`` for non-strings and ``ValueError`` for malformed values.
    """
    if not isinstance(text, str):
        raise TypeError("lsn must be a string")
    match = _LSN_PATTERN.match(text.strip())
    if match is None:
        raise ValueError(f"invalid lsn {text!r}: expected 'XXXXXXXX/XXXXXXXX' hex")
    high, low = match.groups()
    return (int(high, 16) << 32) | int(low, 16)


@dataclass(frozen=True)
class NodeSample:
    """One sampled PostgreSQL node.

    ``wal_lsn`` is the primary's current WAL LSN or a replica's last replayed LSN, given either as
    an absolute byte offset or as a ``pg_lsn`` string; ``None`` means it could not be read.
    ``in_recovery`` is the result of ``pg_is_in_recovery()``. ``replay_lag_seconds`` is the
    replica's replay delay (``now() - pg_last_xact_replay_timestamp()``) or ``None`` if unknown;
    it must be ``None`` for primaries. Invalid values raise ``ValueError``/``TypeError``.
    """

    name: str
    role: str
    reachable: bool
    in_recovery: bool
    wal_lsn: int | str | None
    replay_lag_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("node name must be a non-empty string")
        if self.role not in NODE_ROLES:
            raise ValueError(f"node {self.name!r}: role must be one of {NODE_ROLES}")
        if not isinstance(self.reachable, bool):
            raise TypeError(f"node {self.name!r}: reachable must be a bool")
        if not isinstance(self.in_recovery, bool):
            raise TypeError(f"node {self.name!r}: in_recovery must be a bool")
        if isinstance(self.wal_lsn, str):
            object.__setattr__(self, "wal_lsn", parse_lsn(self.wal_lsn))
        elif self.wal_lsn is not None and not (_is_int(self.wal_lsn) and self.wal_lsn >= 0):
            raise ValueError(f"node {self.name!r}: wal_lsn must be a non-negative int, lsn string or None")
        if self.replay_lag_seconds is not None:
            if self.role == "primary":
                raise ValueError(f"node {self.name!r}: replay_lag_seconds only applies to replicas")
            if not (_is_finite_number(self.replay_lag_seconds) and self.replay_lag_seconds >= 0):
                raise ValueError(f"node {self.name!r}: replay_lag_seconds must be a finite, non-negative number")
            object.__setattr__(self, "replay_lag_seconds", float(self.replay_lag_seconds))


@dataclass(frozen=True)
class ReplicaHealth:
    """Evaluated replica. ``reasons`` lists why it cannot serve reads; empty means healthy.

    ``lag_bytes`` is ``None`` when either the replica or primary LSN is unknown.
    """

    name: str
    lag_bytes: int | None
    lag_seconds: float | None
    reasons: tuple[str, ...]

    @property
    def healthy(self) -> bool:
        return not self.reasons

    @property
    def stale(self) -> bool:
        return "lag_bytes_exceeded" in self.reasons or "lag_seconds_exceeded" in self.reasons


@dataclass(frozen=True)
class ClusterHealth:
    """Cluster verdict: primary health, per-replica health (best first) and a read recommendation.

    ``read_target`` names the node reads should go to, or ``None`` when no node is usable.
    """

    primary: str
    primary_reasons: tuple[str, ...]
    replicas: tuple[ReplicaHealth, ...]
    status: str
    recommendation: str
    read_target: str | None

    @property
    def primary_healthy(self) -> bool:
        return not self.primary_reasons

    @property
    def stale_replicas(self) -> tuple[str, ...]:
        return tuple(replica.name for replica in self.replicas if replica.stale)


def _primary_reasons(primary: NodeSample) -> tuple[str, ...]:
    if not primary.reachable:
        return ("unreachable",)
    reasons = []
    if primary.in_recovery:
        reasons.append("primary_in_recovery")
    if primary.wal_lsn is None:
        reasons.append("no_wal_lsn")
    return tuple(reasons)


def _evaluate_replica(
    replica: NodeSample,
    primary_lsn: int | None,
    max_lag_bytes: int,
    max_lag_seconds: float,
) -> ReplicaHealth:
    if not replica.reachable:
        return ReplicaHealth(replica.name, None, None, ("unreachable",))
    reasons = []
    if not replica.in_recovery:
        reasons.append("not_in_recovery")
    lag_bytes = None
    if replica.wal_lsn is None:
        reasons.append("no_replay_lsn")
    elif primary_lsn is None:
        reasons.append("primary_lsn_unknown")
    else:
        # Samples are not taken atomically, so a replica may appear slightly ahead; clamp to zero.
        lag_bytes = max(primary_lsn - replica.wal_lsn, 0)
        if lag_bytes > max_lag_bytes:
            reasons.append("lag_bytes_exceeded")
    lag_seconds = replica.replay_lag_seconds
    # An idle primary makes the last replayed transaction look old even when fully caught up,
    # so the time threshold only applies while there is outstanding WAL to replay.
    if lag_seconds is not None and lag_seconds > max_lag_seconds and lag_bytes != 0:
        reasons.append("lag_seconds_exceeded")
    return ReplicaHealth(replica.name, lag_bytes, lag_seconds, tuple(reasons))


def _replica_rank_key(replica: ReplicaHealth) -> tuple[object, ...]:
    return (
        not replica.healthy,
        math.inf if replica.lag_bytes is None else replica.lag_bytes,
        math.inf if replica.lag_seconds is None else replica.lag_seconds,
        replica.name,
    )


def evaluate_cluster(
    nodes: Iterable[NodeSample],
    *,
    max_lag_bytes: int = DEFAULT_MAX_LAG_BYTES,
    max_lag_seconds: float = DEFAULT_MAX_LAG_SECONDS,
) -> ClusterHealth:
    """Evaluate one primary and its replicas and recommend where reads should go.

    Exactly one ``primary`` node is required. Replicas rank healthy first, then by byte lag,
    seconds lag and name, so the result does not depend on input order. Reads go to the best
    healthy replica; with none healthy they fall back to a healthy primary; otherwise the
    cluster is reported ``down``. Raises ``TypeError``/``ValueError`` for non-sample items,
    duplicate names, a missing or duplicated primary, or invalid thresholds.
    """
    if not _is_int(max_lag_bytes) or max_lag_bytes < 0:
        raise ValueError("max_lag_bytes must be a non-negative int")
    if not _is_finite_number(max_lag_seconds) or max_lag_seconds < 0:
        raise ValueError("max_lag_seconds must be a finite, non-negative number")

    nodes = list(nodes)
    if not all(isinstance(node, NodeSample) for node in nodes):
        raise TypeError("nodes must be NodeSample instances")
    names = [node.name for node in nodes]
    if len(set(names)) != len(names):
        raise ValueError("node names must be unique")
    primaries = [node for node in nodes if node.role == "primary"]
    if len(primaries) != 1:
        raise ValueError(f"expected exactly one primary node, got {len(primaries)}")
    primary = primaries[0]

    primary_reasons = _primary_reasons(primary)
    primary_lsn = primary.wal_lsn if primary.reachable else None
    replicas = tuple(sorted(
        (
            _evaluate_replica(node, primary_lsn, max_lag_bytes, max_lag_seconds)
            for node in nodes if node.role == "replica"
        ),
        key=_replica_rank_key,
    ))

    healthy_replicas = [replica for replica in replicas if replica.healthy]
    if healthy_replicas:
        recommendation, read_target = RECOMMEND_REPLICA, healthy_replicas[0].name
        all_healthy = len(healthy_replicas) == len(replicas) and not primary_reasons
        status = STATUS_HEALTHY if all_healthy else STATUS_DEGRADED
    elif not primary_reasons:
        recommendation, read_target, status = RECOMMEND_PRIMARY_FALLBACK, primary.name, STATUS_FALLBACK
    else:
        recommendation, read_target, status = RECOMMEND_UNAVAILABLE, None, STATUS_DOWN

    return ClusterHealth(
        primary=primary.name,
        primary_reasons=primary_reasons,
        replicas=replicas,
        status=status,
        recommendation=recommendation,
        read_target=read_target,
    )


def render_report(health: ClusterHealth) -> str:
    """Render a plain-text Markdown summary of ``health``, signed by the Ormas team."""
    if not isinstance(health, ClusterHealth):
        raise TypeError("health must be a ClusterHealth instance")

    def describe(reasons: tuple[str, ...]) -> str:
        return "ok" if not reasons else ", ".join(reasons)

    lines = [
        f"## PostgreSQL replication health: {health.status}",
        "",
        f"- Primary `{health.primary}`: {describe(health.primary_reasons)}",
    ]
    for replica in health.replicas:
        lag_bytes = "unknown" if replica.lag_bytes is None else f"{replica.lag_bytes} B"
        lag_seconds = "unknown" if replica.lag_seconds is None else f"{replica.lag_seconds:.1f} s"
        lines.append(
            f"- Replica `{replica.name}`: lag {lag_bytes} / {lag_seconds}; {describe(replica.reasons)}"
        )
    target = "none" if health.read_target is None else f"`{health.read_target}`"
    lines += ["", f"Recommendation: {health.recommendation} (read target: {target})", "", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"
