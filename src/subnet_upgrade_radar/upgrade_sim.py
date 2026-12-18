"""Deterministic rolling-upgrade planner (pure stdlib).

Plans wave-by-wave node restart batches so that a quorum of nodes is always
up while the rest restart. Output is fully deterministic: nodes are ordered
by id and waves are filled in that order.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping


def _node_id(node: Any) -> str:
    if isinstance(node, Mapping):
        if "id" not in node:
            raise ValueError("node mapping is missing 'id'")
        node = node["id"]
    if not isinstance(node, str) or not node:
        raise ValueError("node id must be a non-empty string")
    return node


def simulate_rolling_upgrade(
    nodes: Iterable[Any],
    *,
    max_unavailable: int = 1,
    step_duration_s: int | float = 60,
) -> dict:
    """Plan a rolling upgrade of ``nodes``.

    ``nodes`` is an iterable of node ids (strings) or mappings with an ``id``
    key. At most ``max_unavailable`` nodes restart per wave, and never so many
    that fewer than a strict majority (``n // 2 + 1``) remain up. Each wave
    takes ``step_duration_s`` seconds; waves run sequentially.

    Returns a dict with ``waves`` (list of lists of node ids), ``wave_count``,
    ``total_duration_s``, ``quorum``, ``effective_max_unavailable`` and
    ``node_count``.

    Raises ``ValueError`` on invalid input, including when no node can be
    restarted without breaking quorum.
    """
    if isinstance(max_unavailable, bool) or not isinstance(max_unavailable, int):
        raise ValueError("max_unavailable must be an integer")
    if max_unavailable < 1:
        raise ValueError("max_unavailable must be >= 1")
    if isinstance(step_duration_s, bool) or not isinstance(step_duration_s, (int, float)):
        raise ValueError("step_duration_s must be a number")
    if step_duration_s < 0:
        raise ValueError("step_duration_s must be >= 0")

    ids = [_node_id(n) for n in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate node ids")
    ordered = sorted(ids)
    n = len(ordered)

    quorum = n // 2 + 1 if n else 0
    # Maximum nodes that may be down at once while keeping quorum up.
    quorum_headroom = n - quorum if n else 0

    if n == 0:
        effective = 0
    else:
        effective = min(max_unavailable, quorum_headroom)
        if effective < 1:
            raise ValueError(
                f"cannot restart any node while preserving quorum "
                f"(nodes={n}, quorum={quorum})"
            )

    waves = [
        ordered[i : i + effective] for i in range(0, n, effective)
    ] if n else []

    total = len(waves) * step_duration_s
    return {
        "node_count": n,
        "quorum": quorum,
        "effective_max_unavailable": effective,
        "waves": waves,
        "wave_count": len(waves),
        "step_duration_s": step_duration_s,
        "total_duration_s": total,
    }
