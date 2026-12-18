"""Classify validator/miner nodes by how far they trail the finalized block.

Pure stdlib; no network I/O. Results are deterministic: nodes are reported in
ascending id order regardless of input order.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = [
    "evaluate_consensus_lag",
    "ROLES",
    "STATUS_SYNCED",
    "STATUS_LAGGING",
    "STATUS_STALLED",
]

ROLES = ("validator", "miner")

STATUS_SYNCED = "synced"
STATUS_LAGGING = "lagging"
STATUS_STALLED = "stalled"
_STATUSES = (STATUS_SYNCED, STATUS_LAGGING, STATUS_STALLED)
_OVERALL = {STATUS_SYNCED: "ok", STATUS_LAGGING: "warn", STATUS_STALLED: "fail"}


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _parse_node(node_id: Any, entry: Any) -> tuple[str, str | None, int | None]:
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError("node ids must be non-empty strings")
    node_id = node_id.strip()
    if isinstance(entry, Mapping):
        block = entry.get("block")
        role = entry.get("role")
        if role is not None and role not in ROLES:
            raise ValueError(f"role of {node_id} must be one of {ROLES}")
    else:
        block, role = entry, None
    if block is not None:
        block = _non_negative_int(block, f"block of {node_id}")
    return node_id, role, block


def _classify(lag: int | None, warn_lag: int, fail_lag: int) -> str:
    if lag is None or lag >= fail_lag:
        return STATUS_STALLED
    if lag >= warn_lag:
        return STATUS_LAGGING
    return STATUS_SYNCED


def evaluate_consensus_lag(
    node_blocks: Mapping[str, Any],
    *,
    finalized_block: int,
    warn_lag: int = 6,
    fail_lag: int = 20,
) -> dict:
    """Classify each node as synced, lagging or stalled.

    ``node_blocks`` maps a node id to either its latest imported block (int or
    ``None`` when unknown) or a mapping with ``block`` and an optional ``role``
    (``"validator"`` or ``"miner"``).

    A node's lag is ``finalized_block - block``, floored at 0 (a best block
    ahead of finality is normal). Lag below ``warn_lag`` is synced, lag below
    ``fail_lag`` is lagging, anything else (or an unknown block) is stalled.

    Returns a dict with:
      - ``finalized_block`` / ``warn_lag`` / ``fail_lag``: the inputs.
      - ``status``: ``"ok"``, ``"warn"`` or ``"fail"`` for the worst node
        (``"ok"`` when there are no nodes).
      - ``node_count`` and ``synced`` / ``lagging`` / ``stalled``: sorted ids.
      - ``max_lag``: largest known lag, or ``None`` if no block is known.
      - ``by_role``: per-role status counts for validators and miners.
      - ``nodes``: per-node ``id``, ``role``, ``block``, ``lag`` and
        ``status``, sorted by id.
    """
    finalized_block = _non_negative_int(finalized_block, "finalized_block")
    warn_lag = _non_negative_int(warn_lag, "warn_lag")
    fail_lag = _non_negative_int(fail_lag, "fail_lag")
    if warn_lag < 1:
        raise ValueError("warn_lag must be at least 1")
    if fail_lag < warn_lag:
        raise ValueError("fail_lag must be >= warn_lag")
    if not isinstance(node_blocks, Mapping):
        raise ValueError("node_blocks must be a mapping of node id to block")

    nodes = []
    seen: set[str] = set()
    for raw_id, entry in node_blocks.items():
        node_id, role, block = _parse_node(raw_id, entry)
        if node_id in seen:
            raise ValueError(f"duplicate node id {node_id!r}")
        seen.add(node_id)
        lag = None if block is None else max(0, finalized_block - block)
        nodes.append(
            {
                "id": node_id,
                "role": role,
                "block": block,
                "lag": lag,
                "status": _classify(lag, warn_lag, fail_lag),
            }
        )
    nodes.sort(key=lambda n: n["id"])

    groups = {s: [n["id"] for n in nodes if n["status"] == s] for s in _STATUSES}
    by_role = {
        role: {
            s: sum(1 for n in nodes if n["role"] == role and n["status"] == s)
            for s in _STATUSES
        }
        for role in ROLES
    }
    worst = next((s for s in reversed(_STATUSES) if groups[s]), STATUS_SYNCED)
    known_lags = [n["lag"] for n in nodes if n["lag"] is not None]

    return {
        "finalized_block": finalized_block,
        "warn_lag": warn_lag,
        "fail_lag": fail_lag,
        "status": _OVERALL[worst],
        "node_count": len(nodes),
        "synced": groups[STATUS_SYNCED],
        "lagging": groups[STATUS_LAGGING],
        "stalled": groups[STATUS_STALLED],
        "max_lag": max(known_lags) if known_lags else None,
        "by_role": by_role,
        "nodes": nodes,
    }
