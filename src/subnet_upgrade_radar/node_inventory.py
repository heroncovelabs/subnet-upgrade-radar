"""Fleet version inventory: classify nodes against target spec/client versions.

Pure stdlib. Output is deterministic: node lists and checklist are sorted by
node id, and percentages are rounded to two decimals.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

__all__ = ["evaluate_fleet_versions"]

CATEGORIES = ("up_to_date", "lagging_spec", "lagging_client", "unreachable")

_ACTIONS = {
    "unreachable": "restore connectivity and re-check the node",
    "lagging_spec": "upgrade runtime to target spec_version",
    "lagging_client": "upgrade client binary to target client_version",
}


def _version_key(value: Any) -> tuple:
    """Turn an int or dotted string such as '1.2.3' into a comparable tuple."""
    if isinstance(value, bool):
        raise ValueError(f"invalid version: {value!r}")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        try:
            return tuple(int(p) for p in value.strip().split("."))
        except ValueError as exc:
            raise ValueError(f"invalid version: {value!r}") from exc
    raise ValueError(f"invalid version: {value!r}")


def _fmt(key: tuple) -> str:
    return ".".join(str(p) for p in key)


def _is_unreachable(node: Mapping[str, Any]) -> bool:
    if node.get("reachable") is False:
        return True
    return node.get("spec_version") is None


def _classify(node: Mapping[str, Any], target_spec: tuple, target_client: tuple | None) -> tuple[str, str]:
    """Return (category, reason) for a single node."""
    if _is_unreachable(node):
        return "unreachable", "node did not respond"
    if _version_key(node["spec_version"]) < target_spec:
        return "lagging_spec", f"spec_version {node['spec_version']} < target {_fmt(target_spec)}"
    if target_client is not None:
        client = node.get("client_version")
        if client is None or _version_key(client) < target_client:
            return "lagging_client", f"client_version {client} < target {_fmt(target_client)}"
    return "up_to_date", ""


def evaluate_fleet_versions(
    nodes: Iterable[Mapping[str, Any]],
    *,
    target_spec_version: Any,
    target_client_version: Any = None,
) -> dict:
    """Classify fleet nodes and compute readiness.

    Each node is a mapping with keys:
      - ``id`` (required, non-empty): unique node identifier
      - ``spec_version`` (int or dotted str; None means unknown)
      - ``client_version`` (optional int or dotted str)
      - ``reachable`` (optional bool, default True)

    A node is ``unreachable`` when ``reachable`` is False or spec_version is None.
    Otherwise it is ``lagging_spec`` if its spec version is below the target,
    else ``lagging_client`` if a target client version is given and the node's
    client version is missing or below it, else ``up_to_date``.

    Returns a dict with ``total``, ``counts``, ``classes`` (sorted node ids per
    category), ``readiness_pct`` (share of up_to_date nodes as a percentage,
    rounded to 2 decimals; 0.0 for an empty fleet) and ``checklist`` (sorted
    entries for every non-ready node).
    """
    target_spec = _version_key(target_spec_version)
    target_client = None if target_client_version is None else _version_key(target_client_version)

    seen: set[str] = set()
    classes: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    checklist: list[dict] = []

    for node in nodes:
        if not isinstance(node, Mapping) or not node.get("id"):
            raise ValueError("every node must be a mapping with a non-empty 'id'")
        node_id = str(node["id"])
        if node_id in seen:
            raise ValueError(f"duplicate node id: {node_id}")
        seen.add(node_id)

        category, reason = _classify(node, target_spec, target_client)
        classes[category].append(node_id)
        if category != "up_to_date":
            checklist.append(
                {"node_id": node_id, "category": category, "action": _ACTIONS[category], "reason": reason}
            )

    for ids in classes.values():
        ids.sort()
    checklist.sort(key=lambda e: (e["node_id"], e["category"]))

    total = len(seen)
    up = len(classes["up_to_date"])
    readiness = round(100.0 * up / total, 2) if total else 0.0

    return {
        "total": total,
        "counts": {c: len(classes[c]) for c in CATEGORIES},
        "classes": classes,
        "readiness_pct": readiness,
        "checklist": checklist,
    }
