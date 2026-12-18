"""Deterministic, stdlib-only, offline comparison of pre-collected block headers.

``node_headers`` maps a node id to headers collected from that RPC endpoint. Each
node value may be a sequence of header mappings, a single header mapping, a
mapping with a ``headers`` or ``blocks`` sequence, a ``{height: hash}`` mapping,
or a sequence of ``(height, hash)`` pairs. Header mappings use the first present
height key from ``height``, ``number``, ``block_number``, ``blockNumber`` and
``block``, and the first present hash key from ``hash``, ``block_hash`` and
``blockHash``.

Node ids must be non-empty strings and are stripped; ids that collide after
stripping are rejected. Heights must be non-negative ints (not bools). Hashes
must be non-empty strings and are stripped and compared exactly, without case
folding. Repeated heights with the same hash are deduplicated, while conflicting
hashes raise ``ValueError``. Invalid containers, including plain strings and
bytes, raise ``TypeError``. No network I/O is performed.

Returns a dict with:
  - ``status``: ``"fail"`` for a consensus split, otherwise ``"warn"`` for any
    fork, stale node or empty node, and ``"ok"`` otherwise.
  - ``node_count``: number of input nodes.
  - ``best_tip``: highest known tip height, or ``None``.
  - ``common_heights`` / ``common_height``: sorted heights present in every
    node, and their maximum or ``None``.
  - ``forked`` / ``fork_height``: whether any compared height has multiple
    hashes, and the first such height or ``None``.
  - ``forked_heights`` / ``divergent_heights``: ascending divergent heights.
  - ``divergences``: ascending entries with ``height``, ``hashes`` and
    ``groups``. ``hashes`` maps each hash to sorted node ids; ``groups``
    contains those id lists ordered by decreasing size, then hash.
  - ``consensus_split`` / ``split_height`` / ``split_groups``: whether the
    highest compared height is divergent, that height or ``None``, and its
    ordered groups or an empty list.
  - ``stale_nodes`` / ``empty_nodes``: sorted ids below ``best_tip`` and sorted
    ids without headers, respectively.
  - ``nodes``: entries sorted by id with ``id``, ``header_count``,
    ``tip_height``, ``tip_hash``, ``lag``, ``stale`` and ``status``. Node status
    is ``"unknown"`` without a tip, ``"stale"`` when stale, else ``"ok"``.
  - ``fork_detected`` / ``is_forked``: aliases of ``forked``.
  - ``forks``: a list-copy alias of ``divergences``.
  - ``stale_tips``: a list-copy alias of ``stale_nodes``.
  - ``tips``: node id to tip height (or ``None``), inserted in sorted id order.

All canonical output collections are deterministic and independent of input
mapping and per-node header order.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["detect_chain_divergence"]

_HEIGHT_KEYS = ("height", "number", "block_number", "blockNumber", "block")
_HASH_KEYS = ("hash", "block_hash", "blockHash")


def _header_values(header: Any) -> tuple[Any, Any]:
    if isinstance(header, Mapping):
        height_key = next((key for key in _HEIGHT_KEYS if key in header), None)
        if height_key is None:
            raise ValueError("header is missing a height")
        hash_key = next((key for key in _HASH_KEYS if key in header), None)
        if hash_key is None:
            raise ValueError("header is missing a hash")
        return header[height_key], header[hash_key]

    if isinstance(header, (str, bytes, bytearray)) or not isinstance(header, Sequence):
        raise TypeError("each header must be a mapping or a (height, hash) pair")
    if len(header) != 2:
        raise ValueError("header pairs must contain exactly a height and a hash")
    return header[0], header[1]


def _add_header(headers: dict[int, str], header: Any) -> None:
    height, block_hash = _header_values(header)
    if isinstance(height, bool) or not isinstance(height, int):
        raise ValueError("header height must be an int")
    if height < 0:
        raise ValueError("header height must be non-negative")
    if not isinstance(block_hash, str) or not block_hash.strip():
        raise ValueError("header hash must be a non-empty string")
    block_hash = block_hash.strip()

    previous = headers.get(height)
    if previous is not None and previous != block_hash:
        raise ValueError(f"conflicting hashes for height {height}")
    headers[height] = block_hash


def _normalise_sequence(headers: Any) -> dict[int, str]:
    if isinstance(headers, (str, bytes, bytearray)) or not isinstance(headers, Sequence):
        raise TypeError("headers must be a sequence")
    normalised: dict[int, str] = {}
    for header in headers:
        _add_header(normalised, header)
    return normalised


def _normalise_headers(value: Any) -> dict[int, str]:
    if isinstance(value, Mapping):
        if not value:
            return {}
        if "headers" in value:
            return _normalise_sequence(value["headers"])
        if "blocks" in value:
            return _normalise_sequence(value["blocks"])
        if all(isinstance(height, int) for height in value):
            normalised: dict[int, str] = {}
            for header in value.items():
                _add_header(normalised, header)
            return normalised
        return _normalise_sequence([value])

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError("node headers must be a mapping or a sequence")
    return _normalise_sequence(value)


def _divergence_at(height: int, nodes: Mapping[str, Mapping[int, str]]) -> dict | None:
    by_hash: dict[str, list[str]] = {}
    for node_id in sorted(nodes):
        block_hash = nodes[node_id].get(height)
        if block_hash is not None:
            by_hash.setdefault(block_hash, []).append(node_id)

    if len(by_hash) < 2:
        return None
    hashes = {block_hash: by_hash[block_hash] for block_hash in sorted(by_hash)}
    groups = [
        hashes[block_hash]
        for block_hash in sorted(hashes, key=lambda value: (-len(hashes[value]), value))
    ]
    return {"height": height, "hashes": hashes, "groups": groups}


def detect_chain_divergence(node_headers) -> dict:
    """Compare normalized headers and report forks, splits, and stale endpoints.

    ``node_headers`` maps endpoint ids to any supported pre-collected header
    representation. Returned collections are sorted so equivalent inputs always
    produce equal results.
    """
    if not isinstance(node_headers, Mapping):
        raise TypeError("node_headers must be a mapping")

    nodes: dict[str, dict[int, str]] = {}
    for raw_id, value in node_headers.items():
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("node ids must be non-empty strings")
        node_id = raw_id.strip()
        if node_id in nodes:
            raise ValueError(f"duplicate node id {node_id!r}")
        nodes[node_id] = _normalise_headers(value)

    tips = {node_id: max(headers) if headers else None for node_id, headers in nodes.items()}
    best_tip = max((tip for tip in tips.values() if tip is not None), default=None)

    common_heights: list[int] = []
    if nodes:
        common = set(next(iter(nodes.values())))
        for headers in nodes.values():
            common.intersection_update(headers)
        common_heights = sorted(common)

    all_heights: set[int] = set()
    for headers in nodes.values():
        all_heights.update(headers)
    compared_heights = sorted(
        height
        for height in all_heights
        if sum(height in headers for headers in nodes.values()) >= 2
    )

    divergences = []
    for height in compared_heights:
        divergence = _divergence_at(height, nodes)
        if divergence is not None:
            divergences.append(divergence)
    divergence_by_height = {entry["height"]: entry for entry in divergences}
    forked_heights = [entry["height"] for entry in divergences]
    forked = bool(forked_heights)

    highest_compared = compared_heights[-1] if compared_heights else None
    consensus_split = forked and highest_compared in divergence_by_height
    split_height = highest_compared if consensus_split else None
    split_groups = (
        [group.copy() for group in divergence_by_height[split_height]["groups"]]
        if consensus_split
        else []
    )

    stale_nodes = sorted(
        node_id
        for node_id, tip in tips.items()
        if tip is not None and best_tip is not None and tip < best_tip
    )
    stale = set(stale_nodes)
    empty_nodes = sorted(node_id for node_id, headers in nodes.items() if not headers)

    node_entries = []
    for node_id in sorted(nodes):
        headers = nodes[node_id]
        tip = tips[node_id]
        is_stale = node_id in stale
        node_entries.append(
            {
                "id": node_id,
                "header_count": len(headers),
                "tip_height": tip,
                "tip_hash": headers[tip] if tip is not None else None,
                "lag": best_tip - tip if tip is not None and best_tip is not None else None,
                "stale": is_stale,
                "status": "unknown" if tip is None else ("stale" if is_stale else "ok"),
            }
        )

    if consensus_split:
        status = "fail"
    elif forked or stale_nodes or empty_nodes:
        status = "warn"
    else:
        status = "ok"

    return {
        "status": status,
        "node_count": len(nodes),
        "best_tip": best_tip,
        "common_height": common_heights[-1] if common_heights else None,
        "common_heights": common_heights,
        "forked": forked,
        "fork_height": forked_heights[0] if forked else None,
        "forked_heights": forked_heights,
        "divergent_heights": forked_heights.copy(),
        "divergences": divergences,
        "consensus_split": consensus_split,
        "split_height": split_height,
        "split_groups": split_groups,
        "stale_nodes": stale_nodes,
        "empty_nodes": empty_nodes,
        "nodes": node_entries,
        "fork_detected": forked,
        "is_forked": forked,
        "forks": divergences.copy(),
        "stale_tips": stale_nodes.copy(),
        "tips": {node_id: tips[node_id] for node_id in sorted(tips)},
    }
