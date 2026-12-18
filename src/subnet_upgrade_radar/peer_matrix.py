"""Peer version matrix: client-version distribution, spec consensus, and cluster flags.

Pure stdlib, deterministic output. Input is a sequence of peer snapshots, each a
mapping with optional keys ``peer_id``, ``client_version`` and ``spec_version``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

UNKNOWN_CLIENT = "unknown"


def _percent(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(100.0 * count / total, 2)


def _spec_sort_key(spec: Any) -> tuple:
    """Sort numerically when possible, otherwise by string form."""
    if isinstance(spec, bool):
        return (1, str(spec))
    if isinstance(spec, (int, float)):
        return (0, float(spec), "")
    return (1, 0.0, str(spec))


def _distribution(counter: Counter, total: int, key_sort) -> dict:
    """Build an ordered distribution: by count desc, then key asc."""
    keys = sorted(counter, key=lambda k: (-counter[k], key_sort(k)))
    return {
        str(k): {"count": counter[k], "percent": _percent(counter[k], total)}
        for k in keys
    }


def analyze_peer_versions(peer_snapshots: Iterable[Mapping[str, Any]]) -> dict:
    """Analyse peer snapshots for version distribution and consensus.

    Returns a dict with:
      - total_peers: number of snapshots
      - client_versions: {client_version: {"count", "percent"}} (percent of all peers)
      - spec_versions: {spec_version: {"count", "percent"}} (percent of peers reporting a spec)
      - majority_spec_version: spec held by the most peers (ties -> highest spec), or None
      - majority_share: percent of spec-reporting peers on the majority spec
      - has_strict_majority: True if majority holds more than 50% of spec-reporting peers
      - split_brain: True when several spec clusters exist and none holds a strict majority
      - outdated_clusters: list of spec clusters older than the majority spec
      - outdated_peers: sorted peer ids on outdated specs
      - flags: sorted list of flag strings ("split_brain", "outdated_cluster:<spec>")
    """
    snapshots = list(peer_snapshots or [])
    total = len(snapshots)

    client_counter: Counter = Counter()
    spec_counter: Counter = Counter()
    spec_peers: dict = {}

    for idx, snap in enumerate(snapshots):
        client = snap.get("client_version")
        client_counter[UNKNOWN_CLIENT if client is None else str(client)] += 1

        spec = snap.get("spec_version")
        if spec is None:
            continue
        spec_counter[spec] += 1
        peer_id = snap.get("peer_id")
        spec_peers.setdefault(spec, []).append(
            str(peer_id) if peer_id is not None else f"peer-{idx}"
        )

    spec_total = sum(spec_counter.values())
    client_versions = _distribution(client_counter, total, str)
    spec_versions = _distribution(spec_counter, total, _spec_sort_key)

    majority_spec = None
    majority_share = 0.0
    has_strict_majority = False
    outdated_clusters: list = []
    outdated_peers: list = []
    flags: list = []

    if spec_counter:
        # Highest spec first; max() keeps the first maximal item, so ties go to the highest spec.
        newest_first = sorted(spec_counter, key=_spec_sort_key, reverse=True)
        majority_spec = max(newest_first, key=lambda s: spec_counter[s])
        majority_count = spec_counter[majority_spec]
        majority_share = _percent(majority_count, spec_total)
        has_strict_majority = majority_count * 2 > spec_total

        majority_key = _spec_sort_key(majority_spec)
        for spec in sorted(spec_counter, key=_spec_sort_key):
            if _spec_sort_key(spec) < majority_key:
                outdated_clusters.append(
                    {
                        "spec_version": spec,
                        "count": spec_counter[spec],
                        "percent": _percent(spec_counter[spec], spec_total),
                    }
                )
                outdated_peers.extend(spec_peers[spec])
                flags.append(f"outdated_cluster:{spec}")

    split_brain = len(spec_counter) > 1 and not has_strict_majority
    if split_brain:
        flags.append("split_brain")
    flags.sort()

    return {
        "total_peers": total,
        "client_versions": client_versions,
        "spec_versions": spec_versions,
        "majority_spec_version": majority_spec,
        "majority_share": majority_share,
        "has_strict_majority": has_strict_majority,
        "split_brain": split_brain,
        "outdated_clusters": outdated_clusters,
        "outdated_peers": sorted(outdated_peers),
        "flags": flags,
    }
