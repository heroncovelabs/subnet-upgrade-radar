"""Build a deterministic directed subnet dependency graph from declared edges.

Pure standard library (no third-party imports) and clock-free: the same edges
always produce byte-identical output regardless of the order in which they are
supplied.

Model
-----
A dependency is declared with :class:`SubnetEdge`: the ``source`` subnet
depends on the ``target`` subnet. ``source`` and ``target`` are non-empty
string subnet ids; ``label`` is an optional description of the dependency
itself. The graph is *directed* (``source`` -> ``target`` is distinct from
``target`` -> ``source``) and *simple*: edges sharing a ``(source, target)``
pair are the same dependency and are collapsed, so degree counts are never
inflated by repeats.

:func:`buildSubnetDependencyGraph` returns a :class:`SubnetDependencyGraph`
with:

* ``nodes`` -- the sorted tuple of subnet ids appearing in any edge;
* ``edges`` -- the sorted tuple of deduplicated declared edges;
* ``in_degree`` -- ``(subnet_id, count)`` pairs in node order, where ``count``
  is the number of distinct subnets that depend on it;
* ``out_degree`` -- ``(subnet_id, count)`` pairs in node order, where
  ``count`` is the number of distinct subnets it depends on;
* ``topological_order`` -- a deterministic topological order (ties broken by
  subnet id) when the graph is acyclic, otherwise an empty tuple;
* ``cycles`` -- the strongly connected components that form a cycle (more
  than one node, or a node with a self-loop), each a sorted tuple of subnet
  ids, in sorted component order;
* ``cycle_annotations`` -- ``(subnet_id, has_cycle)`` pairs in node order.

The report exports ``to_dict()`` and ``to_json()`` for serialisation. Malformed
input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SubnetEdge",
    "SubnetDependencyGraph",
    "buildSubnetDependencyGraph",
]


def _require_subnet_id(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{context} must be a non-empty string")
    return value


@dataclass(frozen=True, order=True)
class SubnetEdge:
    """A declared dependency: ``source`` depends on ``target``.

    A self-loop (``source == target``) is permitted and reported as a cycle.
    """

    source: str
    target: str
    label: str = ""

    def __post_init__(self) -> None:
        _require_subnet_id(self.source, "edge.source")
        _require_subnet_id(self.target, "edge.target")
        if not isinstance(self.label, str):
            raise TypeError("edge.label must be a string")

    @property
    def key(self) -> tuple[str, str]:
        """The ``(source, target)`` pair that identifies this dependency."""
        return (self.source, self.target)


def _validate_edges(edges: Iterable[SubnetEdge]) -> tuple[SubnetEdge, ...]:
    if isinstance(edges, (str, bytes)) or not isinstance(edges, Iterable):
        raise TypeError("edges must be an iterable of SubnetEdge instances")
    by_key: dict[tuple[str, str], SubnetEdge] = {}
    for edge in edges:
        if not isinstance(edge, SubnetEdge):
            raise TypeError("edges must contain SubnetEdge instances")
        # Edges sharing (source, target) are the same dependency; keeping one
        # canonical edge ensures each dependency is counted exactly once.
        by_key.setdefault(edge.key, edge)
    return tuple(sorted(by_key.values()))


def _find_cycles(
    node_ids: list[str], adjacency: Mapping[str, list[str]]
) -> tuple[tuple[str, ...], ...]:
    """Return cyclic strongly connected components via iterative Tarjan."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[tuple[str, ...]] = []

    for root in node_ids:
        if root in index:
            continue
        work = [(root, 0)]
        while work:
            node, child_pos = work.pop()
            if child_pos == 0:
                index[node] = lowlink[node] = len(index)
                stack.append(node)
                on_stack.add(node)
            children = adjacency[node]
            if child_pos < len(children):
                work.append((node, child_pos + 1))
                child = children[child_pos]
                if child not in index:
                    work.append((child, 0))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in adjacency[node]:
                    components.append(tuple(sorted(component)))
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
    return tuple(sorted(components))


def _topological_order(
    node_ids: list[str], adjacency: Mapping[str, list[str]]
) -> tuple[str, ...]:
    """Return a deterministic topological order (ties broken by subnet id)."""
    in_degree = {node_id: 0 for node_id in node_ids}
    for children in adjacency.values():
        for child in children:
            in_degree[child] += 1
    ready = [node_id for node_id, degree in in_degree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for child in adjacency[node]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                heapq.heappush(ready, child)
    return tuple(order)


@dataclass(frozen=True)
class SubnetDependencyGraph:
    """Deterministic directed subnet dependency graph."""

    nodes: tuple[str, ...]
    edges: tuple[SubnetEdge, ...]
    in_degree: tuple[tuple[str, int], ...]
    out_degree: tuple[tuple[str, int], ...]
    topological_order: tuple[str, ...] = ()
    cycles: tuple[tuple[str, ...], ...] = ()
    cycle_annotations: tuple[tuple[str, bool], ...] = ()

    @property
    def is_dag(self) -> bool:
        """``True`` when the graph has no directed cycle."""
        return not self.cycles

    def dependents_of(self, subnet_id: str) -> tuple[str, ...]:
        """Return the sorted subnet ids that depend on ``subnet_id``."""
        return tuple(sorted(edge.source for edge in self.edges if edge.target == subnet_id))

    def dependencies_of(self, subnet_id: str) -> tuple[str, ...]:
        """Return the sorted subnet ids that ``subnet_id`` depends on."""
        return tuple(sorted(edge.target for edge in self.edges if edge.source == subnet_id))

    def in_degree_of(self, subnet_id: str) -> int:
        """Return the number of distinct subnets that depend on ``subnet_id``."""
        for name, count in self.in_degree:
            if name == subnet_id:
                return count
        raise KeyError(subnet_id)

    def out_degree_of(self, subnet_id: str) -> int:
        """Return the number of distinct subnets that ``subnet_id`` depends on."""
        for name, count in self.out_degree:
            if name == subnet_id:
                return count
        raise KeyError(subnet_id)

    def annotation(self, subnet_id: str) -> str:
        """Return ``"cycle"`` or ``"acyclic"`` for a subnet id in the graph."""
        for name, has_cycle in self.cycle_annotations:
            if name == subnet_id:
                return "cycle" if has_cycle else "acyclic"
        raise KeyError(subnet_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [
                {"source": e.source, "target": e.target, "label": e.label}
                for e in self.edges
            ],
            "in_degree": {name: count for name, count in self.in_degree},
            "out_degree": {name: count for name, count in self.out_degree},
            "is_dag": self.is_dag,
            "topological_order": list(self.topological_order),
            "cycles": [list(cycle) for cycle in self.cycles],
            "cycle_annotations": [
                {"node": name, "in_cycle": flag}
                for name, flag in self.cycle_annotations
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def buildSubnetDependencyGraph(edges: Iterable[SubnetEdge]) -> SubnetDependencyGraph:
    """Build the directed subnet dependency graph declared by ``edges``.

    ``edges`` is an iterable of :class:`SubnetEdge`; the result does not
    depend on input ordering and duplicate ``(source, target)`` pairs are
    collapsed. Raises ``TypeError`` for non-``SubnetEdge`` input and
    ``ValueError`` for malformed subnet ids.
    """
    graph_edges = _validate_edges(edges)
    node_ids = sorted({edge.source for edge in graph_edges} | {edge.target for edge in graph_edges})

    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in graph_edges:
        adjacency[edge.source].append(edge.target)

    # ``graph_edges`` is already deduplicated by (source, target), so every
    # remaining edge contributes exactly one to each endpoint's degree.
    in_count = {node_id: 0 for node_id in node_ids}
    out_count = {node_id: 0 for node_id in node_ids}
    for edge in graph_edges:
        out_count[edge.source] += 1
        in_count[edge.target] += 1

    cycles = _find_cycles(node_ids, adjacency)
    cyclic_nodes = {node_id for cycle in cycles for node_id in cycle}

    return SubnetDependencyGraph(
        nodes=tuple(node_ids),
        edges=graph_edges,
        in_degree=tuple((node_id, in_count[node_id]) for node_id in node_ids),
        out_degree=tuple((node_id, out_count[node_id]) for node_id in node_ids),
        topological_order=() if cycles else _topological_order(node_ids, adjacency),
        cycles=cycles,
        cycle_annotations=tuple((node_id, node_id in cyclic_nodes) for node_id in node_ids),
    )
