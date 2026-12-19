"""Subnet composition graph: model cross-subnet workflow DAGs.

Pure stdlib. A composed workflow chains subnets that each supply one layer of
capability (for example inference -> storage -> verification -> agent
orchestration). Each :class:`SubnetNode` is a supplier for its ``layer``; each
:class:`CompositionEdge` says the ``source`` node feeds the ``target`` node.

:func:`analyze_composition_graph` reports:

* cycles (strongly connected components with more than one node, or a node
  with a self-loop), each as a sorted tuple of node ids;
* a deterministic topological order when the graph is acyclic (ties broken by
  node id), otherwise an empty tuple;
* layer membership and single-supplier bottlenecks: layers with fewer than
  :data:`MIN_INTERCHANGEABLE_SUPPLIERS` interchangeable suppliers.

The analysis exports a deterministic JSON topology via ``to_json()`` and
:func:`render_mermaid_graph` renders a deterministic Mermaid flowchart.

Node ids and layers must be identifiers (``[A-Za-z_][A-Za-z0-9_]*``) so they
can be used verbatim in Mermaid. Malformed input raises ``TypeError`` or
``ValueError``.
"""

from __future__ import annotations

import heapq
import json
import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "MIN_INTERCHANGEABLE_SUPPLIERS",
    "CompositionAnalysis",
    "CompositionEdge",
    "LayerBottleneck",
    "SubnetNode",
    "analyze_composition_graph",
    "render_mermaid_graph",
]

MIN_INTERCHANGEABLE_SUPPLIERS = 2
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True, order=True)
class SubnetNode:
    id: str
    netuid: int
    layer: str
    name: str = ""


@dataclass(frozen=True, order=True)
class CompositionEdge:
    source: str
    target: str
    label: str = ""


@dataclass(frozen=True, order=True)
class LayerBottleneck:
    layer: str
    suppliers: tuple[str, ...]


@dataclass(frozen=True)
class CompositionAnalysis:
    nodes: tuple[SubnetNode, ...]
    edges: tuple[CompositionEdge, ...]
    layers: tuple[tuple[str, tuple[str, ...]], ...]
    cycles: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    topological_order: tuple[str, ...] = field(default_factory=tuple)
    bottlenecks: tuple[LayerBottleneck, ...] = field(default_factory=tuple)

    @property
    def is_dag(self) -> bool:
        return not self.cycles

    def to_dict(self) -> dict:
        return {
            "is_dag": self.is_dag,
            "nodes": [
                {"id": n.id, "netuid": n.netuid, "layer": n.layer, "name": n.name}
                for n in self.nodes
            ],
            "edges": [
                {"source": e.source, "target": e.target, "label": e.label}
                for e in self.edges
            ],
            "layers": {layer: list(ids) for layer, ids in self.layers},
            "cycles": [list(cycle) for cycle in self.cycles],
            "topological_order": list(self.topological_order),
            "bottlenecks": [
                {"layer": b.layer, "suppliers": list(b.suppliers)}
                for b in self.bottlenecks
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def _require_identifier(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must match [A-Za-z_][A-Za-z0-9_]*, got {value!r}")
    return value


def _validate_nodes(nodes: Iterable[SubnetNode]) -> tuple[SubnetNode, ...]:
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, SubnetNode):
            raise TypeError("nodes must contain SubnetNode instances")
        _require_identifier("node.id", node.id)
        _require_identifier(f"node[{node.id}].layer", node.layer)
        if isinstance(node.netuid, bool) or not isinstance(node.netuid, int):
            raise TypeError(f"node[{node.id}].netuid must be an integer")
        if node.netuid < 0:
            raise ValueError(f"node[{node.id}].netuid must be non-negative")
        if not isinstance(node.name, str):
            raise TypeError(f"node[{node.id}].name must be a string")
        if node.id in seen:
            raise ValueError(f"duplicate node id {node.id}")
        seen.add(node.id)
    return tuple(sorted(nodes))


def _validate_edges(
    edges: Iterable[CompositionEdge], node_ids: set[str]
) -> tuple[CompositionEdge, ...]:
    seen: set[tuple[str, str]] = set()
    for edge in edges:
        if not isinstance(edge, CompositionEdge):
            raise TypeError("edges must contain CompositionEdge instances")
        for role in ("source", "target"):
            endpoint = getattr(edge, role)
            if not isinstance(endpoint, str):
                raise TypeError(f"edge.{role} must be a string")
            if endpoint not in node_ids:
                raise ValueError(f"edge.{role} references unknown node {endpoint!r}")
        if not isinstance(edge.label, str):
            raise TypeError("edge.label must be a string")
        key = (edge.source, edge.target)
        if key in seen:
            raise ValueError(f"duplicate edge {edge.source} -> {edge.target}")
        seen.add(key)
    return tuple(sorted(edges))


def _find_cycles(
    node_ids: list[str], adjacency: dict[str, list[str]]
) -> tuple[tuple[str, ...], ...]:
    """Return cyclic strongly connected components (iterative Tarjan)."""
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
                component = []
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
    node_ids: list[str], adjacency: dict[str, list[str]]
) -> tuple[str, ...]:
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


def analyze_composition_graph(
    nodes: Iterable[SubnetNode], edges: Iterable[CompositionEdge]
) -> CompositionAnalysis:
    """Validate and analyze a cross-subnet composition graph."""
    sorted_nodes = _validate_nodes(list(nodes))
    node_ids = [node.id for node in sorted_nodes]
    sorted_edges = _validate_edges(list(edges), set(node_ids))

    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in sorted_edges:
        adjacency[edge.source].append(edge.target)

    layer_members: dict[str, list[str]] = {}
    for node in sorted_nodes:
        layer_members.setdefault(node.layer, []).append(node.id)
    layers = tuple((layer, tuple(ids)) for layer, ids in sorted(layer_members.items()))
    bottlenecks = tuple(
        LayerBottleneck(layer, ids)
        for layer, ids in layers
        if len(ids) < MIN_INTERCHANGEABLE_SUPPLIERS
    )

    cycles = _find_cycles(node_ids, adjacency)
    return CompositionAnalysis(
        nodes=sorted_nodes,
        edges=sorted_edges,
        layers=layers,
        cycles=cycles,
        topological_order=() if cycles else _topological_order(node_ids, adjacency),
        bottlenecks=bottlenecks,
    )


def _mermaid_text(text: str) -> str:
    return text.replace('"', "#quot;").replace("\n", " ")


def render_mermaid_graph(
    nodes: Iterable[SubnetNode], edges: Iterable[CompositionEdge]
) -> str:
    """Render a deterministic Mermaid flowchart grouped by layer.

    Nodes in bottleneck layers get the ``bottleneck`` class and edges inside a
    cycle are highlighted via ``linkStyle``.
    """
    analysis = analyze_composition_graph(nodes, edges)
    by_id = {node.id: node for node in analysis.nodes}
    lines = ["flowchart LR"]
    for layer, ids in analysis.layers:
        lines.append(f'    subgraph layer_{layer}["{layer}"]')
        for node_id in ids:
            node = by_id[node_id]
            title = _mermaid_text(node.name or node.id)
            lines.append(f'        {node_id}["{title} (SN{node.netuid})"]')
        lines.append("    end")

    cycle_of = {node_id: cycle for cycle in analysis.cycles for node_id in cycle}
    cyclic_links: list[str] = []
    for position, edge in enumerate(analysis.edges):
        arrow = f'-->|"{_mermaid_text(edge.label)}"|' if edge.label else "-->"
        lines.append(f"    {edge.source} {arrow} {edge.target}")
        cycle = cycle_of.get(edge.source)
        if cycle is not None and edge.target in cycle:
            cyclic_links.append(str(position))

    bottleneck_ids = [node_id for b in analysis.bottlenecks for node_id in b.suppliers]
    if bottleneck_ids:
        lines.append("    classDef bottleneck stroke:#d9534f,stroke-width:2px")
        lines.append(f"    class {','.join(sorted(bottleneck_ids))} bottleneck")
    if cyclic_links:
        lines.append(f"    linkStyle {','.join(cyclic_links)} stroke:#d9534f")
    return "\n".join(lines) + "\n"
