import json

import pytest

from subnet_upgrade_radar.capability_map.subnet_composition_graph import (
    CompositionEdge,
    LayerBottleneck,
    SubnetNode,
    analyze_composition_graph,
    render_mermaid_graph,
)


def _workflow():
    nodes = [
        SubnetNode("orchestrator", 20, "orchestration", "Agent Orchestrator"),
        SubnetNode("llm_a", 1, "inference", "Text Prompting"),
        SubnetNode("llm_b", 4, "inference", "Targon"),
        SubnetNode("store_a", 21, "storage", "FileTAO"),
        SubnetNode("store_b", 9, "storage"),
        SubnetNode("verifier", 2, "verification", "Proof Checker"),
    ]
    edges = [
        CompositionEdge("orchestrator", "llm_a", "prompt"),
        CompositionEdge("orchestrator", "llm_b", "prompt"),
        CompositionEdge("llm_a", "store_a"),
        CompositionEdge("llm_b", "store_b"),
        CompositionEdge("store_a", "verifier", "proof"),
        CompositionEdge("store_b", "verifier", "proof"),
    ]
    return nodes, edges


def test_happy_path_dag_analysis():
    nodes, edges = _workflow()
    analysis = analyze_composition_graph(nodes, edges)

    assert analysis.is_dag
    assert analysis.cycles == ()
    assert analysis.topological_order == (
        "orchestrator",
        "llm_a",
        "llm_b",
        "store_a",
        "store_b",
        "verifier",
    )
    assert analysis.layers == (
        ("inference", ("llm_a", "llm_b")),
        ("orchestration", ("orchestrator",)),
        ("storage", ("store_a", "store_b")),
        ("verification", ("verifier",)),
    )
    assert analysis.bottlenecks == (
        LayerBottleneck("orchestration", ("orchestrator",)),
        LayerBottleneck("verification", ("verifier",)),
    )


def test_analysis_is_independent_of_input_order():
    nodes, edges = _workflow()
    forward = analyze_composition_graph(nodes, edges)
    backward = analyze_composition_graph(list(reversed(nodes)), list(reversed(edges)))
    assert forward == backward
    assert forward.to_json() == backward.to_json()


def test_no_bottlenecks_when_every_layer_has_two_suppliers():
    nodes = [
        SubnetNode("a1", 1, "inference"),
        SubnetNode("a2", 2, "inference"),
        SubnetNode("b1", 3, "storage"),
        SubnetNode("b2", 4, "storage"),
    ]
    edges = [CompositionEdge("a1", "b1"), CompositionEdge("a2", "b2")]
    analysis = analyze_composition_graph(nodes, edges)
    assert analysis.bottlenecks == ()
    assert analysis.is_dag


def test_empty_graph():
    analysis = analyze_composition_graph([], [])
    assert analysis.is_dag
    assert analysis.nodes == ()
    assert analysis.layers == ()
    assert analysis.bottlenecks == ()
    assert analysis.topological_order == ()
    assert render_mermaid_graph([], []) == "flowchart LR\n"


def test_isolated_nodes_are_ordered_by_id():
    nodes = [SubnetNode("zeta", 3, "storage"), SubnetNode("alpha", 1, "storage")]
    analysis = analyze_composition_graph(nodes, [])
    assert analysis.topological_order == ("alpha", "zeta")
    assert analysis.bottlenecks == ()


def test_detects_simple_cycle():
    nodes, edges = _workflow()
    edges.append(CompositionEdge("verifier", "orchestrator", "feedback"))
    analysis = analyze_composition_graph(nodes, edges)

    assert not analysis.is_dag
    assert analysis.cycles == (
        ("llm_a", "llm_b", "orchestrator", "store_a", "store_b", "verifier"),
    )
    assert analysis.topological_order == ()


def test_detects_multiple_independent_cycles_and_self_loop():
    nodes = [
        SubnetNode("a", 1, "inference"),
        SubnetNode("b", 2, "inference"),
        SubnetNode("c", 3, "storage"),
        SubnetNode("d", 4, "storage"),
        SubnetNode("e", 5, "verification"),
        SubnetNode("f", 6, "verification"),
    ]
    edges = [
        CompositionEdge("a", "b"),
        CompositionEdge("b", "a"),
        CompositionEdge("b", "c"),
        CompositionEdge("c", "d"),
        CompositionEdge("d", "c"),
        CompositionEdge("e", "e"),
        CompositionEdge("e", "f"),
    ]
    analysis = analyze_composition_graph(nodes, edges)
    assert analysis.cycles == (("a", "b"), ("c", "d"), ("e",))
    assert analysis.topological_order == ()


def test_deep_chain_does_not_hit_recursion_limit():
    count = 3000
    nodes = [SubnetNode(f"n{i:05d}", i, "inference") for i in range(count)]
    edges = [
        CompositionEdge(f"n{i:05d}", f"n{i + 1:05d}") for i in range(count - 1)
    ]
    analysis = analyze_composition_graph(nodes, edges)
    assert analysis.is_dag
    assert len(analysis.topological_order) == count

    edges.append(CompositionEdge(f"n{count - 1:05d}", "n00000"))
    cyclic = analyze_composition_graph(nodes, edges)
    assert len(cyclic.cycles) == 1
    assert len(cyclic.cycles[0]) == count


def test_json_topology_export():
    nodes, edges = _workflow()
    payload = json.loads(analyze_composition_graph(nodes, edges).to_json())

    assert payload["is_dag"] is True
    assert [n["id"] for n in payload["nodes"]] == [
        "llm_a",
        "llm_b",
        "orchestrator",
        "store_a",
        "store_b",
        "verifier",
    ]
    assert payload["nodes"][0] == {
        "id": "llm_a",
        "netuid": 1,
        "layer": "inference",
        "name": "Text Prompting",
    }
    assert payload["edges"][0] == {"source": "llm_a", "target": "store_a", "label": ""}
    assert payload["layers"]["storage"] == ["store_a", "store_b"]
    assert payload["cycles"] == []
    assert payload["bottlenecks"] == [
        {"layer": "orchestration", "suppliers": ["orchestrator"]},
        {"layer": "verification", "suppliers": ["verifier"]},
    ]


def test_json_export_is_byte_stable():
    nodes, edges = _workflow()
    first = analyze_composition_graph(nodes, edges).to_json()
    second = analyze_composition_graph(nodes, edges).to_json()
    assert first == second
    assert first.endswith("}\n")


def test_render_mermaid_graph_exact_output():
    nodes, edges = _workflow()
    assert render_mermaid_graph(nodes, edges) == (
        "flowchart LR\n"
        '    subgraph layer_inference["inference"]\n'
        '        llm_a["Text Prompting (SN1)"]\n'
        '        llm_b["Targon (SN4)"]\n'
        "    end\n"
        '    subgraph layer_orchestration["orchestration"]\n'
        '        orchestrator["Agent Orchestrator (SN20)"]\n'
        "    end\n"
        '    subgraph layer_storage["storage"]\n'
        '        store_a["FileTAO (SN21)"]\n'
        '        store_b["store_b (SN9)"]\n'
        "    end\n"
        '    subgraph layer_verification["verification"]\n'
        '        verifier["Proof Checker (SN2)"]\n'
        "    end\n"
        "    llm_a --> store_a\n"
        "    llm_b --> store_b\n"
        '    orchestrator -->|"prompt"| llm_a\n'
        '    orchestrator -->|"prompt"| llm_b\n'
        '    store_a -->|"proof"| verifier\n'
        '    store_b -->|"proof"| verifier\n'
        "    classDef bottleneck stroke:#d9534f,stroke-width:2px\n"
        "    class orchestrator,verifier bottleneck\n"
    )


def test_render_mermaid_is_order_independent():
    nodes, edges = _workflow()
    assert render_mermaid_graph(nodes, edges) == render_mermaid_graph(
        list(reversed(nodes)), list(reversed(edges))
    )


def test_render_mermaid_highlights_cycle_edges():
    nodes = [
        SubnetNode("a", 1, "inference"),
        SubnetNode("b", 2, "inference"),
        SubnetNode("c", 3, "inference"),
    ]
    edges = [
        CompositionEdge("a", "b"),
        CompositionEdge("b", "a"),
        CompositionEdge("b", "c"),
    ]
    rendered = render_mermaid_graph(nodes, edges)
    assert rendered.endswith("    linkStyle 0,1 stroke:#d9534f\n")
    assert "classDef" not in rendered


def test_render_mermaid_escapes_quotes_in_names_and_labels():
    nodes = [
        SubnetNode("a", 1, "inference", 'Say "hi"'),
        SubnetNode("b", 2, "inference"),
    ]
    edges = [CompositionEdge("a", "b", 'the "fast"\npath')]
    rendered = render_mermaid_graph(nodes, edges)
    assert 'a["Say #quot;hi#quot; (SN1)"]' in rendered
    assert '-->|"the #quot;fast#quot; path"|' in rendered


@pytest.mark.parametrize(
    "nodes, edges, exc, message",
    [
        (
            [SubnetNode("a", 1, "inference"), SubnetNode("a", 2, "storage")],
            [],
            ValueError,
            "duplicate node id a",
        ),
        (
            [SubnetNode("a", 1, "inference")],
            [CompositionEdge("a", "missing")],
            ValueError,
            "unknown node 'missing'",
        ),
        (
            [SubnetNode("a", 1, "inference"), SubnetNode("b", 2, "inference")],
            [CompositionEdge("a", "b"), CompositionEdge("a", "b", "again")],
            ValueError,
            "duplicate edge a -> b",
        ),
        ([SubnetNode("bad id", 1, "inference")], [], ValueError, "node.id"),
        ([SubnetNode("a", 1, "agent-orchestration")], [], ValueError, "layer"),
        ([SubnetNode("a", -1, "inference")], [], ValueError, "non-negative"),
        ([SubnetNode("a", True, "inference")], [], TypeError, "netuid"),
        ([SubnetNode("a", "1", "inference")], [], TypeError, "netuid"),
        ([SubnetNode(1, 1, "inference")], [], TypeError, "node.id"),
        ([SubnetNode("a", 1, "inference", None)], [], TypeError, "name"),
        ([{"id": "a"}], [], TypeError, "SubnetNode"),
        ([SubnetNode("a", 1, "inference")], [("a", "a")], TypeError, "CompositionEdge"),
        (
            [SubnetNode("a", 1, "inference")],
            [CompositionEdge("a", "a", 5)],
            TypeError,
            "label",
        ),
        (
            [SubnetNode("a", 1, "inference")],
            [CompositionEdge(None, "a")],
            TypeError,
            "edge.source",
        ),
    ],
)
def test_rejects_malformed_input(nodes, edges, exc, message):
    with pytest.raises(exc, match=message):
        analyze_composition_graph(nodes, edges)
    with pytest.raises(exc, match=message):
        render_mermaid_graph(nodes, edges)


def test_accepts_generators():
    nodes, edges = _workflow()
    analysis = analyze_composition_graph(iter(nodes), (e for e in edges))
    assert analysis == analyze_composition_graph(nodes, edges)
