import json

import pytest

from subnet_upgrade_radar.subnet_dependency_graph_builder import (
    SubnetDependencyGraph,
    SubnetEdge,
    buildSubnetDependencyGraph,
)


def _edges():
    return [
        SubnetEdge("sn_orchestrator", "sn_llm", "prompt"),
        SubnetEdge("sn_llm", "sn_store"),
        SubnetEdge("sn_orchestrator", "sn_store"),
        SubnetEdge("sn_store", "sn_verifier", "proof"),
    ]


# --- happy path -----------------------------------------------------------


def test_dag_builds_nodes_edges_degrees_and_topological_order():
    graph = buildSubnetDependencyGraph(_edges())

    assert graph.nodes == ("sn_llm", "sn_orchestrator", "sn_store", "sn_verifier")
    assert graph.edges == (
        SubnetEdge("sn_llm", "sn_store"),
        SubnetEdge("sn_orchestrator", "sn_llm", "prompt"),
        SubnetEdge("sn_orchestrator", "sn_store"),
        SubnetEdge("sn_store", "sn_verifier", "proof"),
    )
    assert graph.in_degree == (
        ("sn_llm", 1),
        ("sn_orchestrator", 0),
        ("sn_store", 2),
        ("sn_verifier", 1),
    )
    assert graph.out_degree == (
        ("sn_llm", 1),
        ("sn_orchestrator", 2),
        ("sn_store", 1),
        ("sn_verifier", 0),
    )
    assert graph.is_dag
    assert graph.cycles == ()
    assert graph.topological_order == (
        "sn_orchestrator",
        "sn_llm",
        "sn_store",
        "sn_verifier",
    )
    assert graph.cycle_annotations == (
        ("sn_llm", False),
        ("sn_orchestrator", False),
        ("sn_store", False),
        ("sn_verifier", False),
    )


def test_empty_graph_is_a_clean_dag():
    graph = buildSubnetDependencyGraph([])

    assert graph == SubnetDependencyGraph(
        nodes=(),
        edges=(),
        in_degree=(),
        out_degree=(),
        topological_order=(),
        cycles=(),
        cycle_annotations=(),
    )
    assert graph.is_dag
    assert graph.to_dict() == {
        "nodes": [],
        "edges": [],
        "in_degree": {},
        "out_degree": {},
        "is_dag": True,
        "topological_order": [],
        "cycles": [],
        "cycle_annotations": [],
    }


def test_degrees_are_zero_for_isolated_leaf_and_root():
    graph = buildSubnetDependencyGraph([SubnetEdge("a", "b")])

    assert graph.in_degree == (("a", 0), ("b", 1))
    assert graph.out_degree == (("a", 1), ("b", 0))
    assert graph.topological_order == ("a", "b")


def test_dependencies_and_dependents_helpers():
    graph = buildSubnetDependencyGraph(_edges())

    assert graph.dependencies_of("sn_orchestrator") == ("sn_llm", "sn_store")
    assert graph.dependents_of("sn_store") == ("sn_llm", "sn_orchestrator")
    assert graph.dependencies_of("sn_verifier") == ()
    assert graph.dependents_of("sn_orchestrator") == ()


def test_direction_is_preserved_source_depends_on_target():
    graph = buildSubnetDependencyGraph([SubnetEdge("consumer", "provider")])

    assert graph.dependencies_of("consumer") == ("provider",)
    assert graph.dependents_of("provider") == ("consumer",)
    # The reverse edge is not implied.
    assert graph.dependencies_of("provider") == ()
    assert graph.dependents_of("consumer") == ()


def test_topological_order_ties_are_broken_lexically():
    edges = [
        SubnetEdge("zeta", "omega"),
        SubnetEdge("alpha", "omega"),
        SubnetEdge("beta", "omega"),
    ]
    graph = buildSubnetDependencyGraph(edges)

    # ``omega`` only becomes ready after all three dependents are emitted, and
    # the three ready roots come out in lexical order.
    assert graph.topological_order == ("alpha", "beta", "zeta", "omega")


def test_topological_order_places_every_dependency_before_its_dependent():
    graph = buildSubnetDependencyGraph(_edges())
    position = {node: index for index, node in enumerate(graph.topological_order)}

    for edge in graph.edges:
        assert position[edge.source] < position[edge.target]


# --- determinism ----------------------------------------------------------


def test_result_is_independent_of_input_order():
    forward = buildSubnetDependencyGraph(_edges())
    backward = buildSubnetDependencyGraph(list(reversed(_edges())))

    assert forward == backward
    assert forward.to_json() == backward.to_json()


def test_repeated_builds_are_byte_identical():
    first = buildSubnetDependencyGraph(_edges()).to_json()
    second = buildSubnetDependencyGraph(_edges()).to_json()

    assert first == second
    assert json.loads(first)["is_dag"] is True


def test_duplicate_edges_are_collapsed_and_do_not_inflate_degrees():
    edges = [
        SubnetEdge("a", "b", "rpc"),
        SubnetEdge("a", "b", "rpc"),
        SubnetEdge("a", "b", "other-label"),
    ]
    graph = buildSubnetDependencyGraph(edges)

    assert len(graph.edges) == 1
    assert graph.in_degree == (("a", 0), ("b", 1))
    assert graph.out_degree == (("a", 1), ("b", 0))
    assert graph.edges[0].label == "rpc"  # first declared label wins


def test_opposite_directions_are_distinct_edges():
    graph = buildSubnetDependencyGraph([SubnetEdge("a", "b"), SubnetEdge("b", "a")])

    assert graph.edges == (
        SubnetEdge("a", "b"),
        SubnetEdge("b", "a"),
    )
    assert graph.in_degree == (("a", 1), ("b", 1))
    assert graph.out_degree == (("a", 1), ("b", 1))


# --- cycles ---------------------------------------------------------------


def test_two_node_cycle_is_detected_and_annotated():
    graph = buildSubnetDependencyGraph([SubnetEdge("a", "b"), SubnetEdge("b", "a")])

    assert not graph.is_dag
    assert graph.topological_order == ()
    assert graph.cycles == (("a", "b"),)
    assert graph.cycle_annotations == (("a", True), ("b", True))
    assert graph.annotation("a") == "cycle"


def test_three_node_cycle_reports_member_set_sorted():
    graph = buildSubnetDependencyGraph(
        [SubnetEdge("c", "a"), SubnetEdge("a", "b"), SubnetEdge("b", "c")]
    )

    assert graph.cycles == (("a", "b", "c"),)
    assert not graph.is_dag
    assert graph.topological_order == ()


def test_self_loop_is_a_cycle():
    graph = buildSubnetDependencyGraph([SubnetEdge("solo", "solo")])

    assert graph.cycles == (("solo",),)
    assert not graph.is_dag
    assert graph.topological_order == ()
    assert graph.in_degree == (("solo", 1),)
    assert graph.out_degree == (("solo", 1),)
    assert graph.cycle_annotations == (("solo", True),)


def test_multiple_disjoint_cycles_are_listed_in_sorted_order():
    graph = buildSubnetDependencyGraph(
        [
            SubnetEdge("m", "n"),
            SubnetEdge("n", "m"),
            SubnetEdge("x", "y"),
            SubnetEdge("y", "x"),
        ]
    )

    assert graph.cycles == (("m", "n"), ("x", "y"))
    assert graph.is_dag is False


def test_graph_with_cycle_and_acyclic_tail_annotates_only_cycle_members():
    graph = buildSubnetDependencyGraph(
        [
            SubnetEdge("a", "b"),
            SubnetEdge("b", "a"),
            SubnetEdge("a", "tail"),
        ]
    )

    assert graph.cycles == (("a", "b"),)
    assert graph.cycles and graph.topological_order == ()
    assert graph.cycle_annotations == (("a", True), ("b", True), ("tail", False))
    assert graph.annotation("tail") == "acyclic"


def test_cycle_downstream_of_a_dag_is_still_a_cycle():
    graph = buildSubnetDependencyGraph(
        [
            SubnetEdge("root", "a"),
            SubnetEdge("a", "b"),
            SubnetEdge("b", "a"),
        ]
    )

    assert not graph.is_dag
    assert graph.cycles == (("a", "b"),)
    assert graph.topological_order == ()
    assert graph.cycle_annotations == (("a", True), ("b", True), ("root", False))


def test_annotation_rejects_unknown_node():
    graph = buildSubnetDependencyGraph([SubnetEdge("a", "b")])

    with pytest.raises(KeyError):
        graph.annotation("missing")


def test_degree_lookup_helpers():
    graph = buildSubnetDependencyGraph(_edges())

    assert graph.in_degree_of("sn_store") == 2
    assert graph.out_degree_of("sn_store") == 1
    assert graph.in_degree_of("sn_orchestrator") == 0
    assert graph.out_degree_of("sn_verifier") == 0
    with pytest.raises(KeyError):
        graph.in_degree_of("missing")
    with pytest.raises(KeyError):
        graph.out_degree_of("missing")


# --- serialisation --------------------------------------------------------


def test_to_dict_reports_degrees_mapping_and_serialises_cleanly():
    graph = buildSubnetDependencyGraph(_edges())
    payload = graph.to_dict()

    assert payload["nodes"] == ["sn_llm", "sn_orchestrator", "sn_store", "sn_verifier"]
    assert payload["in_degree"] == {
        "sn_llm": 1,
        "sn_orchestrator": 0,
        "sn_store": 2,
        "sn_verifier": 1,
    }
    assert payload["out_degree"] == {
        "sn_llm": 1,
        "sn_orchestrator": 2,
        "sn_store": 1,
        "sn_verifier": 0,
    }
    assert payload["topological_order"] == [
        "sn_orchestrator",
        "sn_llm",
        "sn_store",
        "sn_verifier",
    ]
    assert payload["cycles"] == []
    assert payload["cycle_annotations"] == [
        {"node": "sn_llm", "in_cycle": False},
        {"node": "sn_orchestrator", "in_cycle": False},
        {"node": "sn_store", "in_cycle": False},
        {"node": "sn_verifier", "in_cycle": False},
    ]


def test_to_json_round_trips_and_ends_with_newline():
    graph = buildSubnetDependencyGraph(
        [SubnetEdge("a", "b", "rpc"), SubnetEdge("b", "a")]
    )
    text = graph.to_json()

    assert text.endswith("\n")
    assert json.loads(text) == graph.to_dict()
    assert json.loads(text)["cycles"] == [["a", "b"]]
    assert json.loads(text)["is_dag"] is False


def test_to_json_is_sorted_and_stable():
    graph = buildSubnetDependencyGraph([SubnetEdge("b", "a"), SubnetEdge("c", "a")])
    text = graph.to_json()

    assert text == json.dumps(graph.to_dict(), indent=2, sort_keys=True) + "\n"


# --- validation and edge cases -------------------------------------------


@pytest.mark.parametrize("field", ["source", "target"])
def test_edge_endpoints_must_be_strings(field):
    kwargs = {"source": "a", "target": "b"}
    kwargs[field] = 123

    with pytest.raises(TypeError):
        SubnetEdge(**kwargs)


@pytest.mark.parametrize("field", ["source", "target"])
def test_edge_endpoints_must_be_non_empty(field):
    kwargs = {"source": "a", "target": "b"}
    kwargs[field] = ""

    with pytest.raises(ValueError):
        SubnetEdge(**kwargs)


def test_edge_label_must_be_a_string():
    with pytest.raises(TypeError):
        SubnetEdge("a", "b", label=None)


def test_edges_reject_non_edge_items():
    with pytest.raises(TypeError):
        buildSubnetDependencyGraph(["a->b"])
    with pytest.raises(TypeError):
        buildSubnetDependencyGraph([("a", "b")])


def test_edges_must_be_an_iterable():
    with pytest.raises(TypeError):
        buildSubnetDependencyGraph("not edges")


def test_edges_accepts_any_iterable_including_generator():
    graph = buildSubnetDependencyGraph(iter([SubnetEdge("a", "b")]))

    assert graph.nodes == ("a", "b")
    assert graph.topological_order == ("a", "b")


def test_unicode_and_symbol_subnet_ids_are_preserved_verbatim():
    edges = [SubnetEdge("sn-1/subnet", "sn_2.subnet", "label with spaces")]

    graph = buildSubnetDependencyGraph(edges)

    assert graph.nodes == ("sn-1/subnet", "sn_2.subnet")
    assert graph.edges == (SubnetEdge("sn-1/subnet", "sn_2.subnet", "label with spaces"),)
    assert graph.dependencies_of("sn-1/subnet") == ("sn_2.subnet",)


def test_subnet_edge_is_frozen_and_orderable():
    edge = SubnetEdge("a", "b")
    with pytest.raises(Exception):
        edge.source = "c"

    assert SubnetEdge("a", "b") < SubnetEdge("a", "c")
    assert SubnetEdge("a", "b") == SubnetEdge("a", "b")


def test_graph_is_frozen():
    graph = buildSubnetDependencyGraph([SubnetEdge("a", "b")])
    with pytest.raises(Exception):
        graph.nodes = ()


def test_disconnected_components_are_all_ordered():
    graph = buildSubnetDependencyGraph(
        [SubnetEdge("d", "e"), SubnetEdge("a", "b"), SubnetEdge("c", "d")]
    )

    assert graph.topological_order == ("a", "b", "c", "d", "e")
    assert graph.cycles == ()


def test_deep_chain_does_not_hit_recursion_limit():
    count = 3000
    edges = [SubnetEdge(f"n{i:05d}", f"n{i + 1:05d}") for i in range(count - 1)]
    graph = buildSubnetDependencyGraph(edges)

    assert graph.is_dag
    assert len(graph.nodes) == count
    assert graph.topological_order[0] == "n00000"
    assert graph.topological_order[-1] == f"n{count - 1:05d}"
    assert len(graph.topological_order) == count


def test_deep_cycle_does_not_hit_recursion_limit():
    count = 3000
    edges = [SubnetEdge(f"n{i:05d}", f"n{i + 1:05d}") for i in range(count - 1)]
    edges.append(SubnetEdge(f"n{count - 1:05d}", "n00000"))
    graph = buildSubnetDependencyGraph(edges)

    assert not graph.is_dag
    assert len(graph.cycles) == 1
    assert len(graph.cycles[0]) == count
    assert graph.topological_order == ()


def test_degree_totals_equal_edge_count():
    graph = buildSubnetDependencyGraph(_edges())

    assert sum(count for _, count in graph.in_degree) == len(graph.edges)
    assert sum(count for _, count in graph.out_degree) == len(graph.edges)
