import pytest

from subnet_upgrade_radar.chain_fork_guard import detect_chain_divergence


def test_all_nodes_agree():
    result = detect_chain_divergence(
        {
            "b": [{"height": 2, "hash": "h2"}, {"height": 1, "hash": "h1"}],
            "a": [{"height": 1, "hash": "h1"}, {"height": 2, "hash": "h2"}],
        }
    )

    assert result["status"] == "ok"
    assert result["node_count"] == 2
    assert result["best_tip"] == 2
    assert result["common_height"] == 2
    assert result["common_heights"] == [1, 2]
    assert result["forked"] is False
    assert result["divergences"] == []
    assert result["stale_nodes"] == []
    assert result["empty_nodes"] == []
    assert result["nodes"] == [
        {
            "id": "a",
            "header_count": 2,
            "tip_height": 2,
            "tip_hash": "h2",
            "lag": 0,
            "stale": False,
            "status": "ok",
        },
        {
            "id": "b",
            "header_count": 2,
            "tip_height": 2,
            "tip_hash": "h2",
            "lag": 0,
            "stale": False,
            "status": "ok",
        },
    ]


def test_stale_tip_sets_lag_node_status_and_overall_warn():
    result = detect_chain_divergence(
        {
            "a": [(1, "h1"), (2, "h2")],
            "b": [(1, "h1")],
        }
    )

    assert result["status"] == "warn"
    assert result["best_tip"] == 2
    assert result["common_height"] == 1
    assert result["stale_nodes"] == ["b"]
    assert result["nodes"][0]["lag"] == 0
    assert result["nodes"][0]["status"] == "ok"
    assert result["nodes"][1] == {
        "id": "b",
        "header_count": 1,
        "tip_height": 1,
        "tip_hash": "h1",
        "lag": 1,
        "stale": True,
        "status": "stale",
    }


def test_fork_at_highest_compared_height_is_consensus_split():
    result = detect_chain_divergence(
        {
            "a": [(1, "h1"), (2, "hash-a")],
            "b": [(1, "h1"), (2, "hash-b")],
        }
    )

    assert result["status"] == "fail"
    assert result["forked"] is True
    assert result["fork_height"] == 2
    assert result["forked_heights"] == [2]
    assert result["divergent_heights"] == [2]
    assert result["divergences"] == [
        {
            "height": 2,
            "hashes": {"hash-a": ["a"], "hash-b": ["b"]},
            "groups": [["a"], ["b"]],
        }
    ]
    assert list(result["divergences"][0]["hashes"]) == ["hash-a", "hash-b"]
    assert result["consensus_split"] is True
    assert result["split_height"] == 2
    assert result["split_groups"] == [["a"], ["b"]]


def test_fork_that_reconverges_warns_without_consensus_split():
    result = detect_chain_divergence(
        {
            "a": [(1, "h1"), (2, "a2"), (3, "h3")],
            "b": [(1, "h1"), (2, "b2"), (3, "h3")],
        }
    )

    assert result["status"] == "warn"
    assert result["forked"] is True
    assert result["fork_height"] == 2
    assert result["forked_heights"] == [2]
    assert result["common_height"] == 3
    assert result["common_heights"] == [1, 2, 3]
    assert result["consensus_split"] is False
    assert result["split_height"] is None
    assert result["split_groups"] == []


def test_three_way_consensus_split_orders_largest_group_first():
    result = detect_chain_divergence(
        {
            "c": [(4, "h4"), (5, "z-majority")],
            "b": [(4, "h4"), (5, "a-minority")],
            "a": [(4, "h4"), (5, "z-majority")],
        }
    )

    assert result["status"] == "fail"
    assert result["split_height"] == 5
    assert result["split_groups"] == [["a", "c"], ["b"]]
    assert result["divergences"][0]["groups"] == [["a", "c"], ["b"]]
    assert result["divergences"][0]["hashes"] == {
        "a-minority": ["b"],
        "z-majority": ["a", "c"],
    }


def test_disjoint_height_ranges_have_no_common_height_but_detect_stale():
    result = detect_chain_divergence(
        {
            "a": [(1, "a1"), (2, "a2")],
            "b": [(3, "b3"), (4, "b4")],
        }
    )

    assert result["common_heights"] == []
    assert result["common_height"] is None
    assert result["forked"] is False
    assert result["consensus_split"] is False
    assert result["best_tip"] == 4
    assert result["stale_nodes"] == ["a"]
    assert result["nodes"][0]["lag"] == 2
    assert result["status"] == "warn"


def test_empty_input_has_neutral_result_and_exact_output_keys():
    assert detect_chain_divergence({}) == {
        "status": "ok",
        "node_count": 0,
        "best_tip": None,
        "common_height": None,
        "common_heights": [],
        "forked": False,
        "fork_height": None,
        "forked_heights": [],
        "divergent_heights": [],
        "divergences": [],
        "consensus_split": False,
        "split_height": None,
        "split_groups": [],
        "stale_nodes": [],
        "empty_nodes": [],
        "nodes": [],
        "fork_detected": False,
        "is_forked": False,
        "forks": [],
        "stale_tips": [],
        "tips": {},
    }


def test_aliases_mirror_canonical_values_and_copy_lists():
    result = detect_chain_divergence(
        {
            "c": [(1, "h1")],
            "a": [(1, "h1"), (2, "a2")],
            "b": [(1, "h1"), (2, "b2")],
        }
    )

    assert result["forked"] is True
    assert result["stale_nodes"] == ["c"]
    assert result["fork_detected"] is result["forked"]
    assert result["is_forked"] is result["forked"]
    assert result["forks"] == result["divergences"]
    assert result["forks"] is not result["divergences"]
    assert result["stale_tips"] == result["stale_nodes"]
    assert result["stale_tips"] is not result["stale_nodes"]
    assert result["tips"] == {"a": 2, "b": 2, "c": 1}
    assert list(result["tips"]) == ["a", "b", "c"]

    result["forks"].clear()
    result["stale_tips"].clear()
    assert len(result["divergences"]) == 1
    assert result["stale_nodes"] == ["c"]


def test_node_with_empty_headers_is_unknown_and_warns():
    result = detect_chain_divergence({"empty": [], "live": [(4, "h4")]})

    assert result["status"] == "warn"
    assert result["best_tip"] == 4
    assert result["common_heights"] == []
    assert result["common_height"] is None
    assert result["empty_nodes"] == ["empty"]
    assert result["stale_nodes"] == []
    assert result["nodes"][0] == {
        "id": "empty",
        "header_count": 0,
        "tip_height": None,
        "tip_hash": None,
        "lag": None,
        "stale": False,
        "status": "unknown",
    }


def test_single_node_is_ok_and_common_height_equals_tip():
    result = detect_chain_divergence({"only": [(2, "h2"), (5, "h5")]})

    assert result["status"] == "ok"
    assert result["best_tip"] == 5
    assert result["common_heights"] == [2, 5]
    assert result["common_height"] == 5
    assert result["nodes"][0]["tip_height"] == 5
    assert result["forked"] is False
    assert result["consensus_split"] is False


def test_result_is_independent_of_node_and_header_order():
    headers = {
        "z": [(1, "h1"), (2, "z2"), (4, "h4")],
        "a": [(1, "h1"), (2, "a2"), (3, "h3")],
        "m": [(1, "h1"), (2, "z2"), (4, "h4")],
    }
    reversed_headers = {
        node_id: list(reversed(node))
        for node_id, node in reversed(list(headers.items()))
    }

    assert detect_chain_divergence(headers) == detect_chain_divergence(reversed_headers)


def test_all_accepted_input_forms_and_aliases_are_equivalent():
    expected = detect_chain_divergence(
        {"node": [{"height": 7, "hash": " h "}]}
    )
    variants = [
        {"node": ((7, " h "),)},
        {"node": {7: " h "}},
        {"node": {"headers": [{"height": 7, "hash": " h "}]}},
        {"node": {"blocks": [{"height": 7, "hash": " h "}]}},
        {"node": {"height": 7, "hash": " h "}},
        {"node": [{"number": 7, "block_hash": " h "}]},
        {"node": [{"block_number": 7, "blockHash": " h "}]},
        {"node": [{"blockNumber": 7, "blockHash": " h "}]},
        {"node": {"block": 7, "hash": " h "}},
    ]

    for variant in variants:
        assert detect_chain_divergence(variant) == expected
    assert expected["nodes"][0]["tip_hash"] == "h"


def test_duplicate_height_and_same_hash_is_deduplicated():
    result = detect_chain_divergence(
        {
            "node": [
                {"height": 4, "hash": "h4"},
                {"number": 4, "blockHash": " h4 "},
                (4, "h4"),
            ]
        }
    )

    assert result["nodes"][0]["header_count"] == 1
    assert result["nodes"][0]["tip_height"] == 4
    assert result["nodes"][0]["tip_hash"] == "h4"


def test_conflicting_duplicate_height_raises_value_error():
    with pytest.raises(ValueError, match="conflicting"):
        detect_chain_divergence({"node": [(4, "h4"), (4, "other")]})


def test_node_ids_are_stripped_and_duplicates_after_stripping_are_rejected():
    result = detect_chain_divergence({" node ": {"height": 0, "hash": "h0"}})
    assert result["nodes"][0]["id"] == "node"

    with pytest.raises(ValueError, match="duplicate"):
        detect_chain_divergence({"node": [], " node ": []})


def test_hash_comparison_is_exact_and_case_sensitive():
    result = detect_chain_divergence({"a": [(1, "Hash")], "b": [(1, "hash")]})

    assert result["forked"] is True
    assert list(result["divergences"][0]["hashes"]) == ["Hash", "hash"]


@pytest.mark.parametrize(
    "node_headers, expected_exception",
    [
        ([], TypeError),
        ({"": []}, ValueError),
        ({"   ": []}, ValueError),
        ({7: []}, ValueError),
        ({"node": [{"hash": "h"}]}, ValueError),
        ({"node": [{"height": 1}]}, ValueError),
        ({"node": [{"height": True, "hash": "h"}]}, ValueError),
        ({"node": [{"height": -1, "hash": "h"}]}, ValueError),
        ({"node": [{"height": 1.0, "hash": "h"}]}, ValueError),
        ({"node": [{"height": 1, "hash": 7}]}, ValueError),
        ({"node": [{"height": 1, "hash": "  "}]}, ValueError),
        ({"node": "not-a-header-container"}, TypeError),
        ({"node": [(1, "h1"), (1, "h2")]}, ValueError),
    ],
)
def test_invalid_inputs_are_rejected(node_headers, expected_exception):
    with pytest.raises(expected_exception):
        detect_chain_divergence(node_headers)
