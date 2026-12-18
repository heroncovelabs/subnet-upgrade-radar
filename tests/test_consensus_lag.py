import pytest

from subnet_upgrade_radar.consensus_lag import evaluate_consensus_lag


def test_all_nodes_synced():
    res = evaluate_consensus_lag({"v1": 1000, "m1": 998}, finalized_block=1000)
    assert res["status"] == "ok"
    assert res["synced"] == ["m1", "v1"]
    assert res["lagging"] == []
    assert res["stalled"] == []
    assert res["node_count"] == 2
    assert res["max_lag"] == 2


def test_mixed_classification_and_node_details():
    res = evaluate_consensus_lag(
        {
            "val-a": {"block": 1000, "role": "validator"},
            "val-b": {"block": 990, "role": "validator"},
            "miner-a": {"block": 975, "role": "miner"},
        },
        finalized_block=1000,
    )
    assert res["status"] == "fail"
    assert res["synced"] == ["val-a"]
    assert res["lagging"] == ["val-b"]
    assert res["stalled"] == ["miner-a"]
    assert res["max_lag"] == 25
    assert res["nodes"] == [
        {"id": "miner-a", "role": "miner", "block": 975, "lag": 25, "status": "stalled"},
        {"id": "val-a", "role": "validator", "block": 1000, "lag": 0, "status": "synced"},
        {"id": "val-b", "role": "validator", "block": 990, "lag": 10, "status": "lagging"},
    ]
    assert res["by_role"] == {
        "validator": {"synced": 1, "lagging": 1, "stalled": 0},
        "miner": {"synced": 0, "lagging": 0, "stalled": 1},
    }


def test_lagging_only_yields_warn():
    res = evaluate_consensus_lag({"a": 990, "b": 1000}, finalized_block=1000)
    assert res["status"] == "warn"
    assert res["lagging"] == ["a"]


@pytest.mark.parametrize(
    "block, expected",
    [(95, "synced"), (94, "lagging"), (81, "lagging"), (80, "stalled")],
)
def test_threshold_boundaries_are_inclusive(block, expected):
    res = evaluate_consensus_lag({"n": block}, finalized_block=100)
    assert res["nodes"][0]["status"] == expected


def test_custom_thresholds():
    res = evaluate_consensus_lag(
        {"a": 99, "b": 98, "c": 97}, finalized_block=100, warn_lag=2, fail_lag=3
    )
    assert (res["synced"], res["lagging"], res["stalled"]) == (["a"], ["b"], ["c"])


def test_equal_thresholds_skip_lagging():
    res = evaluate_consensus_lag(
        {"a": 96, "b": 95}, finalized_block=100, warn_lag=5, fail_lag=5
    )
    assert res["synced"] == ["a"]
    assert res["stalled"] == ["b"]


def test_node_ahead_of_finalized_has_zero_lag():
    res = evaluate_consensus_lag({"a": 1003}, finalized_block=1000)
    assert res["nodes"][0]["lag"] == 0
    assert res["synced"] == ["a"]


def test_unknown_block_is_stalled():
    res = evaluate_consensus_lag(
        {"a": None, "b": {"role": "miner"}}, finalized_block=10
    )
    assert res["stalled"] == ["a", "b"]
    assert res["max_lag"] is None
    assert res["nodes"][0]["lag"] is None
    assert res["by_role"]["miner"]["stalled"] == 1


def test_empty_input():
    res = evaluate_consensus_lag({}, finalized_block=0)
    assert res["status"] == "ok"
    assert res["node_count"] == 0
    assert res["nodes"] == []
    assert res["max_lag"] is None


def test_output_is_independent_of_input_order():
    data = {"z": 50, "a": 100, "m": 90}
    reversed_data = dict(reversed(list(data.items())))
    assert evaluate_consensus_lag(data, finalized_block=100) == evaluate_consensus_lag(
        reversed_data, finalized_block=100
    )


def test_role_omitted_is_none_and_not_counted():
    res = evaluate_consensus_lag({"a": {"block": 5}}, finalized_block=5)
    assert res["nodes"][0]["role"] is None
    assert res["by_role"]["validator"] == {"synced": 0, "lagging": 0, "stalled": 0}


def test_ids_are_stripped_and_duplicates_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_consensus_lag({"a": 1, " a ": 1}, finalized_block=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"finalized_block": -1},
        {"finalized_block": True},
        {"finalized_block": 1.5},
        {"finalized_block": 10, "warn_lag": 0},
        {"finalized_block": 10, "warn_lag": 6, "fail_lag": 5},
        {"finalized_block": 10, "fail_lag": -1},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        evaluate_consensus_lag({"a": 1}, **kwargs)


@pytest.mark.parametrize(
    "node_blocks",
    [
        {"a": -1},
        {"a": "100"},
        {"a": False},
        {"a": {"block": 1, "role": "observer"}},
        {"": 1},
        {7: 1},
    ],
)
def test_invalid_nodes_rejected(node_blocks):
    with pytest.raises(ValueError):
        evaluate_consensus_lag(node_blocks, finalized_block=10)


def test_non_mapping_input_rejected():
    with pytest.raises(ValueError):
        evaluate_consensus_lag([("a", 1)], finalized_block=10)
