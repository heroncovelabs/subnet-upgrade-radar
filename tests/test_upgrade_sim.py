import pytest

from subnet_upgrade_radar.upgrade_sim import simulate_rolling_upgrade


def test_single_wave_per_node_when_headroom_allows_one_each():
    plan = simulate_rolling_upgrade(["n1", "n2", "n3"])
    # 3 nodes -> quorum 2 -> headroom 1, max_unavailable default 1
    assert plan["waves"] == [["n1"], ["n2"], ["n3"]]
    assert plan["wave_count"] == 3
    assert plan["total_duration_s"] == 180
    assert plan["quorum"] == 2
    assert plan["effective_max_unavailable"] == 1


def test_batches_respect_max_unavailable():
    nodes = [f"n{i}" for i in range(10)]
    plan = simulate_rolling_upgrade(nodes, max_unavailable=2, step_duration_s=30)
    assert plan["quorum"] == 6
    assert plan["effective_max_unavailable"] == 2
    assert plan["waves"][0] == ["n0", "n1"]
    assert plan["wave_count"] == 5
    assert plan["total_duration_s"] == 150
    assert all(len(w) <= 2 for w in plan["waves"])


def test_max_unavailable_capped_by_quorum_headroom():
    nodes = [f"n{i}" for i in range(5)]  # quorum 3, headroom 2
    plan = simulate_rolling_upgrade(nodes, max_unavailable=4)
    assert plan["effective_max_unavailable"] == 2
    assert plan["waves"] == [["n0", "n1"], ["n2", "n3"], ["n4"]]


def test_every_node_appears_exactly_once():
    nodes = [f"node-{i:02d}" for i in range(7)]
    plan = simulate_rolling_upgrade(nodes, max_unavailable=2)
    flat = [n for w in plan["waves"] for n in w]
    assert sorted(flat) == sorted(nodes)
    assert len(flat) == len(set(flat))


def test_quorum_never_broken_during_any_wave():
    nodes = [f"n{i}" for i in range(9)]
    plan = simulate_rolling_upgrade(nodes, max_unavailable=3)
    quorum = plan["quorum"]
    for wave in plan["waves"]:
        assert len(nodes) - len(wave) >= quorum


def test_input_order_does_not_change_plan():
    a = simulate_rolling_upgrade(["b", "a", "c"])
    b = simulate_rolling_upgrade(["c", "b", "a"])
    assert a == b
    assert a["waves"][0] == ["a"]


def test_mapping_nodes_use_id_key():
    plan = simulate_rolling_upgrade([{"id": "y"}, {"id": "x"}, {"id": "z"}])
    assert plan["waves"] == [["x"], ["y"], ["z"]]


def test_empty_nodes_yield_empty_plan():
    plan = simulate_rolling_upgrade([])
    assert plan["waves"] == []
    assert plan["wave_count"] == 0
    assert plan["total_duration_s"] == 0
    assert plan["node_count"] == 0


def test_zero_step_duration_gives_zero_total():
    plan = simulate_rolling_upgrade(["a", "b", "c"], step_duration_s=0)
    assert plan["total_duration_s"] == 0
    assert plan["wave_count"] == 3


def test_float_step_duration_supported():
    plan = simulate_rolling_upgrade(["a", "b", "c"], step_duration_s=1.5)
    assert plan["total_duration_s"] == pytest.approx(4.5)


def test_single_node_cannot_be_upgraded_without_losing_quorum():
    with pytest.raises(ValueError):
        simulate_rolling_upgrade(["only"])


def test_two_nodes_cannot_be_upgraded_without_losing_quorum():
    with pytest.raises(ValueError):
        simulate_rolling_upgrade(["a", "b"])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        simulate_rolling_upgrade(["a", "a", "b"])


def test_invalid_max_unavailable_rejected():
    for bad in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            simulate_rolling_upgrade(["a", "b", "c"], max_unavailable=bad)


def test_negative_step_duration_rejected():
    with pytest.raises(ValueError):
        simulate_rolling_upgrade(["a", "b", "c"], step_duration_s=-1)


def test_invalid_node_ids_rejected():
    with pytest.raises(ValueError):
        simulate_rolling_upgrade(["a", "", "c"])
    with pytest.raises(ValueError):
        simulate_rolling_upgrade([{"name": "x"}, "b", "c"])
