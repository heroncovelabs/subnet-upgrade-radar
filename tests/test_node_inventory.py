import pytest

from subnet_upgrade_radar.node_inventory import evaluate_fleet_versions


def test_all_up_to_date():
    nodes = [
        {"id": "a", "spec_version": 506, "client_version": "1.2.0"},
        {"id": "b", "spec_version": 507, "client_version": "1.3.0"},
    ]
    out = evaluate_fleet_versions(nodes, target_spec_version=506, target_client_version="1.2.0")
    assert out["classes"]["up_to_date"] == ["a", "b"]
    assert out["readiness_pct"] == 100.0
    assert out["checklist"] == []
    assert out["total"] == 2


def test_lagging_spec_and_unreachable_sorted_checklist():
    nodes = [
        {"id": "z", "spec_version": 505},
        {"id": "m", "spec_version": 506},
        {"id": "c", "spec_version": None},
        {"id": "d", "spec_version": 507, "reachable": False},
    ]
    out = evaluate_fleet_versions(nodes, target_spec_version=506)
    assert out["classes"]["lagging_spec"] == ["z"]
    assert out["classes"]["unreachable"] == ["c", "d"]
    assert out["classes"]["up_to_date"] == ["m"]
    assert [e["node_id"] for e in out["checklist"]] == ["c", "d", "z"]
    assert out["readiness_pct"] == 25.0


def test_lagging_client_when_target_client_given():
    nodes = [
        {"id": "a", "spec_version": 506, "client_version": "1.1.9"},
        {"id": "b", "spec_version": 506},
        {"id": "c", "spec_version": 506, "client_version": "1.2.0"},
    ]
    out = evaluate_fleet_versions(nodes, target_spec_version=506, target_client_version="1.2.0")
    assert out["classes"]["lagging_client"] == ["a", "b"]
    assert out["classes"]["up_to_date"] == ["c"]
    assert out["readiness_pct"] == round(100 / 3, 2)
    assert all(e["category"] == "lagging_client" for e in out["checklist"])


def test_client_ignored_when_no_target_client():
    nodes = [{"id": "a", "spec_version": 506}]
    out = evaluate_fleet_versions(nodes, target_spec_version=506)
    assert out["classes"]["up_to_date"] == ["a"]


def test_spec_lag_takes_precedence_over_client_lag():
    nodes = [{"id": "a", "spec_version": 1, "client_version": "0.0.1"}]
    out = evaluate_fleet_versions(nodes, target_spec_version=2, target_client_version="9.9.9")
    assert out["classes"]["lagging_spec"] == ["a"]
    assert out["classes"]["lagging_client"] == []


def test_dotted_spec_version_compares_numerically():
    nodes = [{"id": "a", "spec_version": "1.10.0"}, {"id": "b", "spec_version": "1.9.9"}]
    out = evaluate_fleet_versions(nodes, target_spec_version="1.9.10")
    assert out["classes"]["up_to_date"] == ["a"]
    assert out["classes"]["lagging_spec"] == ["b"]


def test_empty_fleet():
    out = evaluate_fleet_versions([], target_spec_version=1)
    assert out["total"] == 0
    assert out["readiness_pct"] == 0.0
    assert out["checklist"] == []
    assert out["counts"] == {"up_to_date": 0, "lagging_spec": 0, "lagging_client": 0, "unreachable": 0}


def test_input_order_does_not_change_output():
    nodes = [
        {"id": "b", "spec_version": 1},
        {"id": "a", "spec_version": 2},
        {"id": "c", "spec_version": None},
    ]
    one = evaluate_fleet_versions(nodes, target_spec_version=2)
    two = evaluate_fleet_versions(list(reversed(nodes)), target_spec_version=2)
    assert one == two


def test_duplicate_id_rejected():
    nodes = [{"id": "a", "spec_version": 1}, {"id": "a", "spec_version": 1}]
    with pytest.raises(ValueError):
        evaluate_fleet_versions(nodes, target_spec_version=1)


def test_missing_id_rejected():
    with pytest.raises(ValueError):
        evaluate_fleet_versions([{"spec_version": 1}], target_spec_version=1)


def test_invalid_version_rejected():
    with pytest.raises(ValueError):
        evaluate_fleet_versions([{"id": "a", "spec_version": "abc"}], target_spec_version=1)
    with pytest.raises(ValueError):
        evaluate_fleet_versions([{"id": "a", "spec_version": 1}], target_spec_version=True)


def test_readiness_rounding():
    nodes = [{"id": str(i), "spec_version": 2 if i < 2 else 1} for i in range(3)]
    out = evaluate_fleet_versions(nodes, target_spec_version=2)
    assert out["readiness_pct"] == 66.67
