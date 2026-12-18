from subnet_upgrade_radar.peer_matrix import analyze_peer_versions


def test_empty_input():
    result = analyze_peer_versions([])
    assert result["total_peers"] == 0
    assert result["client_versions"] == {}
    assert result["spec_versions"] == {}
    assert result["majority_spec_version"] is None
    assert result["majority_share"] == 0.0
    assert result["has_strict_majority"] is False
    assert result["split_brain"] is False
    assert result["outdated_clusters"] == []
    assert result["flags"] == []


def test_single_peer():
    result = analyze_peer_versions(
        [{"peer_id": "a", "client_version": "1.0.0", "spec_version": 505}]
    )
    assert result["client_versions"] == {"1.0.0": {"count": 1, "percent": 100.0}}
    assert result["majority_spec_version"] == 505
    assert result["majority_share"] == 100.0
    assert result["has_strict_majority"] is True
    assert result["split_brain"] is False
    assert result["flags"] == []


def test_client_distribution_percentages_and_order():
    peers = [
        {"peer_id": "a", "client_version": "1.2.0", "spec_version": 506},
        {"peer_id": "b", "client_version": "1.1.0", "spec_version": 506},
        {"peer_id": "c", "client_version": "1.2.0", "spec_version": 506},
        {"peer_id": "d", "spec_version": 506},
    ]
    result = analyze_peer_versions(peers)
    assert list(result["client_versions"]) == ["1.2.0", "1.1.0", "unknown"]
    assert result["client_versions"]["1.2.0"] == {"count": 2, "percent": 50.0}
    assert result["client_versions"]["1.1.0"] == {"count": 1, "percent": 25.0}
    assert result["client_versions"]["unknown"] == {"count": 1, "percent": 25.0}


def test_majority_spec_and_outdated_cluster_flagged():
    peers = [
        {"peer_id": "p1", "client_version": "1.2.0", "spec_version": 506},
        {"peer_id": "p2", "client_version": "1.2.0", "spec_version": 506},
        {"peer_id": "p3", "client_version": "1.2.0", "spec_version": 506},
        {"peer_id": "p4", "client_version": "1.1.0", "spec_version": 505},
    ]
    result = analyze_peer_versions(peers)
    assert result["majority_spec_version"] == 506
    assert result["majority_share"] == 75.0
    assert result["has_strict_majority"] is True
    assert result["split_brain"] is False
    assert result["outdated_peers"] == ["p4"]
    assert result["outdated_clusters"] == [
        {"spec_version": 505, "count": 1, "percent": 25.0}
    ]
    assert result["flags"] == ["outdated_cluster:505"]


def test_split_brain_without_strict_majority():
    peers = [
        {"peer_id": "a", "spec_version": 505},
        {"peer_id": "b", "spec_version": 505},
        {"peer_id": "c", "spec_version": 506},
        {"peer_id": "d", "spec_version": 506},
    ]
    result = analyze_peer_versions(peers)
    assert result["split_brain"] is True
    assert result["has_strict_majority"] is False
    # Tie on count: highest spec wins the majority slot.
    assert result["majority_spec_version"] == 506
    assert result["outdated_peers"] == ["a", "b"]
    assert result["flags"] == ["outdated_cluster:505", "split_brain"]


def test_tie_between_specs_is_deterministic_regardless_of_order():
    a = [
        {"peer_id": "x", "spec_version": 500},
        {"peer_id": "y", "spec_version": 501},
    ]
    b = list(reversed(a))
    assert analyze_peer_versions(a) == analyze_peer_versions(b)
    assert analyze_peer_versions(a)["majority_spec_version"] == 501


def test_missing_spec_excluded_from_consensus():
    peers = [
        {"peer_id": "a", "client_version": "1.0"},
        {"peer_id": "b", "client_version": "1.0", "spec_version": 506},
    ]
    result = analyze_peer_versions(peers)
    assert result["total_peers"] == 2
    assert result["spec_versions"] == {"506": {"count": 1, "percent": 50.0}}
    assert result["majority_spec_version"] == 506
    assert result["majority_share"] == 100.0
    assert result["split_brain"] is False


def test_missing_peer_id_gets_stable_placeholder():
    peers = [
        {"spec_version": 505},
        {"spec_version": 506},
        {"spec_version": 506},
    ]
    result = analyze_peer_versions(peers)
    assert result["outdated_peers"] == ["peer-0"]


def test_string_spec_versions_supported():
    peers = [
        {"peer_id": "a", "spec_version": "v2"},
        {"peer_id": "b", "spec_version": "v2"},
        {"peer_id": "c", "spec_version": "v1"},
    ]
    result = analyze_peer_versions(peers)
    assert result["majority_spec_version"] == "v2"
    assert result["outdated_peers"] == ["c"]
    assert result["flags"] == ["outdated_cluster:v1"]


def test_output_is_deterministic():
    peers = [
        {"peer_id": "b", "client_version": "2", "spec_version": 507},
        {"peer_id": "a", "client_version": "1", "spec_version": 506},
        {"peer_id": "c", "client_version": "2", "spec_version": 507},
    ]
    assert analyze_peer_versions(peers) == analyze_peer_versions(list(peers))
