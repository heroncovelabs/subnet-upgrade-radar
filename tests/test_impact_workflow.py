from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.impact_workflow import DEFAULT_TEMPO, run_upgrade_impact_report

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

BEFORE = {
    "spec_version": 505,
    "pallets": {
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights"],
            "storage": {"SubnetEmissionWeights": "Vec<u16>"},
        }
    },
}
AFTER = {
    "spec_version": 506,
    "pallets": {
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights_v2"],
            "storage": {"SubnetEmissionWeights": "Vec<u64>"},
        }
    },
}
READY_NODES = [{"id": "val-b", "spec_version": 506}, {"id": "val-a", "spec_version": 506}]


def _benign_pair():
    before = {"spec_version": 100, "pallets": {"Sub": {"calls": ["a", "b"], "storage": {"X": "u16"}}}}
    after = {"spec_version": 101, "pallets": {"Sub": {"calls": ["a", "b", "c"], "storage": {"X": "u16"}}}}
    return before, after


def _run(before=BEFORE, after=AFTER, *, nodes=READY_NODES, netuids=(1,), block=1000, now=NOW):
    return run_upgrade_impact_report(
        before, after, subnet_nodes=nodes, netuids=netuids, current_block=block, now_utc=now
    )


def test_benign_upgrade_with_ready_fleet_is_go():
    before, after = _benign_pair()
    nodes = [{"id": "n1", "spec_version": 101}, {"id": "n2", "spec_version": 101}]
    report = _run(before, after, nodes=nodes)

    assert report["verdict"] == "go"
    assert report["reasons"] == []
    assert report["from_spec_version"] == 100
    assert report["to_spec_version"] == 101
    assert report["breaking_calls"] == []
    assert report["storage_migrations"] == []
    assert report["runtime_diff"]["breaking"] is False
    assert report["call_index_shifts"] == []
    assert report["fleet"]["readiness_pct"] == 100.0
    assert report["rollback"]["reversible"] is True
    # Block 1000 with tempo 360: next epoch at 1080, i.e. 80 blocks * 12 s.
    row = report["watch_matrix"]["subnets"][0]
    assert row["next_epoch_block"] == 1080
    assert row["tempo"] == DEFAULT_TEMPO
    assert row["risk_flags"] == ["runtime_upgrade_pending"]
    assert report["next_epoch_utc"] == (NOW + timedelta(seconds=960)).isoformat()
    assert report["generated_at"] == "2026-12-18T12:00:00+00:00"
    assert report["risk"]["score"] == 20
    assert report["risk"]["severity"] == "low"


def test_breaking_upgrade_collects_every_component():
    report = _run(netuids=[3, 1])

    assert report["breaking_calls"] == ["SubtensorModule.sudo_set_subnet_emission_weights"]
    assert report["storage_migrations"] == ["SubtensorModule.SubnetEmissionWeights"]
    assert [s["kind"] for s in report["call_index_shifts"]] == ["index_reused"]
    assert report["runtime_diff"]["summary"] == {"breaking": 2, "info": 1}

    factors = {f["name"]: f["points"] for f in report["risk"]["factors"]}
    assert factors == {"breaking_calls": 8, "storage_migrations": 6, "lead_time": 20, "active_subnets": 0}
    assert report["risk"]["severity"] == "medium"

    rows = report["watch_matrix"]["subnets"]
    assert [r["netuid"] for r in rows] == [1, 3]
    assert all(r["risk_level"] == "critical" and r["breaking_changes"] == 2 for r in rows)

    rollback = report["rollback"]
    assert rollback["current_release"] == "v505.0.0"
    assert rollback["target_release"] == "v506.0.0"
    assert rollback["verdict"] == "irreversible"

    assert report["verdict"] == "caution"
    assert report["reasons"] == [
        {"level": "caution", "source": "risk_scorer", "message": "upgrade risk is medium (score 34/100)"},
        {
            "level": "caution",
            "source": "rollback_plan",
            "message": "1 irreversible storage migration(s); rollback requires a snapshot restore",
        },
    ]


def test_unreachable_and_lagging_nodes_hold_the_upgrade():
    nodes = [
        {"id": "a", "spec_version": 506},
        {"id": "b", "spec_version": 505},
        {"id": "c", "spec_version": 506, "reachable": False},
    ]
    report = _run(nodes=nodes)

    assert report["verdict"] == "hold"
    assert report["fleet"]["classes"]["lagging_spec"] == ["b"]
    assert report["fleet"]["classes"]["unreachable"] == ["c"]
    messages = {(r["level"], r["message"]) for r in report["reasons"]}
    assert ("hold", "1 node(s) unreachable") in messages
    assert ("caution", "1 node(s) below target spec_version 506") in messages


def test_empty_fleet_holds():
    before, after = _benign_pair()
    report = _run(before, after, nodes=[])
    assert report["verdict"] == "hold"
    assert report["reasons"] == [
        {"level": "hold", "source": "node_inventory", "message": "no subnet nodes were inventoried"}
    ]


def test_critical_risk_holds():
    calls = [f"call_{i}" for i in range(6)]
    storage = {f"Item{i}": "u16" for i in range(5)}
    before = {"spec_version": 1, "pallets": {"P": {"calls": calls, "storage": storage}}}
    after = {"spec_version": 2, "pallets": {"P": {"calls": [], "storage": {k: "u32" for k in storage}}}}
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 2}])

    assert len(report["breaking_calls"]) == 6
    assert report["risk"]["severity"] == "critical"
    assert report["verdict"] == "hold"
    assert report["reasons"][0]["source"] == "risk_scorer"


def test_removed_pallet_breaks_all_of_its_calls():
    before = {"spec_version": 1, "pallets": {"Keep": {"calls": ["k"]}, "Gone": {"calls": ["x", "y"]}}}
    after = {"spec_version": 2, "pallets": {"Keep": {"calls": ["k"]}}}
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 2}])
    assert report["breaking_calls"] == ["Gone.x", "Gone.y"]


def test_pallet_reorder_is_caught_by_call_index():
    before = {"spec_version": 1, "pallets": {"A": {"calls": ["a"]}, "B": {"calls": ["b"]}}}
    after = {"spec_version": 2, "pallets": {"B": {"calls": ["b"]}, "A": {"calls": ["a"]}}}
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 2}])
    assert report["runtime_diff"]["changes"] == []
    assert report["breaking_calls"] == ["A.a", "B.b"]


def test_no_monitored_subnets_assumes_no_lead_time():
    before, after = _benign_pair()
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 101}], netuids=[])
    assert report["watch_matrix"]["subnet_count"] == 0
    assert report["next_epoch_utc"] is None
    lead = next(f for f in report["risk"]["factors"] if f["name"] == "lead_time")
    assert lead["value"] == 0.0
    assert lead["points"] == 20


def test_subnet_mappings_override_tempo_and_long_lead_time():
    before, after = _benign_pair()
    netuids = [{"netuid": 7, "tempo": 99, "name": "alpha"}, {"netuid": 2, "tempo": 7200}]
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 101}], netuids=netuids, block=0)
    rows = report["watch_matrix"]["subnets"]
    assert [(r["netuid"], r["tempo"], r["name"]) for r in rows] == [(2, 7200, None), (7, 99, "alpha")]
    assert report["watch_matrix"]["summary"]["next_epoch_netuid"] == 7
    assert report["next_epoch_utc"] == (NOW + timedelta(seconds=99 * 12)).isoformat()


def test_non_utc_now_is_normalized():
    before, after = _benign_pair()
    now = datetime(2026, 12, 18, 14, 0, tzinfo=timezone(timedelta(hours=2)))
    report = _run(before, after, nodes=[{"id": "n", "spec_version": 101}], now=now)
    assert report["generated_at"] == "2026-12-18T12:00:00+00:00"


def test_report_is_deterministic_and_order_independent():
    first = _run(nodes=READY_NODES, netuids=[1, 3])
    second = _run(nodes=list(reversed(READY_NODES)), netuids=[3, 1])
    assert first == second


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"now": datetime(2026, 12, 18)}, "now_utc"),
        ({"now": "2026-12-18T00:00:00Z"}, "now_utc"),
        ({"block": -1}, "current_block"),
        ({"block": True}, "current_block"),
        ({"netuids": "1"}, "netuids"),
        ({"netuids": {1: {}}}, "netuids"),
        ({"before": {"pallets": {}}}, "before_meta"),
        ({"after": {"spec_version": "506"}}, "after_meta"),
        ({"netuids": [1, 1]}, "duplicate netuid"),
        ({"nodes": [{"spec_version": 506}]}, "id"),
    ],
)
def test_invalid_inputs_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _run(**kwargs)
