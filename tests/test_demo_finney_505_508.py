import pytest

from subnet_upgrade_radar.demo_finney_505_508 import (
    AFTER_SPEC,
    BEFORE_SPEC,
    build_finney_505_to_508_fixture,
    run_finney_demo,
)
from subnet_upgrade_radar.finney_fixtures import get_builtin_snapshot, verify_builtin_integrity


def test_fixture_uses_pinned_builtin_snapshots():
    fixture = build_finney_505_to_508_fixture()
    assert fixture["network"] == "finney"
    assert fixture["before"] == get_builtin_snapshot(505)
    assert fixture["after"] == get_builtin_snapshot(508)
    pinned = verify_builtin_integrity()
    assert fixture["snapshot_sha256"] == {"505": pinned[505], "508": pinned[508]}


def test_fixture_is_fresh_copy_each_call():
    first = build_finney_505_to_508_fixture()
    first["before"]["pallets"].clear()
    first["nodes"].append({"id": "intruder"})
    second = build_finney_505_to_508_fixture()
    assert second["before"]["pallets"]
    assert len(second["nodes"]) == 5


def test_default_demo_reports_every_breaking_change():
    result = run_finney_demo()
    assert (result["before_spec"], result["after_spec"]) == (BEFORE_SPEC, AFTER_SPEC)
    assert [(c["kind"], c["item"]) for c in result["changes"]] == [
        ("call_removed", "sudo_set_owner_cut_enabled"),
        ("call_removed", "sudo_set_subnet_emission_weights"),
        ("storage_type_changed", "MinerEmissionFloor"),
        ("storage_removed", "OwnerCutEnabled"),
        ("storage_type_changed", "SubnetEmissionWeights"),
    ]
    assert all(c["severity"] == "breaking" for c in result["changes"])


def test_default_demo_report_includes_every_finney_migration_step():
    report = run_finney_demo()["report"]
    assert report["breaking"] is True
    assert report["summary"] == {"breaking": 5, "info": 0}
    assert [r["rule_id"] for r in report["migration_guidance"]] == [
        "FINNEY-506-EMISSION-WEIGHTS-U64",
        "FINNEY-507-EMISSION-WEIGHTS-V2-CALL",
        "FINNEY-508-MINER-VALIDATOR-FLOORS",
    ]
    guidance = {c["item"]: c["guidance"] for c in report["changes"]}
    assert guidance["SubnetEmissionWeights"] == ["FINNEY-506-EMISSION-WEIGHTS-U64"]
    assert guidance["OwnerCutEnabled"] == []


def test_default_demo_markdown_summarizes_upgrade():
    markdown = run_finney_demo()["markdown"]
    assert markdown.startswith("# Finney runtime migration report: spec 505 -> 508\n")
    assert "- Breaking changes: 5" in markdown
    assert "**FINNEY-508-MINER-VALIDATOR-FLOORS** (507 -> 508)" in markdown


def test_default_demo_risk_score():
    risk = run_finney_demo()["risk"]
    assert risk["score"] == 61
    assert risk["severity"] == "high"
    assert {f["name"]: f["value"] for f in risk["factors"]} == {
        "breaking_calls": 2,
        "storage_migrations": 3,
        "lead_time": 48,
        "active_subnets": 64,
    }


def test_default_demo_rollout_keeps_quorum():
    rollout = run_finney_demo()["rollout"]
    assert rollout["quorum"] == 3
    assert rollout["waves"] == [
        ["finney-validator-01", "finney-validator-02"],
        ["finney-validator-03", "finney-validator-04"],
        ["finney-validator-05"],
    ]
    assert rollout["total_duration_s"] == 900


def test_demo_is_reproducible():
    first = run_finney_demo()
    second = run_finney_demo(build_finney_505_to_508_fixture())
    assert first == second
    assert len(first["digest"]) == 64


def test_identical_snapshots_yield_no_changes():
    fixture = build_finney_505_to_508_fixture()
    fixture["after"] = get_builtin_snapshot(505)
    fixture["after"]["spec_version"] = 508
    del fixture["snapshot_sha256"]
    result = run_finney_demo(fixture)
    assert result["changes"] == []
    assert result["report"]["breaking"] is False
    assert "No compatibility changes detected." in result["markdown"]
    assert result["risk"]["factors"][0]["points"] == 0


def test_partial_range_only_applies_matching_guidance():
    fixture = build_finney_505_to_508_fixture()
    fixture["after"] = get_builtin_snapshot(506)
    del fixture["snapshot_sha256"]
    result = run_finney_demo(fixture)
    assert result["after_spec"] == 506
    assert [r["rule_id"] for r in result["report"]["migration_guidance"]] == [
        "FINNEY-506-EMISSION-WEIGHTS-U64",
    ]


def test_long_lead_time_lowers_risk():
    fixture = build_finney_505_to_508_fixture()
    fixture["upgrade_event"]["lead_time_hours"] = 336
    assert run_finney_demo(fixture)["risk"]["score"] == 49


def test_tampered_snapshot_is_rejected():
    fixture = build_finney_505_to_508_fixture()
    fixture["after"]["pallets"]["SubtensorModule"]["calls"].append("backdoor")
    with pytest.raises(ValueError, match="spec 508 does not match its pinned SHA-256"):
        run_finney_demo(fixture)


def test_backwards_spec_range_is_rejected():
    fixture = build_finney_505_to_508_fixture()
    fixture["before"], fixture["after"] = fixture["after"], fixture["before"]
    with pytest.raises(ValueError, match="must be newer"):
        run_finney_demo(fixture)


@pytest.mark.parametrize("key", ["before", "after", "upgrade_event", "nodes", "rollout"])
def test_missing_key_is_rejected(key):
    fixture = build_finney_505_to_508_fixture()
    del fixture[key]
    with pytest.raises(ValueError, match=f"missing required keys: {key}"):
        run_finney_demo(fixture)


@pytest.mark.parametrize("bad", [[], "finney", 505])
def test_non_mapping_fixture_is_rejected(bad):
    with pytest.raises(ValueError, match="fixture must be a mapping"):
        run_finney_demo(bad)


@pytest.mark.parametrize("spec", [None, "505", True])
def test_non_integer_spec_version_is_rejected(spec):
    fixture = build_finney_505_to_508_fixture()
    fixture["before"]["spec_version"] = spec
    with pytest.raises(ValueError, match="integer spec_version"):
        run_finney_demo(fixture)


def test_invalid_upgrade_event_is_rejected():
    fixture = build_finney_505_to_508_fixture()
    fixture["upgrade_event"]["lead_time_hours"] = -1
    with pytest.raises(ValueError, match="lead_time_hours"):
        run_finney_demo(fixture)


def test_fleet_too_small_for_quorum_is_rejected():
    fixture = build_finney_505_to_508_fixture()
    fixture["nodes"] = fixture["nodes"][:2]
    with pytest.raises(ValueError, match="preserving quorum"):
        run_finney_demo(fixture)
