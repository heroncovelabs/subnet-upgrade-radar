import json

import pytest

from subnet_upgrade_radar import MetadataChange, diff_runtime_metadata
from subnet_upgrade_radar.migration_checklist import (
    PHASES,
    ROLES,
    build_migration_checklist,
    render_checklist_markdown,
)
from subnet_upgrade_radar.sdk_scan import SdkFinding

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
    "spec_version": 507,
    "pallets": {
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights_v2"],
            "storage": {"SubnetEmissionWeights": "Vec<u64>"},
        }
    },
}
FINDING = SdkFinding(
    rule_id="SDK001", severity="breaking", relpath="owner/emit.py", line=12,
    message="Legacy extrinsic.", migration_hint="Use sudo_set_subnet_emission_weights_v2.",
)


def _actions(checklist, role, phase):
    return [step["action"] for step in checklist["roles"][role][phase]]


def _build():
    return build_migration_checklist(505, 507, diff_runtime_metadata(BEFORE, AFTER), [FINDING])


def test_groups_every_role_and_phase():
    checklist = _build()
    assert list(checklist["roles"]) == list(ROLES)
    for role in ROLES:
        assert list(checklist["roles"][role]) == list(PHASES)
        for phase in PHASES:
            steps = checklist["roles"][role][phase]
            assert steps, (role, phase)
            for step in steps:
                assert isinstance(step["action"], str) and step["action"]
                assert step["refs"] == sorted(step["refs"])


def test_summary_and_breaking_flag():
    checklist = _build()
    assert checklist["before_spec"] == 505
    assert checklist["after_spec"] == 507
    assert checklist["breaking"] is True
    summary = checklist["summary"]
    assert summary["changes"] == 2
    assert summary["breaking_changes"] == 2
    assert summary["sdk_findings"] == 1
    assert summary["breaking_sdk_findings"] == 1
    assert summary["rules"] == [
        "FINNEY-506-EMISSION-WEIGHTS-U64",
        "FINNEY-507-EMISSION-WEIGHTS-V2-CALL",
    ]
    total = sum(len(steps) for phases in checklist["roles"].values() for steps in phases.values())
    assert summary["steps"] == total


def test_change_steps_target_affected_roles():
    checklist = _build()
    call_step = ("Replace submissions of extrinsic "
                 "SubtensorModule.sudo_set_subnet_emission_weights with its supported successor.")
    assert call_step in _actions(checklist, "subnet_owner", "pre_upgrade")
    assert call_step in _actions(checklist, "validator", "pre_upgrade")
    assert call_step not in _actions(checklist, "miner", "pre_upgrade")
    decode_step = "Update decoders and encoders for storage SubtensorModule.SubnetEmissionWeights to its new type."
    for role in ROLES:
        assert decode_step in _actions(checklist, role, "pre_upgrade")
        assert any("SubnetEmissionWeights" in a for a in _actions(checklist, role, "post_upgrade"))


def test_rule_and_sdk_steps():
    checklist = _build()
    owner_pre = checklist["roles"]["subnet_owner"]["pre_upgrade"]
    assert any(s["action"].startswith("Apply FINNEY-507") for s in owner_pre)
    assert not any("FINNEY-507" in a for a in _actions(checklist, "miner", "pre_upgrade"))
    fix = [s for s in owner_pre if s["action"].startswith("Fix SDK001")]
    assert fix == [{
        "action": "Fix SDK001 at owner/emit.py:12: Use sudo_set_subnet_emission_weights_v2.",
        "refs": ["sdk:SDK001:owner/emit.py:12"],
    }]
    assert "Re-run the SDK scan and confirm no SDK001 findings remain." in _actions(
        checklist, "subnet_owner", "post_upgrade")


def test_floor_rule_reaches_miners():
    checklist = build_migration_checklist(507, 508, [])
    assert checklist["summary"]["rules"] == ["FINNEY-508-MINER-VALIDATOR-FLOORS"]
    for role in ROLES:
        assert any(a.startswith("Apply FINNEY-508") for a in _actions(checklist, role, "pre_upgrade"))


def test_duplicate_findings_merge_refs():
    other = {"rule_id": "SDK001", "severity": "breaking", "relpath": "b.py", "line": 3,
             "migration_hint": "hint"}
    checklist = build_migration_checklist(1, 2, [], [FINDING, other, FINDING])
    post = [s for s in checklist["roles"]["subnet_owner"]["post_upgrade"] if "SDK001" in s["action"]]
    assert post == [{
        "action": "Re-run the SDK scan and confirm no SDK001 findings remain.",
        "refs": ["sdk:SDK001:b.py:3", "sdk:SDK001:owner/emit.py:12"],
    }]
    assert checklist["summary"]["sdk_findings"] == 3


def test_deterministic_regardless_of_input_order():
    changes = diff_runtime_metadata(BEFORE, AFTER)
    findings = [FINDING, {"rule_id": "SDK004", "severity": "warning", "relpath": "v.py", "line": 1,
                          "migration_hint": "Use kwargs."}]
    a = build_migration_checklist(505, 507, changes, findings)
    b = build_migration_checklist(505, 507, list(reversed(changes)), list(reversed(findings)))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert render_checklist_markdown(a) == render_checklist_markdown(b)
    json.dumps(a)  # JSON-serializable


def test_mapping_changes_equivalent_to_dataclasses():
    changes = diff_runtime_metadata(BEFORE, AFTER)
    as_maps = [change.__dict__.copy() for change in changes]
    assert build_migration_checklist(505, 507, changes) == build_migration_checklist(505, 507, as_maps)


def test_empty_inputs_produce_baseline_only():
    checklist = build_migration_checklist(None, None, None, None)
    assert checklist["breaking"] is False
    assert checklist["summary"]["changes"] == 0
    assert checklist["summary"]["rules"] == []
    assert "Confirm the connected node reports spec_version unknown." in _actions(
        checklist, "miner", "post_upgrade")
    assert all(s["refs"] == ["baseline"]
               for phases in checklist["roles"].values() for steps in phases.values() for s in steps)


def test_unknown_change_kind_and_pallet_level_change():
    changes = [
        {"kind": "event_removed", "pallet": "Foo", "item": "Bar", "severity": "info"},
        MetadataChange(kind="pallet_removed", pallet="Legacy", item=None, severity="breaking",
                       detail="gone"),
    ]
    checklist = build_migration_checklist(1, 2, changes)
    miner_pre = _actions(checklist, "miner", "pre_upgrade")
    assert "Review the event_removed change to Foo.Bar and plan a migration." in miner_pre
    assert "Remove every extrinsic and storage query that targets pallet Legacy." in miner_pre
    assert checklist["summary"]["breaking_changes"] == 1


def test_info_only_changes_are_not_breaking():
    changes = [{"kind": "storage_removed", "pallet": "P", "item": "X", "severity": "info"}]
    assert build_migration_checklist(1, 2, changes)["breaking"] is False


@pytest.mark.parametrize("spec", [True, -1, "505", 5.0])
def test_rejects_malformed_specs(spec):
    with pytest.raises(ValueError, match="before_spec"):
        build_migration_checklist(spec, 506, [])


@pytest.mark.parametrize("changes", ["abc", {"kind": "x"}, 42])
def test_rejects_non_sequence_changes(changes):
    with pytest.raises(ValueError, match="changes must be a sequence"):
        build_migration_checklist(1, 2, changes)


@pytest.mark.parametrize("change", [
    None,
    {"kind": "", "pallet": "P", "severity": "breaking"},
    {"kind": "call_removed", "severity": "breaking"},
    {"kind": "call_removed", "pallet": "P", "item": 7, "severity": "breaking"},
])
def test_rejects_malformed_changes(change):
    with pytest.raises(ValueError, match=r"changes\[0\]"):
        build_migration_checklist(1, 2, [change])


@pytest.mark.parametrize("finding", [
    "SDK001",
    {"rule_id": "SDK001", "severity": "breaking", "relpath": "a.py", "line": True},
    {"rule_id": "SDK001", "severity": "breaking", "relpath": "a.py", "line": -1},
    {"rule_id": "SDK001", "severity": "breaking", "line": 1},
])
def test_rejects_malformed_findings(finding):
    with pytest.raises(ValueError, match=r"sdk_findings\[0\]"):
        build_migration_checklist(1, 2, [], [finding])


def test_errors_do_not_echo_input_values():
    secret = "hunter2-private-key"
    with pytest.raises(ValueError) as excinfo:
        build_migration_checklist(1, 2, [{"kind": "x", "pallet": "P", "item": 1, "severity": secret}])
    assert secret not in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        build_migration_checklist(secret, 2, [])
    assert secret not in str(excinfo.value)


def test_missing_hint_uses_fallback_and_multiline_text_is_flattened():
    finding = {"rule_id": "SDK999", "severity": "warning", "relpath": "a\nb.py", "line": 0}
    checklist = build_migration_checklist(1, 2, [], [finding])
    for role in ROLES:
        assert "Fix SDK999 at a b.py:0: Apply the documented SDK migration." in _actions(
            checklist, role, "pre_upgrade")
    assert "a\nb.py" not in render_checklist_markdown(checklist)


def test_render_markdown_structure():
    markdown = render_checklist_markdown(_build())
    assert markdown.startswith("# Upgrade migration checklist: spec 505 -> 507\n")
    assert "- Breaking: yes" in markdown
    assert "- Metadata changes: 2 (2 breaking)" in markdown
    assert "- Finney rules: FINNEY-506-EMISSION-WEIGHTS-U64, FINNEY-507-EMISSION-WEIGHTS-V2-CALL" in markdown
    positions = [markdown.index(f"## {title}") for title in ("Subnet owner", "Validator", "Miner")]
    assert positions == sorted(positions)
    assert markdown.count("### Pre-upgrade") == 3
    assert markdown.count("### Cutover") == 3
    assert markdown.count("### Post-upgrade verification") == 3
    assert "- [ ] Fix SDK001 at owner/emit.py:12: Use sudo_set_subnet_emission_weights_v2. " \
           "(sdk:SDK001:owner/emit.py:12)" in markdown
    assert markdown.endswith("\n")


def test_render_tolerates_partial_or_malformed_checklist():
    markdown = render_checklist_markdown({"roles": {"validator": {"cutover": [
        {"action": "Do it", "refs": []}, "junk", {"refs": ["x"]},
    ]}}})
    assert "# Upgrade migration checklist: spec unknown -> unknown" in markdown
    assert "- Breaking: no" in markdown
    assert "- Finney rules: none" in markdown
    assert "- [ ] Do it\n" in markdown
    assert markdown.count("- No steps.") == 8


@pytest.mark.parametrize("bad", [None, [], "checklist"])
def test_render_rejects_non_mapping(bad):
    with pytest.raises(ValueError, match="checklist must be a mapping"):
        render_checklist_markdown(bad)
