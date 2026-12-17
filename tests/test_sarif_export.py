import json

import pytest

from subnet_upgrade_radar.diff import MetadataChange, diff_runtime_metadata
from subnet_upgrade_radar.sarif_export import (
    FINGERPRINT_KEY,
    METADATA_ARTIFACT_URI,
    SARIF_VERSION,
    export_sarif,
)
from subnet_upgrade_radar.sdk_scan import SdkFinding, scan_python_tree


def sdk(rule_id="SDK001", severity="breaking", relpath="miner/neuron.py", line=3,
        message="Legacy extrinsic.", hint="Use v2."):
    return SdkFinding(rule_id=rule_id, severity=severity, relpath=relpath, line=line,
                      message=message, migration_hint=hint)


def meta(kind="storage_type_changed", pallet="SubtensorModule", item="SubnetEmissionWeights",
         severity="breaking", detail="Storage SubtensorModule.SubnetEmissionWeights changed."):
    return MetadataChange(kind=kind, pallet=pallet, item=item, severity=severity, detail=detail)


def run_of(log):
    (run,) = log["runs"]
    return run


def assert_sorted_keys(value):
    if isinstance(value, dict):
        assert list(value) == sorted(value)
        for child in value.values():
            assert_sorted_keys(child)
    elif isinstance(value, list):
        for child in value:
            assert_sorted_keys(child)


def test_empty_and_none_inputs_produce_valid_empty_log():
    for findings in ([], (), None, iter([])):
        log = export_sarif(findings)
        assert log["version"] == SARIF_VERSION
        assert "sarif-2.1.0" in log["$schema"]
        run = run_of(log)
        assert run["results"] == []
        assert run["tool"]["driver"]["rules"] == []
        assert run["tool"]["driver"]["name"] == "subnet-upgrade-radar"
        assert run["tool"]["driver"]["version"] == "0.3.0"


def test_sdk_finding_maps_to_result_with_location_and_rule():
    run = run_of(export_sarif([sdk()], tool_version="1.2.3"))
    assert run["tool"]["driver"]["version"] == "1.2.3"
    (rule,) = run["tool"]["driver"]["rules"]
    assert rule["id"] == "SDK001"
    assert rule["shortDescription"] == {"text": "Legacy extrinsic."}
    assert rule["help"] == {"text": "Use v2."}
    assert rule["defaultConfiguration"] == {"level": "error"}
    (result,) = run["results"]
    assert result["ruleId"] == "SDK001"
    assert result["ruleIndex"] == 0
    assert result["level"] == "error"
    assert result["message"]["text"] == "Legacy extrinsic. Use v2."
    assert result["locations"] == [{
        "physicalLocation": {
            "artifactLocation": {"uri": "miner/neuron.py"},
            "region": {"startLine": 3},
        },
    }]
    assert len(result["partialFingerprints"][FINGERPRINT_KEY]) == 64


def test_metadata_change_maps_to_logical_location():
    run = run_of(export_sarif([meta()]))
    (rule,) = run["tool"]["driver"]["rules"]
    assert rule["id"] == "META-STORAGE-TYPE-CHANGED"
    (result,) = run["results"]
    assert result["level"] == "error"
    assert result["message"]["text"].startswith("Storage SubtensorModule.SubnetEmissionWeights")
    (location,) = result["locations"]
    assert location["physicalLocation"]["artifactLocation"]["uri"] == METADATA_ARTIFACT_URI
    assert location["physicalLocation"]["region"]["startLine"] == 1
    assert location["logicalLocations"] == [
        {"fullyQualifiedName": "SubtensorModule.SubnetEmissionWeights", "kind": "member"},
    ]


def test_pallet_removed_uses_module_logical_location():
    run = run_of(export_sarif([meta(kind="pallet_removed", item=None, detail="Pallet gone.")]))
    (result,) = run["results"]
    assert result["ruleId"] == "META-PALLET-REMOVED"
    assert result["locations"][0]["logicalLocations"] == [
        {"fullyQualifiedName": "SubtensorModule", "kind": "module"},
    ]


@pytest.mark.parametrize(
    ("severity", "level"),
    [("breaking", "error"), ("warning", "warning"), ("info", "note"),
     ("bogus", "warning"), ("", "warning"), (None, "warning")],
)
def test_severity_mapping(severity, level):
    run = run_of(export_sarif([sdk(severity=severity)]))
    assert run["results"][0]["level"] == level
    assert run["tool"]["driver"]["rules"][0]["defaultConfiguration"]["level"] == level


def test_rules_sorted_and_rule_index_consistent():
    findings = [
        sdk(rule_id="SDK004", severity="warning", relpath="b.py", line=9),
        sdk(rule_id="SDK001", relpath="a.py", line=2),
        meta(),
        sdk(rule_id="SDK001", relpath="c.py", line=1),
    ]
    run = run_of(export_sarif(findings))
    rule_ids = [rule["id"] for rule in run["tool"]["driver"]["rules"]]
    assert rule_ids == ["META-STORAGE-TYPE-CHANGED", "SDK001", "SDK004"]
    for result in run["results"]:
        assert rule_ids[result["ruleIndex"]] == result["ruleId"]
    uris = [r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in run["results"]]
    assert uris == ["a.py", "b.py", "c.py", METADATA_ARTIFACT_URI]


def test_output_is_deterministic_and_key_sorted():
    findings = [
        sdk(rule_id="SDK003", severity="warning", relpath="x.py", line=5, message="Scaling."),
        sdk(),
        meta(kind="call_removed", item="sudo_set_subnet_emission_weights", detail="Call removed."),
        meta(),
    ]
    first = export_sarif(findings)
    second = export_sarif(list(reversed(findings)))
    assert first == second
    assert json.dumps(first) == json.dumps(second)
    assert_sorted_keys(first)


def test_duplicates_are_collapsed():
    run = run_of(export_sarif([sdk(), sdk(), meta(), meta()]))
    assert len(run["results"]) == 2


def test_malformed_field_values_fall_back_to_safe_defaults():
    findings = [
        sdk(rule_id="", relpath="", line=0, message="", hint=""),
        sdk(rule_id="SDK002", line=-4),
        sdk(rule_id="SDK003", line=True),
        sdk(rule_id="SDK004", line="7"),
        meta(kind="", pallet="", item="", detail=""),
        meta(kind="weird kind!", detail=None),
    ]
    log = export_sarif(findings)
    json.dumps(log)  # serializable
    run = run_of(log)
    for result in run["results"]:
        region = result["locations"][0]["physicalLocation"]["region"]
        assert region["startLine"] >= 1
        assert result["message"]["text"]
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert uri
    rule_ids = {rule["id"] for rule in run["tool"]["driver"]["rules"]}
    assert {"SDK-UNKNOWN", "META-UNKNOWN", "META-WEIRD-KIND"} <= rule_ids
    for rule in run["tool"]["driver"]["rules"]:
        assert rule["shortDescription"]["text"]
        assert rule["help"]["text"]


@pytest.mark.parametrize(
    ("relpath", "uri"),
    [
        ("/home/alice/secret/project/miner.py", "home/alice/secret/project/miner.py"),
        ("C:\\Users\\bob\\repo\\miner.py", "Users/bob/repo/miner.py"),
        ("../../etc/passwd", "etc/passwd"),
        ("./pkg//mod.py", "pkg/mod.py"),
        ("..", "unknown"),
    ],
)
def test_artifact_uris_are_relative_and_normalized(relpath, uri):
    run = run_of(export_sarif([sdk(relpath=relpath)]))
    actual = run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert actual == uri
    assert not actual.startswith("/")
    assert ".." not in actual.split("/")


def test_no_environment_details_leak(monkeypatch, tmp_path):
    monkeypatch.setenv("SUBTENSOR_API_TOKEN", "super-secret-token")
    serialized = json.dumps(export_sarif([sdk(), meta()]))
    assert "super-secret-token" not in serialized
    assert str(tmp_path) not in serialized


@pytest.mark.parametrize("bad", [{"rule_id": "SDK001"}, "SDK001", 42, None])
def test_rejects_unsupported_items(bad):
    with pytest.raises(TypeError):
        export_sarif([sdk(), bad])


def test_blank_tool_version_falls_back():
    assert run_of(export_sarif([], tool_version=""))["tool"]["driver"]["version"] == "0.0.0"


def test_end_to_end_with_scanner_and_diff(tmp_path):
    (tmp_path / "miner.py").write_text(
        "subtensor.substrate.compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights', {})\n"
    )
    findings = scan_python_tree(tmp_path)
    changes = diff_runtime_metadata(
        {"pallets": {"SubtensorModule": {"calls": ["sudo_set_subnet_emission_weights"], "storage": {}}}},
        {"pallets": {"SubtensorModule": {"calls": [], "storage": {}}}},
    )
    log = export_sarif([*findings, *changes])
    run = run_of(log)
    assert {result["ruleId"] for result in run["results"]} == {"SDK001", "META-CALL-REMOVED"}
    assert str(tmp_path) not in json.dumps(log)
    assert json.loads(json.dumps(log)) == log
