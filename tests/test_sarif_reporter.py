import json

import pytest

from subnet_upgrade_radar.diff import MetadataChange
from subnet_upgrade_radar.sarif_export import SARIF_VERSION
from subnet_upgrade_radar.sarif_reporter import (
    DEFAULT_CATEGORY,
    TOOL_VERSION,
    build_sarif_report,
    render_sarif_report,
    write_sarif_report,
)
from subnet_upgrade_radar.sdk_scan import SdkFinding, scan_python_tree


def sdk(rule_id="SDK001", severity="breaking", relpath="miner/neuron.py", line=3,
        message="Legacy extrinsic.", hint="Use v2."):
    return SdkFinding(rule_id=rule_id, severity=severity, relpath=relpath, line=line,
                      message=message, migration_hint=hint)


def run_of(log):
    (run,) = log["runs"]
    return run


def test_empty_and_none_inputs_produce_valid_empty_report():
    for findings in ([], (), None, iter([])):
        log = build_sarif_report(findings)
        assert log["version"] == SARIF_VERSION
        assert "sarif-2.1.0" in log["$schema"]
        run = run_of(log)
        assert run["results"] == []
        assert run["tool"]["driver"]["rules"] == []
        assert run["tool"]["driver"]["version"] == TOOL_VERSION
        assert run["automationDetails"] == {"id": f"{DEFAULT_CATEGORY}/"}


def test_breaking_finding_maps_to_error_result_with_location():
    run = run_of(build_sarif_report([sdk()]))
    (rule,) = run["tool"]["driver"]["rules"]
    assert rule["id"] == "SDK001"
    (result,) = run["results"]
    assert result["ruleId"] == "SDK001"
    assert result["ruleIndex"] == 0
    assert result["level"] == "error"
    assert result["message"] == {"text": "Legacy extrinsic. Use v2."}
    location = result["locations"][0]["physicalLocation"]
    assert location["artifactLocation"] == {"uri": "miner/neuron.py"}
    assert location["region"] == {"startLine": 3}


def test_non_breaking_findings_are_dropped_by_default():
    findings = [sdk(), sdk(rule_id="SDK003", severity="warning", line=9)]
    run = run_of(build_sarif_report(findings))
    assert [result["ruleId"] for result in run["results"]] == ["SDK001"]
    assert [rule["id"] for rule in run["tool"]["driver"]["rules"]] == ["SDK001"]


def test_include_warnings_keeps_every_finding():
    findings = [sdk(rule_id="SDK003", severity="warning", line=9), sdk()]
    run = run_of(build_sarif_report(findings, include_warnings=True))
    assert [(r["ruleId"], r["level"]) for r in run["results"]] == [
        ("SDK001", "error"),
        ("SDK003", "warning"),
    ]


def test_only_warnings_yield_empty_report():
    run = run_of(build_sarif_report([sdk(severity="warning"), sdk(severity="info")]))
    assert run["results"] == []
    assert run["tool"]["driver"]["rules"] == []


def test_output_is_independent_of_input_order_and_deduplicated():
    findings = [
        sdk(relpath="b.py", line=2),
        sdk(relpath="a.py", line=7),
        sdk(rule_id="SDK002", relpath="a.py", line=1, message="Owner cut."),
        sdk(relpath="a.py", line=7),
    ]
    forward = render_sarif_report(findings)
    backward = render_sarif_report(list(reversed(findings)))
    assert forward == backward
    run = run_of(json.loads(forward))
    assert [(r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
             r["locations"][0]["physicalLocation"]["region"]["startLine"])
            for r in run["results"]] == [("a.py", 1), ("a.py", 7), ("b.py", 2)]


def test_category_is_normalized_for_automation_details():
    cases = {
        "radar/ast": "radar/ast/",
        "/radar/ast/": "radar/ast/",
        "my scan!": "my-scan/",
        "": f"{DEFAULT_CATEGORY}/",
        "   ": f"{DEFAULT_CATEGORY}/",
        None: f"{DEFAULT_CATEGORY}/",
        "///": f"{DEFAULT_CATEGORY}/",
    }
    for category, expected in cases.items():
        run = run_of(build_sarif_report([sdk()], category=category))
        assert run["automationDetails"] == {"id": expected}, category


def test_tool_version_is_configurable_with_blank_fallback():
    assert run_of(build_sarif_report([], tool_version="9.9.9"))["tool"]["driver"]["version"] == "9.9.9"
    assert run_of(build_sarif_report([], tool_version=" "))["tool"]["driver"]["version"] == "0.0.0"


def test_malformed_fields_are_sanitized():
    finding = sdk(relpath="/abs/../src\\miner.py", line=0, message=" ", hint="")
    (result,) = run_of(build_sarif_report([finding]))["results"]
    location = result["locations"][0]["physicalLocation"]
    assert location["artifactLocation"] == {"uri": "abs/src/miner.py"}
    assert location["region"] == {"startLine": 1}
    assert result["message"]["text"] == "Legacy SDK usage matched rule SDK001."


@pytest.mark.parametrize("item", [
    MetadataChange(kind="call_removed", pallet="P", item="c", severity="breaking", detail="d"),
    {"rule_id": "SDK001"},
    "SDK001",
])
def test_rejects_non_sdk_findings(item):
    with pytest.raises(TypeError, match="SdkFinding"):
        build_sarif_report([sdk(), item])


def test_render_is_stable_sorted_json_with_trailing_newline():
    text = render_sarif_report([sdk(message="Café ✓")])
    assert text.endswith("}\n")
    assert "Café ✓" in text
    log = json.loads(text)
    assert text == json.dumps(log, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert text == render_sarif_report([sdk(message="Café ✓")])


def test_render_forwards_options():
    text = render_sarif_report([sdk(severity="warning")], include_warnings=True, category="x")
    run = run_of(json.loads(text))
    assert len(run["results"]) == 1
    assert run["automationDetails"] == {"id": "x/"}


def test_write_creates_parents_and_overwrites(tmp_path):
    target = tmp_path / "out" / "nested" / "radar.sarif"
    returned = write_sarif_report(target, [sdk()])
    assert returned == target
    first = target.read_bytes()
    assert first == render_sarif_report([sdk()]).encode("utf-8")
    assert b"\r\n" not in first
    write_sarif_report(str(target), [])
    assert run_of(json.loads(target.read_text(encoding="utf-8")))["results"] == []


def test_end_to_end_with_ast_scanner(tmp_path):
    (tmp_path / "miner.py").write_text(
        "def go(subtensor, w):\n"
        "    subtensor.substrate.compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights')\n"
        "    subtensor.set_weights(w)\n",
        encoding="utf-8",
    )
    findings = scan_python_tree(tmp_path)
    assert {f.rule_id for f in findings} == {"SDK001", "SDK004"}

    breaking_only = run_of(build_sarif_report(findings))
    assert [(r["ruleId"], r["level"]) for r in breaking_only["results"]] == [("SDK001", "error")]
    uri = breaking_only["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == "miner.py"

    everything = run_of(build_sarif_report(findings, include_warnings=True))
    assert [r["ruleId"] for r in everything["results"]] == ["SDK001", "SDK004"]
