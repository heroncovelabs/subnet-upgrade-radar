import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_upgrade_radar import diff_runtime_metadata
from subnet_upgrade_radar.cli import main
from subnet_upgrade_radar.report import U64_MAX, render_json, render_markdown


def snapshot(spec_version, calls, storage):
    return {
        "spec_version": spec_version,
        "pallets": {"SubtensorModule": {"calls": calls, "storage": storage}},
    }


FINNEY_505 = snapshot(
    505,
    ["sudo_set_subnet_emission_weights"],
    {"SubnetEmissionWeights": "Vec<u16>", "MinerEmissionFloor": "u16"},
)
FINNEY_506 = snapshot(
    506,
    ["sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u16"},
)
FINNEY_507 = snapshot(
    507,
    ["sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u16"},
)
FINNEY_508 = snapshot(
    508,
    ["sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u64"},
)


def write_json(path: Path, data) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_json_report_505_to_506_annotates_emission_weight_migration():
    changes = diff_runtime_metadata(FINNEY_505, FINNEY_506)
    report = json.loads(render_json(changes, 505, 506))

    assert report["breaking"] is True
    assert report["summary"] == {"breaking": 2, "info": 0}
    assert [c["item"] for c in report["changes"]] == [
        "sudo_set_subnet_emission_weights",
        "SubnetEmissionWeights",
    ]
    assert report["changes"][1]["guidance"] == ["FINNEY-506-EMISSION-WEIGHTS-U64"]
    assert [r["rule_id"] for r in report["migration_guidance"]] == ["FINNEY-506-EMISSION-WEIGHTS-U64"]
    assert str(U64_MAX) in report["migration_guidance"][0]["guidance"]


def test_json_report_505_to_508_includes_every_finney_step():
    changes = diff_runtime_metadata(FINNEY_505, FINNEY_508)
    report = json.loads(render_json(changes, 505, 508))

    assert [(r["from_spec"], r["to_spec"]) for r in report["migration_guidance"]] == [
        (505, 506),
        (506, 507),
        (507, 508),
    ]
    guidance_by_item = {c["item"]: c["guidance"] for c in report["changes"]}
    assert guidance_by_item == {
        "sudo_set_subnet_emission_weights": ["FINNEY-507-EMISSION-WEIGHTS-V2-CALL"],
        "SubnetEmissionWeights": ["FINNEY-506-EMISSION-WEIGHTS-U64"],
        "MinerEmissionFloor": ["FINNEY-508-MINER-VALIDATOR-FLOORS"],
    }


def test_render_json_is_deterministic():
    changes = diff_runtime_metadata(FINNEY_505, FINNEY_508)
    assert render_json(changes, 505, 508) == render_json(list(changes), 505, 508)


def test_markdown_report_507_to_508_lists_floor_checks():
    changes = diff_runtime_metadata(FINNEY_507, FINNEY_508)
    markdown = render_markdown(changes, 507, 508)

    assert markdown.startswith("# Finney runtime migration report: spec 507 -> 508\n")
    assert "- Breaking changes: 1" in markdown
    assert (
        "| breaking | storage_type_changed | SubtensorModule | MinerEmissionFloor | "
        "Storage SubtensorModule.MinerEmissionFloor changed from u16 to u64. | "
        "FINNEY-508-MINER-VALIDATOR-FLOORS |"
    ) in markdown
    assert "**FINNEY-508-MINER-VALIDATOR-FLOORS** (507 -> 508)" in markdown
    assert "FINNEY-506" not in markdown
    assert markdown == render_markdown(changes, 507, 508)


def test_markdown_report_without_changes():
    markdown = render_markdown([], 506, 507)

    assert "No compatibility changes detected." in markdown
    assert "**FINNEY-507-EMISSION-WEIGHTS-V2-CALL** (506 -> 507)" in markdown


def test_cli_exits_0_without_breaking_changes(tmp_path, capsys):
    before = write_json(tmp_path / "506.json", FINNEY_506)
    after = write_json(tmp_path / "507.json", FINNEY_507)

    assert main(["diff", "--before", before, "--after", after, "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["breaking"] is False
    assert report["changes"] == []


def test_cli_exits_2_with_breaking_changes(tmp_path, capsys):
    before = write_json(tmp_path / "505.json", FINNEY_505)
    after = write_json(tmp_path / "506.json", FINNEY_506)

    assert main(["diff", "--before", before, "--after", after, "--format", "markdown"]) == 2
    out = capsys.readouterr().out
    assert "# Finney runtime migration report: spec 505 -> 506" in out
    assert "FINNEY-506-EMISSION-WEIGHTS-U64" in out


def test_cli_rejects_invalid_json(tmp_path, capsys):
    before = tmp_path / "broken.json"
    before.write_text("{not json", encoding="utf-8")
    after = write_json(tmp_path / "506.json", FINNEY_506)

    assert main(["diff", "--before", str(before), "--after", after]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid JSON in" in captured.err


def test_cli_rejects_non_object_snapshot(tmp_path, capsys):
    before = write_json(tmp_path / "list.json", [505])
    after = write_json(tmp_path / "506.json", FINNEY_506)

    assert main(["diff", "--before", before, "--after", after]) == 1
    assert "expected a JSON object" in capsys.readouterr().err


def test_cli_rejects_unknown_format(tmp_path):
    path = write_json(tmp_path / "505.json", FINNEY_505)
    with pytest.raises(SystemExit):
        main(["diff", "--before", path, "--after", path, "--format", "yaml"])


def test_cli_runs_as_module(tmp_path):
    before = write_json(tmp_path / "505.json", FINNEY_505)
    after = write_json(tmp_path / "506.json", FINNEY_506)
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src}

    result = subprocess.run(
        [sys.executable, "-m", "subnet_upgrade_radar.cli", "diff",
         "--before", before, "--after", after, "--format", "json"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert result.returncode == 2
    assert json.loads(result.stdout)["breaking"] is True
