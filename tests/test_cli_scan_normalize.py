import json
from pathlib import Path

import pytest

from subnet_upgrade_radar.cli import main
from subnet_upgrade_radar.normalize import normalize_substrate_metadata, snapshot_sha256

RAW_V15 = {
    "spec_version": 505,
    "metadata": {
        "V15": {
            "pallets": [
                {
                    "name": "SubtensorModule",
                    "calls": {"variants": [
                        {"name": "sudo_set_subnet_emission_weights"},
                        {"name": "burned_register"},
                    ]},
                    "storage": {"entries": [
                        {"name": "SubnetEmissionWeights", "type": {"Plain": "Vec<u16>"}},
                        {"name": "MinerEmissionFloor", "type": "u16"},
                    ]},
                },
            ],
        },
    },
}

LEGACY_SOURCE = "subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=[1])\n"
WARNING_SOURCE = "DENOM = 65535 * 2\n"
MODERN_SOURCE = "subtensor.set_weights(wallet=wallet, netuid=1, uids=[0], weights=[1.0])\n"


def write_json(path: Path, data) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def write_source(root: Path, relpath: str, source: str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


# normalize


def test_normalize_prints_canonical_snapshot(tmp_path, capsys):
    raw = write_json(tmp_path / "raw.json", RAW_V15)

    assert main(["normalize", "--input", raw]) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == normalize_substrate_metadata(RAW_V15)
    assert out == json.dumps(normalize_substrate_metadata(RAW_V15), indent=2, sort_keys=True) + "\n"


def test_normalize_spec_version_override(tmp_path, capsys):
    raw = write_json(tmp_path / "raw.json", RAW_V15)

    assert main(["normalize", "--input", raw, "--spec-version", "506"]) == 0
    assert json.loads(capsys.readouterr().out)["spec_version"] == 506


def test_normalize_with_digest(tmp_path, capsys):
    raw = write_json(tmp_path / "raw.json", RAW_V15)

    assert main(["normalize", "--input", raw, "--with-digest"]) == 0
    output = json.loads(capsys.readouterr().out)
    expected = normalize_substrate_metadata(RAW_V15)
    assert output == {"sha256": snapshot_sha256(expected), "snapshot": expected}


def test_normalize_output_is_diffable(tmp_path, capsys):
    raw = write_json(tmp_path / "raw.json", RAW_V15)
    assert main(["normalize", "--input", raw]) == 0
    before = tmp_path / "before.json"
    before.write_text(capsys.readouterr().out, encoding="utf-8")

    assert main(["diff", "--before", str(before), "--after", str(before), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["changes"] == []


def test_normalize_rejects_invalid_json(tmp_path, capsys):
    raw = tmp_path / "broken.json"
    raw.write_text("{not json", encoding="utf-8")

    assert main(["normalize", "--input", str(raw)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid JSON in" in captured.err


def test_normalize_rejects_invalid_metadata(tmp_path, capsys):
    raw = write_json(tmp_path / "raw.json", {"metadata": {"V14": {"pallets": "nope"}}})

    assert main(["normalize", "--input", raw]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "pallets list" in captured.err


def test_normalize_rejects_missing_file(tmp_path, capsys):
    assert main(["normalize", "--input", str(tmp_path / "missing.json")]) == 1
    assert "cannot read" in capsys.readouterr().err


# scan


def test_scan_clean_tree_exits_0(tmp_path, capsys):
    write_source(tmp_path, "modern.py", MODERN_SOURCE)

    assert main(["scan", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Bittensor SDK compatibility scan\n")
    assert "- Breaking findings: 0" in out
    assert "No legacy SDK usage detected." in out


def test_scan_warnings_only_exits_0(tmp_path, capsys):
    write_source(tmp_path, "scale.py", WARNING_SOURCE)

    assert main(["scan", "--root", str(tmp_path), "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["breaking"] is False
    assert report["summary"] == {"breaking": 0, "warning": 1}


def test_scan_breaking_tree_exits_2_markdown(tmp_path, capsys):
    write_source(tmp_path, "pkg/legacy.py", LEGACY_SOURCE)

    assert main(["scan", "--root", str(tmp_path), "--format", "markdown"]) == 2
    out = capsys.readouterr().out
    assert "- Breaking findings: 1" in out
    assert "| Severity | Rule | File | Line | Message | Migration hint |" in out
    assert (
        "| breaking | SDK001 | pkg/legacy.py | 1 | "
        "Legacy extrinsic sudo_set_subnet_emission_weights is no longer available. | "
        "Use sudo_set_subnet_emission_weights_v2 with u64-scaled weights. |"
    ) in out


def test_scan_breaking_tree_exits_2_json(tmp_path, capsys):
    write_source(tmp_path, "b.py", WARNING_SOURCE)
    write_source(tmp_path, "a.py", LEGACY_SOURCE)

    assert main(["scan", "--root", str(tmp_path), "--format", "json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["breaking"] is True
    assert report["summary"] == {"breaking": 1, "warning": 1}
    assert [(f["relpath"], f["line"], f["rule_id"], f["severity"]) for f in report["findings"]] == [
        ("a.py", 1, "SDK001", "breaking"),
        ("b.py", 1, "SDK003", "warning"),
    ]
    assert set(report["findings"][0]) == {
        "rule_id", "severity", "relpath", "line", "message", "migration_hint",
    }


@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_scan_output_is_deterministic(tmp_path, capsys, fmt):
    write_source(tmp_path, "b.py", WARNING_SOURCE + LEGACY_SOURCE)
    write_source(tmp_path, "a/z.py", LEGACY_SOURCE)

    assert main(["scan", "--root", str(tmp_path), "--format", fmt]) == 2
    first = capsys.readouterr().out
    assert main(["scan", "--root", str(tmp_path), "--format", fmt]) == 2
    assert capsys.readouterr().out == first


def test_scan_missing_root_exits_1(tmp_path, capsys):
    assert main(["scan", "--root", str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "is not a directory" in captured.err


def test_scan_file_root_exits_1(tmp_path, capsys):
    write_source(tmp_path, "legacy.py", LEGACY_SOURCE)

    assert main(["scan", "--root", str(tmp_path / "legacy.py")]) == 1
    assert "is not a directory" in capsys.readouterr().err


def test_scan_rejects_unknown_format(tmp_path):
    with pytest.raises(SystemExit):
        main(["scan", "--root", str(tmp_path), "--format", "yaml"])


# diff compatibility


def test_diff_still_reports_breaking_changes(tmp_path, capsys):
    before = write_json(tmp_path / "505.json", {
        "spec_version": 505,
        "pallets": {"SubtensorModule": {"calls": [], "storage": {"SubnetEmissionWeights": "Vec<u16>"}}},
    })
    after = write_json(tmp_path / "506.json", {
        "spec_version": 506,
        "pallets": {"SubtensorModule": {"calls": [], "storage": {"SubnetEmissionWeights": "Vec<u64>"}}},
    })

    assert main(["diff", "--before", before, "--after", after, "--format", "json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["changes"][0]["guidance"] == ["FINNEY-506-EMISSION-WEIGHTS-U64"]


def test_diff_still_rejects_invalid_json(tmp_path, capsys):
    before = tmp_path / "broken.json"
    before.write_text("{not json", encoding="utf-8")

    assert main(["diff", "--before", str(before), "--after", str(before)]) == 1
    assert "invalid JSON in" in capsys.readouterr().err


def test_command_is_required():
    with pytest.raises(SystemExit):
        main([])
