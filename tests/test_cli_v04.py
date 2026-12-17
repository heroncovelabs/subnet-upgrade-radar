import json

import pytest

from subnet_upgrade_radar import cli
from subnet_upgrade_radar.diff import diff_runtime_metadata
from subnet_upgrade_radar.finney_fixtures import (
    get_builtin_snapshot,
    verify_builtin_integrity,
)
from subnet_upgrade_radar.migration_checklist import (
    build_migration_checklist,
    render_checklist_markdown,
)
from subnet_upgrade_radar.sarif_export import export_sarif
from subnet_upgrade_radar.sdk_scan import scan_python_tree

def impact_args(before=504, after=508, fmt="json"):
    return [
        "impact", "--from-spec", str(before), "--to-spec", str(after),
        "--format", fmt,
    ]

@pytest.mark.parametrize("fmt", ["markdown", "json", "sarif"])
def test_impact_matches_existing_report_builders(tmp_path, capsys, fmt):
    (tmp_path / "legacy.py").write_text(
        "subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=[1])\n",
        encoding="utf-8",
    )
    changes = diff_runtime_metadata(
        get_builtin_snapshot(504), get_builtin_snapshot(508)
    )
    findings = scan_python_tree(tmp_path)
    checklist = build_migration_checklist(504, 508, changes, findings)

    assert cli.main(impact_args(fmt=fmt) + ["--root", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    if fmt == "markdown":
        assert captured.out == render_checklist_markdown(checklist)
    else:
        expected = (
            export_sarif([*changes, *findings], tool_version="0.4.0")
            if fmt == "sarif" else checklist
        )
        assert json.loads(captured.out) == expected
        assert captured.out == json.dumps(expected, indent=2, sort_keys=True) + "\n"

def test_impact_defaults_to_markdown(capsys):
    assert cli.main(["impact", "--from-spec", "505", "--to-spec", "506"]) == 2
    captured = capsys.readouterr()
    assert captured.out.startswith("# Upgrade migration checklist: spec 505 -> 506\n")
    assert "FINNEY-506-EMISSION-WEIGHTS-U64" in captured.out
    assert captured.err == ""

@pytest.mark.parametrize("before,after", [(504, 504), (504, 505), (508, 508)])
@pytest.mark.parametrize("fmt", ["markdown", "json", "sarif"])
def test_impact_without_breaking_changes_exits_zero(capsys, before, after, fmt):
    assert cli.main(impact_args(before, after, fmt)) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    if fmt == "json":
        assert json.loads(captured.out)["breaking"] is False
    elif fmt == "sarif":
        log = json.loads(captured.out)
        assert log["version"] == "2.1.0"
        assert log["runs"][0]["results"] == []
        assert log["runs"][0]["tool"]["driver"]["version"] == "0.4.0"
    else:
        assert "- Breaking: no" in captured.out

@pytest.mark.parametrize(
    "source,expected_exit,expected_findings,expected_breaking",
    [
        ("", 0, 0, 0),
        ("def broken(\n", 0, 0, 0),
        ("DENOM = 65535 * 2\n", 0, 1, 0),
        (
            "subtensor.sudo_set_subnet_emission_weights(weights=[1])\n",
            2, 1, 1,
        ),
    ],
)
def test_impact_optional_scan_controls_exit_status(
    tmp_path, capsys, source, expected_exit, expected_findings, expected_breaking
):
    (tmp_path / "example.py").write_text(source, encoding="utf-8")
    assert cli.main(
        impact_args(504, 504) + ["--root", str(tmp_path)]
    ) == expected_exit
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["sdk_findings"] == expected_findings
    assert report["summary"]["breaking_sdk_findings"] == expected_breaking
    assert report["summary"]["changes"] == 0

def test_impact_without_root_does_not_scan(monkeypatch, capsys):
    def unexpected_scan(root):
        pytest.fail("scan_python_tree must only be called when --root is supplied")

    monkeypatch.setattr(cli, "scan_python_tree", unexpected_scan)
    assert cli.main(impact_args(504, 505)) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["sdk_findings"] == 0

@pytest.mark.parametrize("fmt", ["markdown", "json", "sarif"])
def test_impact_output_is_deterministic(tmp_path, capsys, fmt):
    (tmp_path / "z.py").write_text("DENOM = 65535 * 2\n", encoding="utf-8")
    (tmp_path / "a.py").write_text(
        "subtensor.sudo_set_subnet_emission_weights(weights=[1])\n",
        encoding="utf-8",
    )
    args = impact_args(fmt=fmt) + ["--root", str(tmp_path)]
    assert cli.main(args) == 2
    first = capsys.readouterr()
    assert cli.main(args) == 2
    assert capsys.readouterr() == first

@pytest.mark.parametrize("before,after", [(503, 508), (504, 509), (-1, 508), (504, 0)])
def test_impact_unknown_specs_are_input_errors(capsys, before, after):
    assert cli.main(impact_args(before, after)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no built-in Finney snapshot" in captured.err

@pytest.mark.parametrize("kind", ["missing", "file"])
def test_impact_invalid_root_is_input_error(tmp_path, capsys, kind):
    root = tmp_path / kind
    if kind == "file":
        root.write_text("", encoding="utf-8")
    assert cli.main(impact_args() + ["--root", str(root)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "is not a directory" in captured.err

@pytest.mark.parametrize(
    "args",
    [
        ["impact"],
        ["impact", "--from-spec", "504"],
        ["impact", "--to-spec", "508"],
        ["impact", "--from-spec", "abc", "--to-spec", "508"],
        ["impact", "--from-spec", "504", "--to-spec", "508.0"],
        impact_args(fmt="yaml"),
        ["specs", "--format", "json"],
    ],
)
def test_new_commands_reject_invalid_arguments(args, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""

def test_specs_prints_verified_digests_in_ascending_order(capsys):
    expected = verify_builtin_integrity()
    assert cli.main(["specs"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == "".join(
        f"{spec} {expected[spec]}\n" for spec in sorted(expected)
    )
    assert cli.main(["specs"]) == 0
    assert capsys.readouterr().out == captured.out

def test_specs_integrity_failure_returns_input_error(monkeypatch, capsys):
    def fail_integrity():
        raise RuntimeError("built-in Finney snapshot 506 failed integrity check")

    monkeypatch.setattr(cli, "verify_builtin_integrity", fail_integrity)
    assert cli.main(["specs"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "failed integrity check" in captured.err

def test_specs_empty_catalog_has_empty_output(monkeypatch, capsys):
    monkeypatch.setattr(cli, "verify_builtin_integrity", lambda: {})
    assert cli.main(["specs"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
