import json
from pathlib import Path

import pytest

from subnet_upgrade_radar import cli_v2
from subnet_upgrade_radar.cli_v2 import (
    EXIT_ATTENTION,
    EXIT_INPUT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    Report,
    Section,
    main,
    render,
)

SUBNETS = [
    {"netuid": 7, "name": "stable", "spec_version": 508, "tempo": 100, "current_block": 1050},
    {"netuid": 2, "name": "risky", "spec_version": 506, "tempo": 360, "current_block": 1000,
     "breaking_changes": 2},
]
EVENTS = [
    {"start": "2026-12-21T09:00:00Z", "subnet_id": 18, "kind": "tempo"},
    {"start": "2026-12-20T12:00:00+00:00", "end": "2026-12-20T13:30:00Z", "subnet_id": 3,
     "description": "spec 508, OwnerCutEnabled dropped"},
]


def write_json(tmp_path: Path, name: str, data) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# demo

@pytest.mark.parametrize("fmt", ["terminal", "markdown", "html", "json"])
def test_demo_succeeds_in_every_format(capsys, fmt):
    code, out, err = run(capsys, "demo", "--format", fmt)
    assert code == EXIT_OK
    assert err == ""
    assert out.endswith("\n")


def test_demo_defaults_to_terminal_output(capsys):
    code, out, _ = run(capsys, "demo")
    assert code == EXIT_OK
    assert out.startswith("Subnet Upgrade Radar demo\n=========================\n")
    assert "Built-in Finney specs: 504, 505, 506, 507, 508" in out
    assert "netuid 18 (cortex)" in out and "risk critical" in out


def test_demo_json_combines_impact_and_watch_matrix(capsys):
    _, out, _ = run(capsys, "demo", "--format", "json")
    data = json.loads(out)
    assert data["specs"] == [504, 505, 506, 507, 508]
    assert data["impact"]["before_spec"] == 504
    assert data["impact"]["after_spec"] == 508
    assert data["impact"]["breaking"] is True
    assert [row["netuid"] for row in data["watch_matrix"]["subnets"]] == [1, 3, 18]


def test_demo_output_is_deterministic(capsys):
    first = run(capsys, "demo", "--format", "html")[1]
    second = run(capsys, "demo", "--format", "html")[1]
    assert first == second


# impact

def test_impact_breaking_upgrade_returns_attention(capsys):
    code, out, _ = run(capsys, "impact", "--from-spec", "506", "--to-spec", "507")
    assert code == EXIT_ATTENTION
    assert "Upgrade impact: spec 506 -> 507" in out
    assert "Breaking: yes" in out
    assert "FINNEY-507-EMISSION-WEIGHTS-V2-CALL" in out


def test_impact_without_changes_returns_ok(capsys):
    code, out, _ = run(capsys, "impact", "--from-spec", "505", "--to-spec", "505", "--format", "json")
    assert code == EXIT_OK
    data = json.loads(out)
    assert data["breaking"] is False
    assert data["summary"]["changes"] == 0


def test_impact_markdown_has_role_and_phase_sections(capsys):
    _, out, _ = run(capsys, "impact", "--from-spec", "504", "--to-spec", "508", "--format", "markdown")
    assert out.startswith("# Upgrade impact: spec 504 -> 508\n")
    assert "- **Breaking:** yes" in out
    for heading in ("## Subnet owner: Pre-upgrade", "## Validator: Cutover",
                    "## Miner: Post-upgrade verification"):
        assert heading in out


def test_impact_html_escapes_type_names(capsys):
    _, out, _ = run(capsys, "impact", "--from-spec", "505", "--to-spec", "506", "--format", "html")
    assert out.startswith("<!DOCTYPE html>\n")
    assert "Vec&lt;u64&gt;" in out
    assert "Vec<u64>" not in out


def test_impact_scans_sdk_root(capsys, tmp_path):
    (tmp_path / "owner.py").write_text(
        "subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=[1])\n", encoding="utf-8"
    )
    code, out, _ = run(capsys, "impact", "--from-spec", "505", "--to-spec", "505",
                       "--root", str(tmp_path), "--format", "json")
    assert code == EXIT_ATTENTION
    summary = json.loads(out)["summary"]
    assert summary["changes"] == 0
    assert summary["breaking_sdk_findings"] == 1


def test_impact_unknown_spec_is_input_error(capsys):
    code, out, err = run(capsys, "impact", "--from-spec", "1", "--to-spec", "508")
    assert code == EXIT_INPUT_ERROR
    assert out == ""
    assert err.startswith("error: no built-in Finney snapshot for spec 1")


def test_impact_missing_root_is_input_error(capsys, tmp_path):
    missing = tmp_path / "missing"
    code, _, err = run(capsys, "impact", "--from-spec", "505", "--to-spec", "506", "--root", str(missing))
    assert code == EXIT_INPUT_ERROR
    assert "is not a directory" in err


def test_impact_requires_spec_arguments(capsys):
    code, _, err = run(capsys, "impact", "--from-spec", "505")
    assert code == EXIT_USAGE
    assert "--to-spec" in err


# watch-matrix

def test_watch_matrix_with_breaking_subnet_returns_attention(capsys, tmp_path):
    path = write_json(tmp_path, "subnets.json", SUBNETS)
    code, out, _ = run(capsys, "watch-matrix", "--input", path)
    assert code == EXIT_ATTENTION
    lines = out.splitlines()
    assert lines[0] == "Subnet watch matrix"
    assert "  Subnets with breaking changes: 1" in lines
    rows = [line for line in lines if line.startswith("  - netuid")]
    assert rows[0].startswith("  - netuid 2 (risky): spec 506, tempo 360, next epoch at block 1080")
    assert rows[1].startswith("  - netuid 7 (stable)")
    assert rows[1].endswith("risk ok, flags: none")


def test_watch_matrix_healthy_subnets_return_ok(capsys, tmp_path):
    path = write_json(tmp_path, "subnets.json", SUBNETS[:1])
    code, out, _ = run(capsys, "watch-matrix", "--input", path, "--format", "json",
                       "--block-time", "6")
    assert code == EXIT_OK
    data = json.loads(out)
    assert data["block_time_s"] == 6.0
    assert data["subnets"][0]["blocks_until_next_epoch"] == 50
    assert data["subnets"][0]["eta_seconds"] == 300.0


def test_watch_matrix_accepts_netuid_mapping(capsys, tmp_path):
    path = write_json(tmp_path, "subnets.json", {"7": {k: v for k, v in SUBNETS[0].items() if k != "netuid"}})
    code, out, _ = run(capsys, "watch-matrix", "--input", path, "--format", "markdown")
    assert code == EXIT_OK
    assert "- netuid 7 (stable)" in out


def test_watch_matrix_empty_list(capsys, tmp_path):
    path = write_json(tmp_path, "subnets.json", [])
    code, out, _ = run(capsys, "watch-matrix", "--input", path)
    assert code == EXIT_OK
    assert "Subnets monitored: 0" in out
    assert "Next epoch" not in out
    assert "  (none)" in out


@pytest.mark.parametrize("payload, message", [
    ([{"netuid": 1, "tempo": 10, "current_block": 5}], "spec_version"),
    ([SUBNETS[0], SUBNETS[0]], "duplicate netuid 7"),
    ("not a list", "error:"),
])
def test_watch_matrix_invalid_subnets_are_input_errors(capsys, tmp_path, payload, message):
    path = write_json(tmp_path, "subnets.json", payload)
    code, out, err = run(capsys, "watch-matrix", "--input", path)
    assert code == EXIT_INPUT_ERROR
    assert out == ""
    assert message in err


def test_watch_matrix_invalid_json_is_input_error(capsys, tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    code, _, err = run(capsys, "watch-matrix", "--input", str(path))
    assert code == EXIT_INPUT_ERROR
    assert err.startswith(f"error: invalid JSON in {path}")


def test_watch_matrix_missing_file_is_input_error(capsys, tmp_path):
    code, _, err = run(capsys, "watch-matrix", "--input", str(tmp_path / "missing.json"))
    assert code == EXIT_INPUT_ERROR
    assert "cannot read" in err


def test_watch_matrix_rejects_non_positive_block_time(capsys, tmp_path):
    path = write_json(tmp_path, "subnets.json", SUBNETS)
    code, _, err = run(capsys, "watch-matrix", "--input", path, "--block-time", "0")
    assert code == EXIT_INPUT_ERROR
    assert "block_time_s" in err


# calendar-ics

def test_calendar_defaults_to_ics(capsys, tmp_path):
    path = write_json(tmp_path, "events.json", EVENTS)
    code, out, _ = run(capsys, "calendar-ics", "--input", path, "--calendar-name", "Ops")
    assert code == EXIT_OK
    assert out.startswith("BEGIN:VCALENDAR\r\n")
    assert out.endswith("END:VCALENDAR\r\n")
    assert "X-WR-CALNAME:Ops\r\n" in out
    assert out.index("DTSTART:20261220T120000Z") < out.index("DTSTART:20261221T090000Z")
    assert "DESCRIPTION:spec 508\\, OwnerCutEnabled dropped" in out


def test_calendar_terminal_lists_sorted_events(capsys, tmp_path):
    path = write_json(tmp_path, "events.json", EVENTS)
    code, out, _ = run(capsys, "calendar-ics", "--input", path, "--format", "terminal")
    assert code == EXIT_OK
    assert "  Events: 2" in out
    assert out.index("2026-12-20 12:00 UTC -> 2026-12-20 13:30 UTC: Subnet 3 upgrade") < out.index(
        "2026-12-21 09:00 UTC: Subnet 18 tempo"
    )


def test_calendar_json_includes_events_and_ics(capsys, tmp_path):
    path = write_json(tmp_path, "events.json", EVENTS)
    _, out, _ = run(capsys, "calendar-ics", "--input", path, "--format", "json")
    data = json.loads(out)
    assert [event["start"] for event in data["events"]] == [
        "2026-12-20T12:00:00+00:00",
        "2026-12-21T09:00:00+00:00",
    ]
    assert data["events"][1]["end"] is None
    assert data["ics"].startswith("BEGIN:VCALENDAR")


def test_calendar_is_deterministic(capsys, tmp_path):
    path = write_json(tmp_path, "events.json", EVENTS)
    assert run(capsys, "calendar-ics", "--input", path)[1] == run(capsys, "calendar-ics", "--input", path)[1]


def test_calendar_empty_event_list(capsys, tmp_path):
    path = write_json(tmp_path, "events.json", [])
    code, out, _ = run(capsys, "calendar-ics", "--input", path, "--format", "markdown")
    assert code == EXIT_OK
    assert "- **Events:** 0" in out
    assert "_None._" in out


@pytest.mark.parametrize("payload, message", [
    ({"start": "2026-12-20T12:00:00Z"}, "JSON list of event objects"),
    ([{"subnet_id": 3}], "events[0] is missing required field 'start'"),
    ([{"start": "tomorrow"}], "events[0].start must be an ISO 8601 timestamp"),
    ([{"start": 1700000000}], "events[0].start must be an ISO 8601 timestamp string"),
    ([{"start": "2026-12-20T12:00:00Z", "end": "2026-12-20T11:00:00Z"}], "end precedes start"),
])
def test_calendar_invalid_events_are_input_errors(capsys, tmp_path, payload, message):
    path = write_json(tmp_path, "events.json", payload)
    code, out, err = run(capsys, "calendar-ics", "--input", path)
    assert code == EXIT_INPUT_ERROR
    assert out == ""
    assert message in err


# rollback-plan

def test_rollback_without_migrations_is_reversible(capsys):
    code, out, _ = run(capsys, "rollback-plan", "--current", "1.4.0", "--target", "v1.5.0")
    assert code == EXIT_OK
    assert out.startswith("Rollback plan: v1.5.0 -> v1.4.0\n")
    assert "  Verdict: reversible" in out
    assert "    subnet-node-ctl install --release v1.4.0" in out


def test_rollback_with_irreversible_migration_needs_attention(capsys):
    code, out, _ = run(capsys, "rollback-plan", "--current", "1.4.0", "--target", "1.5.0",
                       "--migration", "weights_u64", "--format", "markdown")
    assert code == EXIT_ATTENTION
    assert "- **Verdict:** irreversible" in out
    assert "## Irreversibility reasons" in out
    assert "```sh\nsystemctl stop subnet-node\n" in out


def test_rollback_reversible_migrations_stay_reversible(capsys):
    code, out, _ = run(capsys, "rollback-plan", "--current", "1.4.0", "--target", "1.5.0",
                       "--reversible-migration", "index_b", "--reversible-migration", "index_a",
                       "--format", "json")
    assert code == EXIT_OK
    data = json.loads(out)
    assert data["verdict"] == "reversible"
    assert [m["name"] for m in data["storage_migrations"]] == ["index_a", "index_b"]


def test_rollback_identical_releases_warns(capsys):
    code, out, _ = run(capsys, "rollback-plan", "--current", "1.4.0", "--target", "1.4.0",
                       "--format", "html")
    assert code == EXIT_OK
    assert "<h2>Warnings</h2>" in out
    assert "<pre><code>systemctl stop subnet-node\n" in out


def test_rollback_invalid_release_is_input_error(capsys):
    code, out, err = run(capsys, "rollback-plan", "--current", "latest", "--target", "1.5.0")
    assert code == EXIT_INPUT_ERROR
    assert out == ""
    assert "current_release must look like" in err


# usage and rendering

def test_help_returns_ok(capsys):
    code, out, _ = run(capsys, "--help")
    assert code == EXIT_OK
    for command in ("demo", "impact", "watch-matrix", "calendar-ics", "rollback-plan"):
        assert command in out


@pytest.mark.parametrize("argv", [
    [],
    ["bogus"],
    ["demo", "--format", "pdf"],
    ["rollback-plan", "--current", "1.0.0"],
    ["demo", "--unknown-flag"],
])
def test_usage_errors_return_usage_code(capsys, argv):
    assert main(argv) == EXIT_USAGE
    assert capsys.readouterr().out == ""


def test_ics_format_only_offered_by_calendar(capsys):
    assert main(["demo", "--format", "ics"]) == EXIT_USAGE


def test_main_uses_sys_argv_when_argv_is_none(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["subnet-upgrade-radar", "demo", "--format", "json"])
    assert main() == EXIT_OK
    assert json.loads(capsys.readouterr().out)["specs"][0] == 504


SAMPLE = Report(
    title="T <x>",
    facts=[("Label", "a & b")],
    sections=[Section("Items", ["one"]), Section("Empty", []), Section("Cmds", ["ls -l"], code=True)],
    data={"b": 1, "a": [1]},
)


def test_render_terminal_layout():
    assert render(SAMPLE, "terminal") == (
        "T <x>\n=====\n  Label: a & b\n\nItems\n-----\n  - one\n\nEmpty\n-----\n  (none)\n"
        "\nCmds\n----\n    ls -l\n"
    )


def test_render_markdown_layout():
    assert render(SAMPLE, "markdown") == (
        "# T <x>\n\n- **Label:** a & b\n\n## Items\n\n- one\n\n## Empty\n\n_None._\n"
        "\n## Cmds\n\n```sh\nls -l\n```\n"
    )


def test_render_html_escapes_everything():
    out = render(SAMPLE, "html")
    assert "<title>T &lt;x&gt;</title>" in out
    assert "<dt>Label</dt><dd>a &amp; b</dd>" in out
    assert "<p>None.</p>" in out
    assert out.endswith("</body>\n</html>\n")


def test_render_json_is_key_sorted():
    assert render(SAMPLE, "json") == '{\n  "a": [\n    1\n  ],\n  "b": 1\n}\n'


def test_render_prefers_raw_alternate():
    report = Report("T", [], [], {}, raw={"ics": "RAW"})
    assert render(report, "ics") == "RAW"
    assert render(report, "json") == "{}\n"


def test_module_has_no_third_party_imports():
    source = Path(cli_v2.__file__).read_text(encoding="utf-8")
    imports = {
        line.split()[1].split(".")[0]
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and not line.startswith("from .")
    }
    assert imports <= {"__future__", "argparse", "html", "json", "sys", "dataclasses", "datetime",
                       "pathlib", "typing"}
