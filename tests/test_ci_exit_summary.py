import json

import pytest

from subnet_upgrade_radar.ci_exit_summary import (
    EXIT_BREAKING,
    EXIT_OK,
    EXIT_WARNING,
    SummaryRow,
    build_summary,
    render_json,
    render_terminal,
)
from subnet_upgrade_radar.diff import MetadataChange
from subnet_upgrade_radar.sdk_scan import SdkFinding


def _sdk(rule_id="SDK001", severity="breaking", relpath="miner/neuron.py", line=12, message="Legacy call."):
    return SdkFinding(
        rule_id=rule_id,
        severity=severity,
        relpath=relpath,
        line=line,
        message=message,
        migration_hint="Use the v2 call.",
    )


def _meta(kind="call_removed", item="sudo_set_weights", severity="breaking", detail="Extrinsic removed."):
    return MetadataChange(kind=kind, pallet="SubtensorModule", item=item, severity=severity, detail=detail)


def test_no_findings_is_ok():
    summary = build_summary([])
    assert summary.exit_code == EXIT_OK
    assert summary.status == "ok"
    assert summary.rows == ()
    assert summary.counts == {"breaking": 0, "warning": 0, "info": 0}
    assert build_summary(None) == summary


def test_breaking_finding_maps_to_breaking_exit_code():
    summary = build_summary([_sdk(severity="warning"), _meta()])
    assert summary.exit_code == EXIT_BREAKING
    assert summary.status == "breaking"
    assert summary.counts == {"breaking": 1, "warning": 1, "info": 0}


def test_breaking_fails_even_when_warnings_are_allowed():
    assert build_summary([_meta()], fail_on_warning=False).exit_code == EXIT_BREAKING


def test_warning_only_maps_to_warning_exit_code():
    summary = build_summary([_sdk(severity="warning")])
    assert summary.exit_code == EXIT_WARNING
    assert summary.status == "warning"


def test_warning_only_passes_when_warnings_are_allowed():
    summary = build_summary([_sdk(severity="warning")], fail_on_warning=False)
    assert summary.exit_code == EXIT_OK
    assert summary.status == "ok"
    assert summary.counts["warning"] == 1


def test_info_findings_never_fail():
    summary = build_summary([_meta(severity="info")])
    assert summary.exit_code == EXIT_OK
    assert summary.counts == {"breaking": 0, "warning": 0, "info": 1}


def test_unknown_or_missing_severity_is_treated_as_warning():
    summary = build_summary([_sdk(severity="critical"), _meta(severity=None)])
    assert [row.level for row in summary.rows] == ["warning", "warning"]
    assert summary.exit_code == EXIT_WARNING


def test_severity_is_case_insensitive():
    assert build_summary([_sdk(severity=" Breaking ")]).rows[0].level == "breaking"


def test_rows_are_deduplicated_and_sorted_by_severity():
    findings = [
        _sdk(rule_id="SDK002", severity="warning"),
        _meta(severity="info"),
        _sdk(rule_id="SDK001"),
        _sdk(rule_id="SDK001"),
    ]
    rows = build_summary(findings).rows
    assert [(row.level, row.rule_id) for row in rows] == [
        ("breaking", "SDK001"),
        ("warning", "SDK002"),
        ("info", "META:call_removed"),
    ]


def test_order_of_input_does_not_change_output():
    findings = [_sdk(rule_id=f"SDK00{i}", severity=sev) for i, sev in enumerate(["warning", "breaking", "info"])]
    forward = build_summary(findings)
    backward = build_summary(list(reversed(findings)))
    assert render_terminal(forward) == render_terminal(backward)
    assert render_json(forward) == render_json(backward)


def test_sdk_row_normalization():
    row = build_summary([_sdk(line=7, message="  multi\n line  ")]).rows[0]
    assert row == SummaryRow(0, "breaking", "SDK001", "miner/neuron.py:7", "multi line")


def test_sdk_row_defaults_for_blank_fields():
    row = build_summary([_sdk(rule_id="", relpath="", line=0, message="")]).rows[0]
    assert row.rule_id == "SDK-UNKNOWN"
    assert row.location == "?"
    assert row.message == "Legacy SDK usage matched rule SDK-UNKNOWN."


def test_metadata_row_normalization_and_defaults():
    rows = build_summary([_meta(), _meta(kind="pallet_removed", item=None, detail="")]).rows
    assert rows[0] == SummaryRow(0, "breaking", "META:call_removed", "SubtensorModule.sudo_set_weights", "Extrinsic removed.")
    assert rows[1].location == "SubtensorModule"
    assert rows[1].message == "Runtime metadata change pallet_removed on SubtensorModule."


def test_rejects_unsupported_findings():
    with pytest.raises(TypeError, match="dict"):
        build_summary([{"severity": "breaking"}])


def test_terminal_render_for_empty_summary():
    assert render_terminal(build_summary([])) == (
        "subnet-upgrade-radar CI: OK (exit 0) - 0 breaking, 0 warning, 0 info\nNo findings.\n"
    )


def test_terminal_render_table():
    text = render_terminal(build_summary([_sdk(), _meta(severity="warning")]))
    assert text == (
        "subnet-upgrade-radar CI: BREAKING (exit 2) - 1 breaking, 1 warning, 0 info\n"
        "LEVEL     RULE               LOCATION              MESSAGE\n"
        + "-" * 80
        + "\n"
        "breaking  SDK001             miner/neuron.py:12    Legacy call.\n"
        "warning   META:call_removed  SubtensorModule.s...  Extrinsic removed.\n"
    )


def test_terminal_render_fits_width_and_clips_long_text():
    finding = _sdk(rule_id="R" * 50, relpath="a/" * 40 + "x.py", message="m" * 200)
    for width in (40, 80, 120):
        lines = render_terminal(build_summary([finding]), width=width).splitlines()
        assert all(len(line) <= width for line in lines)
        assert lines[-1].endswith("...")


def test_terminal_render_caps_rows_for_single_screen():
    findings = [_sdk(rule_id=f"SDK{i:03d}") for i in range(30)]
    lines = render_terminal(build_summary(findings), max_rows=5).splitlines()
    assert len(lines) == 1 + 2 + 5 + 1
    assert lines[-1] == "... and 25 more finding(s); see the JSON summary for the full list."
    assert "SDK004" in lines[-2]


def test_terminal_render_with_zero_rows_shows_only_header_and_overflow():
    lines = render_terminal(build_summary([_sdk()]), max_rows=0).splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("... and 1 more finding(s)")


def test_terminal_render_rejects_bad_arguments():
    summary = build_summary([])
    with pytest.raises(ValueError, match="width"):
        render_terminal(summary, width=10)
    with pytest.raises(ValueError, match="max_rows"):
        render_terminal(summary, max_rows=-1)


def test_json_render_contains_full_summary():
    findings = [_sdk(rule_id=f"SDK{i:03d}", severity="warning") for i in range(30)]
    document = json.loads(render_json(build_summary(findings)))
    assert document["status"] == "warning"
    assert document["exit_code"] == EXIT_WARNING
    assert document["fail_on_warning"] is True
    assert document["counts"] == {"breaking": 0, "warning": 30, "info": 0}
    assert len(document["findings"]) == 30
    assert document["findings"][0] == {
        "level": "warning",
        "rule_id": "SDK000",
        "location": "miner/neuron.py:12",
        "message": "Legacy call.",
    }


def test_json_render_is_stable_text():
    text = render_json(build_summary([]))
    assert text == (
        "{\n"
        '  "counts": {\n'
        '    "breaking": 0,\n'
        '    "info": 0,\n'
        '    "warning": 0\n'
        "  },\n"
        '  "exit_code": 0,\n'
        '  "fail_on_warning": true,\n'
        '  "findings": [],\n'
        '  "status": "ok"\n'
        "}\n"
    )
