import pytest

from subnet_upgrade_radar.diff import MetadataChange
from subnet_upgrade_radar.github_action_reporter import (
    ISSUE_MARKER_PREFIX,
    find_existing_issue,
    issue_fingerprint,
    render_annotations,
    render_issue_body,
    render_step_summary,
    write_step_summary,
)
from subnet_upgrade_radar.sdk_scan import SdkFinding


def sdk(rule_id="SDK001", severity="breaking", relpath="miner/neuron.py", line=3,
        message="Legacy extrinsic.", hint="Use v2."):
    return SdkFinding(rule_id=rule_id, severity=severity, relpath=relpath, line=line,
                      message=message, migration_hint=hint)


def meta(kind="storage_type_changed", pallet="SubtensorModule", item="SubnetEmissionWeights",
         severity="breaking", detail="Storage SubtensorModule.SubnetEmissionWeights changed."):
    return MetadataChange(kind=kind, pallet=pallet, item=item, severity=severity, detail=detail)


# --- annotations -----------------------------------------------------------


def test_sdk_finding_annotation_targets_file_and_line():
    assert render_annotations([sdk()]) == [
        "::error file=miner/neuron.py,line=3,title=SDK001::Legacy extrinsic.%0AUse v2."
    ]


def test_metadata_change_annotation_has_no_location():
    assert render_annotations([meta()]) == [
        "::error title=META%3Astorage_type_changed::Storage SubtensorModule.SubnetEmissionWeights changed."
    ]


@pytest.mark.parametrize(
    ("severity", "command"),
    [("breaking", "error"), ("warning", "warning"), ("info", "notice"), ("odd", "warning"), (None, "warning")],
)
def test_severity_maps_to_workflow_command(severity, command):
    (annotation,) = render_annotations([sdk(severity=severity)])
    assert annotation.startswith(f"::{command} ")


def test_annotation_escapes_message_and_properties():
    finding = sdk(relpath="dir,x/a:b.py", message="100% done\r\nnext", hint="")
    assert render_annotations([finding]) == [
        "::error file=dir%2Cx/a%3Ab.py,line=3,title=SDK001::100%25 done%0D%0Anext"
    ]


def test_annotations_deduplicate_and_sort_by_severity_then_location():
    findings = [
        sdk(rule_id="SDK003", severity="warning", relpath="b.py", line=9),
        sdk(relpath="b.py", line=2),
        sdk(relpath="a.py", line=7),
        sdk(relpath="a.py", line=7),
        meta(severity="info"),
    ]
    annotations = render_annotations(findings)
    assert [a.split("::")[1] for a in annotations] == [
        "error file=a.py,line=7,title=SDK001",
        "error file=b.py,line=2,title=SDK001",
        "warning file=b.py,line=9,title=SDK003",
        "notice title=META%3Astorage_type_changed",
    ]
    assert render_annotations(reversed(findings)) == annotations


def test_malformed_sdk_fields_fall_back_to_safe_defaults():
    finding = sdk(rule_id=" ", relpath="/abs/../C:/repo/./x.py", line=0, message="", hint=None)
    assert render_annotations([finding]) == [
        "::error file=abs/C%3A/repo/x.py,line=1,title=SDK-UNKNOWN::"
        "Legacy SDK usage matched rule SDK-UNKNOWN."
    ]
    assert render_annotations([sdk(relpath="C:\\repo\\x.py", line=True)])[0].startswith(
        "::error file=repo/x.py,line=1,"
    )


def test_blank_metadata_detail_uses_qualified_name():
    (annotation,) = render_annotations([meta(kind="pallet_removed", item=None, detail="")])
    assert annotation == (
        "::error title=META%3Apallet_removed::Runtime metadata change pallet_removed on SubtensorModule."
    )


def test_empty_or_none_findings_produce_no_annotations():
    assert render_annotations([]) == []
    assert render_annotations(None) == []


def test_unsupported_finding_type_raises():
    with pytest.raises(TypeError, match="SdkFinding or MetadataChange"):
        render_annotations([{"rule_id": "SDK001"}])


# --- step summary -----------------------------------------------------------


def test_step_summary_lists_counts_and_findings_table():
    summary = render_step_summary([sdk(), sdk(), meta(severity="info"),
                                   sdk(rule_id="SDK003", severity="warning", hint="")])
    assert summary == (
        "## Subnet upgrade radar\n"
        "\n"
        "**3 finding(s):** 1 error, 1 warning, 1 notice\n"
        "\n"
        "| Severity | Rule | Location | Message |\n"
        "| --- | --- | --- | --- |\n"
        "| error | SDK001 | `miner/neuron.py:3` | Legacy extrinsic. Use v2. |\n"
        "| warning | SDK003 | `miner/neuron.py:3` | Legacy extrinsic. |\n"
        "| notice | META:storage_type_changed | runtime metadata "
        "| Storage SubtensorModule.SubnetEmissionWeights changed. |\n"
    )


def test_step_summary_without_findings():
    assert render_step_summary(None) == "## Subnet upgrade radar\n\nNo upgrade compatibility findings.\n"
    assert render_step_summary([], title="Finney 508").startswith("## Finney 508\n")
    assert render_step_summary([], title="  ").startswith("## Subnet upgrade radar\n")


def test_step_summary_escapes_table_breaking_characters():
    summary = render_step_summary([sdk(message="a | b\nc \\ d", hint="")])
    assert "| a \\| b c \\\\ d |" in summary
    assert summary.count("\n") == 7


def test_write_step_summary_appends_to_github_file(tmp_path):
    target = tmp_path / "summary.md"
    target.write_text("existing\n", encoding="utf-8")
    environ = {"GITHUB_STEP_SUMMARY": str(target)}
    assert write_step_summary("## one\n", environ=environ) is True
    assert write_step_summary("## two\n", environ=environ) is True
    assert target.read_text(encoding="utf-8") == "existing\n## one\n## two\n"


@pytest.mark.parametrize("environ", [{}, {"GITHUB_STEP_SUMMARY": ""}, {"GITHUB_STEP_SUMMARY": "  "}])
def test_write_step_summary_is_noop_outside_actions(environ):
    assert write_step_summary("## x\n", environ=environ) is False


def test_write_step_summary_reads_process_environment(tmp_path, monkeypatch):
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    assert write_step_summary("ok\n") is True
    assert target.read_text(encoding="utf-8") == "ok\n"


# --- issue bodies -----------------------------------------------------------


def test_issue_body_has_marker_table_and_run_link():
    findings = [sdk(), meta()]
    body = render_issue_body(findings, run_url="https://github.com/o/r/actions/runs/42")
    lines = body.splitlines()
    assert lines[0] == f"{ISSUE_MARKER_PREFIX}{issue_fingerprint(findings)} -->"
    assert lines[1] == "## Subnet upgrade radar findings"
    assert "The upgrade radar reported **2 unique finding(s)** (2 error, 0 warning, 0 notice)." in lines
    assert "| error | SDK001 | `miner/neuron.py:3` | Legacy extrinsic. Use v2. |" in lines
    assert lines[-1] == "Workflow run: https://github.com/o/r/actions/runs/42"
    assert body.endswith("\n")


def test_issue_body_omits_blank_run_url_and_handles_no_findings():
    body = render_issue_body([], run_url="  ")
    assert "Workflow run" not in body
    assert body.splitlines()[-1] == "No upgrade compatibility findings."


def test_issue_body_is_deduplicated_and_order_independent():
    findings = [sdk(), meta(), sdk(relpath="a.py")]
    duplicated = [*findings, sdk(), meta()]
    assert render_issue_body(duplicated) == render_issue_body(reversed(findings))
    assert render_issue_body(duplicated).count("| SDK001 | `miner/neuron.py:3`") == 1


def test_fingerprint_is_stable_and_sensitive_to_content():
    base = issue_fingerprint([sdk(), meta()])
    assert len(base) == 64
    assert base == issue_fingerprint(iter([meta(), sdk(), sdk()]))
    assert base != issue_fingerprint([sdk(line=4), meta()])
    assert base != issue_fingerprint([sdk()])
    assert issue_fingerprint([]) == issue_fingerprint(None)


def test_find_existing_issue_matches_on_fingerprint():
    body = render_issue_body([sdk(), meta()])
    existing = [
        None,
        "manually filed issue without marker",
        render_issue_body([sdk(line=99)]),
        render_issue_body([meta(), sdk()], run_url="https://github.com/o/r/actions/runs/7"),
    ]
    assert find_existing_issue(body, existing) == 3
    assert find_existing_issue(body, existing[:3]) is None
    assert find_existing_issue(body, []) is None


def test_find_existing_issue_requires_marker_in_new_body():
    assert find_existing_issue("no marker", [render_issue_body([sdk()])]) is None
