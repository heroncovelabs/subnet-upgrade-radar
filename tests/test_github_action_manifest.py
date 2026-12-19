import pytest

from subnet_upgrade_radar.github_action_gen import PINNED_ACTIONS
from subnet_upgrade_radar.github_action_manifest import (
    ACTION_INPUTS,
    ACTION_REPOSITORY,
    render_action_yml,
    render_workflow_snippet,
    validate_action_yml,
    validate_workflow_snippet,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_action_yml_default_render_is_valid_and_deterministic():
    action = render_action_yml()
    assert action == render_action_yml()
    assert action.startswith("name: subnet-upgrade-radar\n")
    assert action.endswith("\n") and not action.endswith("\n\n")
    assert "  using: composite\n" in action
    assert "    default: '3.12'\n" in action
    for name in ACTION_INPUTS:
        assert f"\n  {name}:\n" in action
    assert validate_action_yml(action) == []


def test_action_yml_pins_setup_python_and_passes_inputs_through_env():
    action = render_action_yml()
    sha, tag = PINNED_ACTIONS["actions/setup-python"]
    assert f"      uses: actions/setup-python@{sha} # {tag}\n" in action
    assert "        RADAR_SCAN_ROOT: ${{ inputs.scan-root }}\n" in action
    assert 'scan --root "$RADAR_SCAN_ROOT" --format markdown || status=$?\n' in action
    assert 'diff --before "$RADAR_BEFORE" --after "$RADAR_AFTER" --format markdown' in action
    assert "      if: inputs.before != '' && inputs.after != ''\n" in action
    script_lines = [line for line in action.splitlines() if line.startswith("        ") and "python -m" in line]
    assert script_lines and all("${{" not in line for line in script_lines)


def test_action_yml_custom_python_version():
    action = render_action_yml(python_version="3.11")
    assert "    default: '3.11'\n" in action
    assert validate_action_yml(action) == []


@pytest.mark.parametrize("version", ["3", "3.12.1", "2.7", "3.12'\nx: y", ""])
def test_action_yml_rejects_bad_python_version(version):
    with pytest.raises(ValueError):
        render_action_yml(python_version=version)


def test_action_yml_rejects_non_str_python_version():
    with pytest.raises(TypeError):
        render_action_yml(python_version=3.12)


def test_workflow_snippet_default_render_is_valid():
    workflow = render_workflow_snippet(ref="v1")
    assert workflow == render_workflow_snippet(ref="v1")
    assert f"        uses: {ACTION_REPOSITORY}@v1\n" in workflow
    assert "          python-version: '3.12'\n" in workflow
    assert "          scan-root: '.'\n" in workflow
    assert "          fail-on-breaking: 'true'\n" in workflow
    assert "before:" not in workflow and "after:" not in workflow
    assert "permissions:\n  contents: read\n" in workflow
    sha, tag = PINNED_ACTIONS["actions/checkout"]
    assert f"        uses: actions/checkout@{sha} # {tag}\n" in workflow
    assert validate_workflow_snippet(workflow) == []


def test_workflow_snippet_with_snapshots_and_sha_ref():
    workflow = render_workflow_snippet(
        ref=SHA,
        python_version="3.10",
        scan_root="subnets/sn18",
        before=".upgrade-radar/current.json",
        after=".upgrade-radar/target.json",
        fail_on_breaking=False,
    )
    assert f"@{SHA}\n" in workflow
    assert "          scan-root: 'subnets/sn18'\n" in workflow
    assert "          before: '.upgrade-radar/current.json'\n" in workflow
    assert "          after: '.upgrade-radar/target.json'\n" in workflow
    assert "          fail-on-breaking: 'false'\n" in workflow
    assert validate_workflow_snippet(workflow) == []


@pytest.mark.parametrize("ref", ["main", "v1.2.3.4", "1.2.3", SHA.upper(), SHA[:-1], "v1; rm -rf /", ""])
def test_workflow_snippet_rejects_bad_ref(ref):
    with pytest.raises(ValueError):
        render_workflow_snippet(ref=ref)


@pytest.mark.parametrize("ref", ["v1", "v1.2", "v1.2.3", SHA])
def test_workflow_snippet_accepts_tags_and_shas(ref):
    assert validate_workflow_snippet(render_workflow_snippet(ref=ref)) == []


@pytest.mark.parametrize("scan_root", ["/etc", "../outside", "a/../../b", "-rf", "a b", "x'y", ""])
def test_workflow_snippet_rejects_unsafe_scan_root(scan_root):
    with pytest.raises(ValueError):
        render_workflow_snippet(ref="v1", scan_root=scan_root)


def test_workflow_snippet_requires_both_snapshots():
    with pytest.raises(ValueError, match="together"):
        render_workflow_snippet(ref="v1", before="a.json")
    with pytest.raises(ValueError, match="together"):
        render_workflow_snippet(ref="v1", after="b.json")


def test_workflow_snippet_rejects_unsafe_snapshot_path():
    with pytest.raises(ValueError, match="before"):
        render_workflow_snippet(ref="v1", before="../a.json", after="b.json")


@pytest.mark.parametrize(
    "kwargs",
    [{"ref": 1}, {"ref": "v1", "scan_root": None}, {"ref": "v1", "fail_on_breaking": "yes"}],
)
def test_workflow_snippet_type_errors(kwargs):
    with pytest.raises(TypeError):
        render_workflow_snippet(**kwargs)


@pytest.mark.parametrize("text", [None, "", "   \n", 42])
def test_validators_reject_empty_or_non_string(text):
    assert validate_action_yml(text) == ["document must be a non-empty string"]
    assert validate_workflow_snippet(text) == ["document must be a non-empty string"]


def test_validate_action_yml_detects_tabs_missing_newline_and_keys():
    action = render_action_yml().replace("author: heroncovelabs", "author:\theroncovelabs").rstrip("\n")
    action = action.replace("description: Diff", "summary: Diff", 1)
    errors = validate_action_yml(action)
    assert "document must not contain tab characters" in errors
    assert "document must end with a newline" in errors
    assert "missing top-level key 'description'" in errors


def test_validate_action_yml_requires_composite():
    errors = validate_action_yml(render_action_yml().replace("using: composite", "using: node20"))
    assert errors == ["runs.using must be 'composite'"]


def test_validate_action_yml_detects_unpinned_action():
    sha, _ = PINNED_ACTIONS["actions/setup-python"]
    errors = validate_action_yml(render_action_yml().replace(sha, "v5"))
    assert errors == ["step 1: actions/setup-python must be pinned to a full commit SHA"]


def test_validate_action_yml_detects_script_injection():
    action = render_action_yml().replace('--root "$RADAR_SCAN_ROOT"', "--root ${{ inputs.scan-root }}")
    assert validate_action_yml(action) == ["step 3: run script must not interpolate ${{ }} expressions"]


def test_validate_action_yml_detects_inline_run_injection():
    action = render_action_yml().replace('"$GITHUB_ACTION_PATH"', "${{ github.action_path }}")
    assert validate_action_yml(action) == ["step 2: run script must not interpolate ${{ }} expressions"]


def test_validate_action_yml_requires_shell_on_run_steps():
    action = render_action_yml().replace(
        "    - name: Install subnet-upgrade-radar\n      shell: bash\n",
        "    - name: Install subnet-upgrade-radar\n",
    )
    assert validate_action_yml(action) == ["step 2: composite run steps must set shell"]


def test_validate_action_yml_detects_undeclared_inputs():
    action = render_action_yml().replace("  fail-on-breaking:\n", "  fail-fast:\n")
    assert validate_action_yml(action) == [
        "input 'fail-on-breaking' is not declared",
        "referenced input 'fail-on-breaking' is not declared",
    ]


def test_validate_action_yml_requires_steps():
    action = render_action_yml().split("  steps:\n")[0]
    assert validate_action_yml(action) == ["runs.steps must contain at least one step"]


def test_validate_action_yml_rejects_malformed_uses():
    action = render_action_yml().replace("uses: actions/setup-python@", "uses: actions/setup-python#")
    assert validate_action_yml(action) == ["step 1: uses must be 'owner/repo@ref'"]


def test_validate_workflow_detects_write_permissions():
    workflow = render_workflow_snippet(ref="v1").replace("  contents: read\n", "  contents: write\n")
    assert validate_workflow_snippet(workflow) == [
        "workflow must not grant write permissions",
        "permissions must include 'contents: read'",
    ]


def test_validate_workflow_detects_write_all():
    workflow = render_workflow_snippet(ref="v1").replace("permissions:\n  contents: read\n", "permissions: write-all\n")
    assert validate_workflow_snippet(workflow) == ["workflow must not grant write permissions"]


def test_validate_workflow_requires_radar_step():
    workflow = render_workflow_snippet(ref="v1").replace(ACTION_REPOSITORY, "someone/other-action")
    errors = validate_workflow_snippet(workflow)
    assert f"no step uses {ACTION_REPOSITORY}" in errors
    assert "step 2: someone/other-action must be pinned to a full commit SHA" in errors


def test_validate_workflow_rejects_branch_ref_for_radar():
    workflow = render_workflow_snippet(ref="v1").replace(f"{ACTION_REPOSITORY}@v1", f"{ACTION_REPOSITORY}@main")
    assert validate_workflow_snippet(workflow) == [f"step 2: {ACTION_REPOSITORY} must use a commit SHA or release tag"]


def test_validate_workflow_detects_unpinned_checkout():
    sha, _ = PINNED_ACTIONS["actions/checkout"]
    workflow = render_workflow_snippet(ref="v1").replace(sha, "v4")
    assert validate_workflow_snippet(workflow) == ["step 1: actions/checkout must be pinned to a full commit SHA"]


def test_validate_workflow_detects_unknown_action_input():
    workflow = render_workflow_snippet(ref="v1") + "          token: hunter2\n"
    assert validate_workflow_snippet(workflow) == ["unknown action input 'token'"]


def test_validate_workflow_detects_missing_top_level_keys():
    workflow = render_workflow_snippet(ref="v1").replace("on:\n", "triggers:\n")
    assert validate_workflow_snippet(workflow) == ["missing top-level key 'on'"]
