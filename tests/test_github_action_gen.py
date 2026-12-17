import re

import pytest

from subnet_upgrade_radar.github_action_gen import (
    AFTER_SNAPSHOT_PATH,
    BEFORE_SNAPSHOT_PATH,
    PINNED_ACTIONS,
    generate_upgrade_radar_workflow,
)


def _uses_lines(workflow):
    return [line.strip() for line in workflow.splitlines() if line.strip().startswith("uses:")]


def test_default_workflow_contents():
    workflow = generate_upgrade_radar_workflow()
    assert workflow.startswith("name: subnet-upgrade-radar\n")
    assert workflow.endswith("\n") and not workflow.endswith("\n\n")
    assert "    - cron: '0 6 * * *'\n" in workflow
    assert "          python-version: '3.12'\n" in workflow
    assert "python -m subnet_upgrade_radar.cli scan --root '.' --format markdown\n" in workflow
    assert (
        f"python -m subnet_upgrade_radar.cli diff --before {BEFORE_SNAPSHOT_PATH} "
        f"--after {AFTER_SNAPSHOT_PATH} --format markdown\n"
    ) in workflow
    assert "|| test $? -eq 2" not in workflow
    assert "\t" not in workflow


def test_least_privilege_permissions():
    workflow = generate_upgrade_radar_workflow()
    assert "\npermissions:\n  contents: read\n" in workflow
    assert "    permissions:\n      contents: read\n" in workflow
    assert "write" not in workflow
    assert "secrets." not in workflow
    assert "persist-credentials: false" in workflow


def test_all_actions_pinned_to_full_sha():
    uses = _uses_lines(generate_upgrade_radar_workflow())
    assert len(uses) == len(PINNED_ACTIONS)
    for line in uses:
        assert re.fullmatch(r"uses: [\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), line
    for action, (sha, _tag) in PINNED_ACTIONS.items():
        assert f"uses: {action}@{sha}" in "\n".join(uses)


def test_deterministic_output():
    kwargs = dict(python_version="3.11", scan_root="src/neurons", schedule_cron="15 3 * * 1", fail_on_breaking=False)
    assert generate_upgrade_radar_workflow(**kwargs) == generate_upgrade_radar_workflow(**kwargs)
    assert generate_upgrade_radar_workflow() == generate_upgrade_radar_workflow()


def test_custom_arguments_are_rendered():
    workflow = generate_upgrade_radar_workflow(
        python_version="3.10", scan_root="src/my_subnet-v2", schedule_cron="*/30 1-5 1,15 JAN MON"
    )
    assert "python-version: '3.10'" in workflow
    assert "scan --root 'src/my_subnet-v2'" in workflow
    assert "- cron: '*/30 1-5 1,15 JAN MON'" in workflow


def test_fail_on_breaking_false_tolerates_only_exit_code_2():
    workflow = generate_upgrade_radar_workflow(fail_on_breaking=False)
    run_lines = [line for line in workflow.splitlines() if "subnet_upgrade_radar.cli" in line]
    assert len(run_lines) == 2
    assert all(line.endswith(" || test $? -eq 2") for line in run_lines)
    assert "continue-on-error" not in workflow


def test_diff_step_runs_only_when_snapshots_exist():
    workflow = generate_upgrade_radar_workflow()
    assert (
        f"if: hashFiles('{BEFORE_SNAPSHOT_PATH}') != '' && hashFiles('{AFTER_SNAPSHOT_PATH}') != ''"
        in workflow
    )


@pytest.mark.parametrize("version", ["3.10", "3.13", "3.9"])
def test_valid_python_versions(version):
    assert f"python-version: '{version}'" in generate_upgrade_radar_workflow(python_version=version)


@pytest.mark.parametrize("version", ["", "3", "2.7", "3.12.1", "3.012", "latest", "3.12'\nx: y", " 3.12"])
def test_invalid_python_version_rejected(version):
    with pytest.raises(ValueError):
        generate_upgrade_radar_workflow(python_version=version)


@pytest.mark.parametrize(
    "root",
    ["", "/etc", "../outside", "src/../..", "-rf", "src dir", "src;rm -rf /", "$(id)", "a'b", "src\nx"],
)
def test_invalid_scan_root_rejected(root):
    with pytest.raises(ValueError):
        generate_upgrade_radar_workflow(scan_root=root)


@pytest.mark.parametrize(
    "cron", ["", "0 6 * *", "0 6 * * * *", "0  6 * * *", " 0 6 * * *", "0 6 * * *\n", "0 6 * * '", "@daily"]
)
def test_invalid_schedule_cron_rejected(cron):
    with pytest.raises(ValueError):
        generate_upgrade_radar_workflow(schedule_cron=cron)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"python_version": 3.12},
        {"scan_root": None},
        {"schedule_cron": b"0 6 * * *"},
        {"fail_on_breaking": "false"},
        {"fail_on_breaking": 0},
    ],
)
def test_wrong_types_rejected(kwargs):
    with pytest.raises(TypeError):
        generate_upgrade_radar_workflow(**kwargs)


def test_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        generate_upgrade_radar_workflow("3.12")  # type: ignore[misc]
