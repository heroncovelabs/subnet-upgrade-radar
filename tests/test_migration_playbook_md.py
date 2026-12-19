import json

import pytest

from subnet_upgrade_radar import MetadataChange, diff_runtime_metadata
from subnet_upgrade_radar.migration_playbook_md import (
    COMMIT_FILE,
    FREEZE_FILE,
    build_migration_playbook,
    render_playbook_markdown,
)

BEFORE = {
    "spec_version": 505,
    "pallets": {
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights"],
            "storage": {"SubnetEmissionWeights": "Vec<u16>"},
        }
    },
}
AFTER = {
    "spec_version": 506,
    "pallets": {
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights_v2"],
            "storage": {"SubnetEmissionWeights": "Vec<u64>"},
        }
    },
}
CHANGES = diff_runtime_metadata(BEFORE, AFTER)


def _playbook(**overrides):
    kwargs = {"current_version": "8.5.1", "target_version": "9.0.0"}
    kwargs.update(overrides)
    return build_migration_playbook(7, 505, 506, CHANGES, **kwargs)


def _titles(playbook):
    return [step["title"] for step in playbook["steps"]]


def test_happy_path_orders_steps_with_exact_commands():
    playbook = _playbook()
    assert playbook["netuid"] == 7
    assert playbook["network"] == "finney"
    assert playbook["breaking"] is True
    assert [step["number"] for step in playbook["steps"]] == list(range(1, 9))
    assert _titles(playbook) == [
        "Snapshot the current build",
        "Run the baseline test suite against spec 505",
        "Upgrade bittensor to 9.0.0",
        "[breaking] Update decoders and encoders for storage "
        "SubtensorModule.SubnetEmissionWeights to its new type.",
        "[breaking] Replace submissions of extrinsic "
        "SubtensorModule.sudo_set_subnet_emission_weights with its supported successor.",
        "Run the full test suite against spec 506",
        "Deploy on finney netuid 7 once the runtime upgrade lands",
        "Verify the subnet after cutover",
    ]
    steps = playbook["steps"]
    assert steps[0]["commands"] == [
        f"git rev-parse HEAD > {COMMIT_FILE}",
        f"python -m pip freeze > {FREEZE_FILE}",
    ]
    assert steps[1]["commands"] == ["python -m pytest -q tests"]
    assert steps[2]["commands"] == [
        "python -m pip install bittensor==9.0.0",
        "python -m pip show bittensor",
    ]
    assert steps[2]["checks"] == ["pip reports Version: 9.0.0 for bittensor."]
    assert steps[3]["commands"] == ["python -m pytest -q tests -k SubnetEmissionWeights"]
    assert steps[4]["commands"] == [
        "python -m pytest -q tests -k sudo_set_subnet_emission_weights"
    ]
    assert steps[6]["commands"] == []
    assert "spec_version 506" in steps[6]["checks"][0]


def test_rollback_restores_snapshot_and_checks_version():
    rollback = _playbook()["rollback"]
    assert rollback["commands"] == [
        f'git checkout "$(cat {COMMIT_FILE})"',
        f"python -m pip install -r {FREEZE_FILE}",
        "python -m pip show bittensor",
        "python -m pytest -q tests",
    ]
    assert rollback["checks"][:3] == [
        f"git rev-parse HEAD matches {COMMIT_FILE}.",
        "pip reports Version: 8.5.1 for bittensor.",
        "Every test passes on the restored build.",
    ]
    assert "spec 506" in rollback["checks"][3]
    assert len(rollback["triggers"]) == 3


def test_output_is_independent_of_change_order_and_duplicates():
    forward = _playbook()
    shuffled = build_migration_playbook(
        7, 505, 506, list(reversed(CHANGES)) + CHANGES[:1],
        current_version="8.5.1", target_version="9.0.0",
    )
    assert forward == shuffled
    assert render_playbook_markdown(forward) == render_playbook_markdown(shuffled)


def test_result_is_json_serializable():
    playbook = _playbook()
    assert json.loads(json.dumps(playbook)) == playbook


def test_no_changes_and_no_version_pin():
    playbook = build_migration_playbook(1, None, None)
    assert playbook["breaking"] is False
    assert _titles(playbook) == [
        "Snapshot the current build",
        "Run the baseline test suite against spec unknown",
        "Run the full test suite against spec unknown",
        "Deploy on finney netuid 1 once the runtime upgrade lands",
        "Verify the subnet after cutover",
    ]
    assert "python -m pip show bittensor" not in playbook["rollback"]["commands"]
    assert all("Version:" not in check for check in playbook["rollback"]["checks"])
    markdown = render_playbook_markdown(playbook)
    assert markdown.startswith("# Subnet 1 upgrade playbook: spec unknown -> unknown\n")
    assert "- bittensor:" not in markdown


def test_changes_none_is_empty():
    assert build_migration_playbook(1, 1, 2, None) == build_migration_playbook(1, 1, 2, [])


def test_test_paths_are_quoted_and_deduplicated():
    playbook = _playbook(test_paths=["tests/unit", "tests/my suite", "tests/unit"])
    assert playbook["steps"][1]["commands"] == [
        "python -m pytest -q tests/unit 'tests/my suite'"
    ]


def test_mapping_changes_and_keyword_fallbacks():
    changes = [
        {"kind": "pallet_removed", "pallet": "Legacy", "item": None, "severity": "breaking"},
        {"kind": "metadata_tweak", "pallet": "Mod", "item": "odd-name", "severity": "info"},
        {"kind": "call_removed", "pallet": "my pallet", "item": "x y", "severity": "breaking"},
    ]
    playbook = build_migration_playbook(3, 1, 2, changes)
    by_title = {step["title"]: step["commands"] for step in playbook["steps"]}
    assert by_title[
        "[breaking] Remove every extrinsic and storage query that targets pallet Legacy."
    ] == ["python -m pytest -q tests -k Legacy"]
    assert by_title[
        "[info] Review the metadata_tweak change to Mod.odd-name and adapt the subnet code."
    ] == ["python -m pytest -q tests -k Mod"]
    assert by_title[
        "[breaking] Replace submissions of extrinsic my pallet.x y with its supported successor."
    ] == ["python -m pytest -q tests"]


def test_info_only_changes_are_not_breaking():
    change = MetadataChange(kind="storage_type_changed", pallet="P", item="S",
                            severity="info", detail="")
    assert build_migration_playbook(0, 1, 2, [change])["breaking"] is False


def test_custom_network_and_package_quoting():
    playbook = _playbook(network="testnet", package="bittensor-cli", target_version="1.0.0rc1")
    assert "Deploy on testnet netuid 7 once the runtime upgrade lands" in _titles(playbook)
    assert playbook["steps"][2]["commands"][0] == "python -m pip install bittensor-cli==1.0.0rc1"


def test_render_markdown_layout():
    markdown = render_playbook_markdown(_playbook())
    assert markdown.startswith("# Subnet 7 upgrade playbook: spec 505 -> 506\n")
    assert "- Network: finney\n- Breaking: yes\n- bittensor: 8.5.1 -> 9.0.0\n" in markdown
    assert (
        "### Step 2: Run the baseline test suite against spec 505\n\n"
        "```sh\npython -m pytest -q tests\n```\n\n"
        "- [ ] Every test passes before any upgrade change is made.\n"
    ) in markdown
    assert "### Step 7: Deploy on finney netuid 7 once the runtime upgrade lands\n\n- [ ]" in markdown
    rollback = markdown.split("## Rollback\n", 1)[1]
    assert f'git checkout "$(cat {COMMIT_FILE})"' in rollback
    assert "- [ ] pip reports Version: 8.5.1 for bittensor.\n" in rollback
    assert markdown.endswith("\n") and not markdown.endswith("\n\n")


def test_render_collapses_newlines_in_values():
    changes = [{"kind": "call_removed", "pallet": "P", "item": "a\n# injected", "severity": "breaking"}]
    markdown = render_playbook_markdown(build_migration_playbook(1, 1, 2, changes))
    assert "\n# injected" not in markdown
    assert "P.a # injected" in markdown


def test_render_rejects_non_mapping():
    with pytest.raises(ValueError, match="playbook must be a mapping"):
        render_playbook_markdown([])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"netuid": -1}, "netuid"),
        ({"netuid": 65536}, "netuid"),
        ({"netuid": True}, "netuid"),
        ({"before_spec": -5}, "before_spec"),
        ({"after_spec": "506"}, "after_spec"),
        ({"network": "fin ney; rm -rf /"}, "network"),
        ({"package": "bad pkg"}, "package"),
        ({"target_version": "9.0; echo"}, "target_version"),
        ({"current_version": 8}, "current_version"),
        ({"test_paths": "tests"}, "test_paths"),
        ({"test_paths": []}, "test_paths"),
        ({"test_paths": ["  "]}, r"test_paths\[0\]"),
        ({"test_paths": ["a\nb"]}, r"test_paths\[0\]"),
        ({"test_paths": ["a\rb"]}, r"test_paths\[0\]"),
        ({"test_paths": ["tests", "a\tb"]}, r"test_paths\[1\]"),
        ({"test_paths": ["--co"]}, r"test_paths\[0\] must not start with '-'"),
        ({"test_paths": [" -p no:cacheprovider"]}, r"test_paths\[0\] must not start with '-'"),
        ({"changes": "call_removed"}, "changes"),
        ({"changes": [42]}, r"changes\[0\]"),
        ({"changes": [{"kind": "", "pallet": "P", "severity": "info"}]}, r"changes\[0\]"),
        ({"changes": [{"kind": "k", "pallet": "P", "item": 3, "severity": "info"}]}, r"changes\[0\]"),
    ],
)
def test_invalid_inputs_raise_without_echoing_values(kwargs, message):
    args = {"netuid": 1, "before_spec": 1, "after_spec": 2, "changes": ()}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message) as excinfo:
        build_migration_playbook(**args)
    assert "rm -rf" not in str(excinfo.value)
    assert "echo" not in str(excinfo.value)
