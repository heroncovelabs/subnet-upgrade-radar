import pytest

from subnet_upgrade_radar import MetadataChange, diff_runtime_metadata
from subnet_upgrade_radar.runtime_upgrade_checklist_md import render_upgrade_checklist_md

BEFORE = {
    "spec_version": 505,
    "pallets": {
        "Commitments": {"calls": ["set_commitment"], "storage": {}},
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights"],
            "storage": {"SubnetEmissionWeights": "Vec<u16>", "LegacyBonds": "Vec<u16>"},
        },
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
RELEASE = {
    "network": "finney",
    "before_spec": 505,
    "after_spec": 506,
    "sdk_pins": {
        "bittensor": {"current": "8.5.1", "target": "9.0.0"},
        "async-substrate-interface": "1.2.0",
    },
    "rollback_commands": ["btcli subnet list --network finney"],
}


def _section(markdown, title):
    body = markdown.split(f"## {title}\n", 1)[1]
    return body.split("\n## ", 1)[0]


def test_full_checklist_matches_expected_markdown():
    assert render_upgrade_checklist_md(RELEASE, CHANGES) == (
        "# Subtensor runtime upgrade checklist: spec 505 -> 506\n"
        "\n"
        "- Network: finney\n"
        "- Changes: 4 (4 breaking)\n"
        "- Action required: yes\n"
        "\n"
        "## Breaking extrinsics\n"
        "\n"
        "- [ ] **breaking** Remove every extrinsic submission and storage query that targets pallet `Commitments`.\n"
        "  - Pallet Commitments removed in target runtime.\n"
        "- [ ] **breaking** Stop submitting extrinsic `SubtensorModule.sudo_set_subnet_emission_weights`; "
        "switch validator and miner code to its successor.\n"
        "  - Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.\n"
        "\n"
        "## Storage layout migrations\n"
        "\n"
        "- [ ] **breaking** Stop querying storage `SubtensorModule.LegacyBonds` and read its replacement instead.\n"
        "  - Storage item SubtensorModule.LegacyBonds removed.\n"
        "- [ ] **breaking** Update decoders and encoders for storage `SubtensorModule.SubnetEmissionWeights` "
        "to its new type.\n"
        "  - Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.\n"
        "\n"
        "## SDK version pins\n"
        "\n"
        "```sh\n"
        "python -m pip install async-substrate-interface==1.2.0\n"
        "python -m pip install bittensor==9.0.0\n"
        "```\n"
        "\n"
        "- [ ] Pin `async-substrate-interface` unpinned -> 1.2.0 on every validator and miner host.\n"
        "- [ ] Pin `bittensor` 8.5.1 -> 9.0.0 on every validator and miner host.\n"
        "\n"
        "## Rollback verification\n"
        "\n"
        "```sh\n"
        "python -m pip install bittensor==8.5.1\n"
        "python -m pip show async-substrate-interface\n"
        "python -m pip show bittensor\n"
        "btcli subnet list --network finney\n"
        "```\n"
        "\n"
        "- [ ] pip reports Version: 8.5.1 for `bittensor`.\n"
        "- [ ] The on-chain runtime cannot be rolled back; the restored build must still work "
        "against spec 506 on finney.\n"
        "- [ ] Validators resume set_weights and miners keep serving requests on the restored build.\n"
    )


def test_output_is_deterministic_regardless_of_input_order_and_duplicates():
    shuffled = list(reversed(CHANGES)) + [CHANGES[0]]
    pins = dict(reversed(list(RELEASE["sdk_pins"].items())))
    release = {**RELEASE, "sdk_pins": pins}
    assert render_upgrade_checklist_md(release, shuffled) == render_upgrade_checklist_md(RELEASE, CHANGES)


def test_empty_diff_renders_no_action_checklist():
    markdown = render_upgrade_checklist_md({}, [])
    assert markdown.startswith("# Subtensor runtime upgrade checklist: spec unknown -> unknown\n")
    assert "- Network: finney\n" in markdown
    assert "- Changes: 0 (0 breaking)\n" in markdown
    assert "- Action required: no\n" in markdown
    assert "No extrinsic changes." in _section(markdown, "Breaking extrinsics")
    assert "No storage layout changes." in _section(markdown, "Storage layout migrations")
    assert "No SDK version pins changed." in _section(markdown, "SDK version pins")
    assert "```" not in markdown
    assert "## Other runtime changes" not in markdown


def test_none_inputs_are_treated_as_empty():
    assert render_upgrade_checklist_md(None, None) == render_upgrade_checklist_md({}, [])


def test_sdk_pins_alone_require_action():
    markdown = render_upgrade_checklist_md({"sdk_pins": {"bittensor": "9.0.0"}}, [])
    assert "- Action required: yes\n" in markdown
    rollback = _section(markdown, "Rollback verification")
    assert "python -m pip show bittensor" in rollback
    assert "pip install" not in rollback
    assert "pip reports Version" not in rollback


def test_mapping_changes_and_unknown_kinds_go_to_other_section():
    changes = [
        {"kind": "event_added", "pallet": "SubtensorModule", "item": "StakeMoved", "severity": "info"},
        {"kind": "call_removed", "pallet": "Swap", "item": "swap_v1", "severity": "breaking", "detail": None},
    ]
    markdown = render_upgrade_checklist_md({"before_spec": 1, "after_spec": 2}, changes)
    assert "- Changes: 2 (1 breaking)\n" in markdown
    other = _section(markdown, "Other runtime changes")
    assert "- [ ] **info** Review the event_added change to `SubtensorModule.StakeMoved`" in other
    extrinsics = _section(markdown, "Breaking extrinsics")
    assert "`Swap.swap_v1`" in extrinsics
    assert "  - " not in extrinsics


def test_multiline_and_backtick_values_cannot_break_layout():
    change = MetadataChange(
        kind="call_removed", pallet="Sub`tensor", item="do\nthing", severity="breaking",
        detail="first line\n## injected heading",
    )
    markdown = render_upgrade_checklist_md({}, [change])
    assert "\n## injected" not in markdown
    assert "`Subtensor.do thing`" in markdown
    assert "  - first line ## injected heading\n" in markdown


def test_shell_arguments_are_quoted():
    markdown = render_upgrade_checklist_md({"sdk_pins": {"bittensor": "9.0.0+local!1"}}, [])
    assert "python -m pip install 'bittensor==9.0.0+local!1'" in markdown


@pytest.mark.parametrize(
    "release_info, message",
    [
        (["finney"], "release_info must be a mapping"),
        ({"network": "Finney Main"}, "network is malformed"),
        ({"before_spec": -1}, "before_spec must be"),
        ({"after_spec": True}, "after_spec must be"),
        ({"after_spec": "506"}, "after_spec must be"),
        ({"sdk_pins": ["bittensor"]}, "sdk_pins must be a mapping"),
        ({"sdk_pins": {"bad name": "1.0"}}, "sdk_pins package is malformed"),
        ({"sdk_pins": {"bittensor": "latest"}}, r"sdk_pins\[bittensor\] target is malformed"),
        ({"sdk_pins": {"bittensor": {"current": "x", "target": "1.0"}}}, r"sdk_pins\[bittensor\] current"),
        ({"rollback_commands": "btcli"}, "rollback_commands must be a sequence"),
        ({"rollback_commands": ["ok", "a\nb"]}, r"rollback_commands\[1\]"),
        ({"rollback_commands": ["  "]}, r"rollback_commands\[0\]"),
    ],
)
def test_malformed_release_info_is_rejected(release_info, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_checklist_md(release_info, [])


@pytest.mark.parametrize(
    "changes, message",
    [
        ("call_removed", "changes must be a sequence"),
        ({"kind": "call_removed"}, "changes must be a sequence"),
        (42, "changes must be a sequence"),
        ([42], r"changes\[0\] must be a MetadataChange or mapping"),
        ([{"kind": "", "pallet": "P", "severity": "breaking"}], r"changes\[0\] must have a non-empty string kind"),
        ([{"kind": "k", "pallet": None, "severity": "info"}], r"changes\[0\] must have a non-empty string pallet"),
        ([{"kind": "k", "pallet": "P", "severity": "info", "item": 3}], r"changes\[0\] item must be"),
        ([{"kind": "k", "pallet": "P", "severity": "info", "detail": 3}], r"changes\[0\] detail must be"),
    ],
)
def test_malformed_changes_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_checklist_md({}, changes)


def test_error_messages_do_not_echo_values():
    with pytest.raises(ValueError) as excinfo:
        render_upgrade_checklist_md({"network": "hunter2 secret"}, [])
    assert "hunter2" not in str(excinfo.value)
