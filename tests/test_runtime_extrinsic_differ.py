import pytest

from subnet_upgrade_radar.runtime_extrinsic_differ import (
    ExtrinsicChange,
    diff_runtime_extrinsics,
    summarize_breaking_extrinsics,
)


def _meta(spec_version, **pallets):
    return {"spec_version": spec_version, "pallets": pallets}


def test_identical_snapshots_have_no_changes():
    meta = _meta(505, SubtensorModule={
        "calls": {"add_stake": [("hotkey", "AccountId"), ("netuid", "u16")]},
        "storage": {"TotalStake": "u64"},
        "events": ["StakeAdded"],
    })
    assert diff_runtime_extrinsics(meta, meta) == []


def test_finney_upgrade_classifies_every_change_kind():
    old = _meta(505, SubtensorModule={
        "calls": {
            "add_stake": [("hotkey", "AccountId"), ("netuid", "u16"), ("amount", "u64")],
            "set_weights": [{"name": "netuid", "type": "u16"}, {"name": "dests", "type": "Vec<u16>"}],
            "serve_axon": [("netuid", "u16"), ("ip", "u128")],
            "burned_register": [("netuid", "u16"), ("hotkey", "AccountId")],
            "sudo_set_subnet_emission_weights": [("weights", "Vec<u16>")],
        },
        "storage": {"SubnetEmissionWeights": "Vec<u16>", "Tempo": "u16"},
        "events": {"StakeAdded": ["AccountId", "u64"]},
    })
    new = _meta(506, SubtensorModule={
        "calls": {
            "add_stake": [("hotkey", "AccountId"), ("netuid", "u16"), ("amount_staked", "u64")],
            "set_weights": [{"name": "netuid", "type": "u16"}, {"name": "dests", "type": "Vec<u32>"}],
            "serve_axon": [("ip", "u128"), ("netuid", "u16")],
            "burned_register": [("netuid", "u16"), ("hotkey", "AccountId")],
        },
        "storage": {"SubnetEmissionWeights": "Vec<u16>", "SubnetTempo": "u16"},
        "events": {"StakeAdded": ["AccountId", "u64"], "StakeMoved": ["AccountId", "u16", "u64"]},
    })

    assert diff_runtime_extrinsics(old, new) == [
        ExtrinsicChange(
            kind="call_args_changed", pallet="SubtensorModule", item="set_weights",
            severity="breaking",
            detail=(
                "Extrinsic SubtensorModule.set_weights arguments changed from "
                "(netuid: u16, dests: Vec<u16>) to (netuid: u16, dests: Vec<u32>)."
            ),
        ),
        ExtrinsicChange(
            kind="call_args_reordered", pallet="SubtensorModule", item="serve_axon",
            severity="breaking",
            detail=(
                "Extrinsic SubtensorModule.serve_axon arguments reordered from "
                "(netuid: u16, ip: u128) to (ip: u128, netuid: u16)."
            ),
        ),
        ExtrinsicChange(
            kind="call_removed", pallet="SubtensorModule",
            item="sudo_set_subnet_emission_weights", severity="breaking",
            detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
        ),
        ExtrinsicChange(
            kind="storage_renamed", pallet="SubtensorModule", item="Tempo",
            severity="breaking",
            detail="Storage SubtensorModule.Tempo renamed to SubtensorModule.SubnetTempo (u16).",
        ),
        ExtrinsicChange(
            kind="call_args_renamed", pallet="SubtensorModule", item="add_stake",
            severity="warning",
            detail=(
                "Extrinsic SubtensorModule.add_stake arguments renamed from "
                "(hotkey: AccountId, netuid: u16, amount: u64) to "
                "(hotkey: AccountId, netuid: u16, amount_staked: u64)."
            ),
        ),
        ExtrinsicChange(
            kind="event_added", pallet="SubtensorModule", item="StakeMoved",
            severity="info", detail="Event SubtensorModule.StakeMoved added.",
        ),
    ]


def test_added_and_removed_arguments_are_breaking_changes():
    old = _meta(1, SubtensorModule={"calls": {"register": [("netuid", "u16")]}})
    new = _meta(2, SubtensorModule={"calls": {"register": [("netuid", "u16"), ("nonce", "u64")]}})
    [added] = diff_runtime_extrinsics(old, new)
    assert (added.kind, added.severity) == ("call_args_changed", "breaking")
    [removed] = diff_runtime_extrinsics(new, old)
    assert (removed.kind, removed.severity) == ("call_args_changed", "breaking")


def test_swapped_names_of_same_typed_arguments_are_reordered():
    old = _meta(1, Pallet={"calls": {"move": [("origin", "u16"), ("destination", "u16")]}})
    new = _meta(2, Pallet={"calls": {"move": [("destination", "u16"), ("origin", "u16")]}})
    [change] = diff_runtime_extrinsics(old, new)
    assert (change.kind, change.severity) == ("call_args_reordered", "breaking")


def test_removed_pallet_reports_only_pallet_removal():
    old = _meta(1, AdminUtils={"calls": {"sudo_set_tempo": []}, "storage": {"Admin": "AccountId"}})
    assert diff_runtime_extrinsics(old, _meta(2)) == [
        ExtrinsicChange(
            kind="pallet_removed", pallet="AdminUtils", item=None, severity="breaking",
            detail="Pallet AdminUtils removed in target runtime.",
        ),
    ]


def test_new_pallet_reports_its_events_as_added():
    new = _meta(2, Commitments={"calls": {"set_commitment": []}, "events": ["Commitment"]})
    assert diff_runtime_extrinsics(_meta(1), new) == [
        ExtrinsicChange(
            kind="event_added", pallet="Commitments", item="Commitment", severity="info",
            detail="Event Commitments.Commitment added.",
        ),
    ]


def test_removed_events_and_added_calls_are_not_reported():
    old = _meta(1, Pallet={"calls": {}, "events": ["Old"]})
    new = _meta(2, Pallet={"calls": {"fresh": []}, "events": []})
    assert diff_runtime_extrinsics(old, new) == []


def test_call_name_lists_compare_presence_only():
    old = _meta(1, Pallet={"calls": ["keep", "drop"]})
    new = _meta(2, Pallet={"calls": {"keep": [("changed", "u64")]}})
    assert [(c.kind, c.item) for c in diff_runtime_extrinsics(old, new)] == [
        ("call_removed", "drop"),
    ]


def test_ambiguous_storage_rename_falls_back_to_removal():
    old = _meta(1, Pallet={"storage": {"Alpha": "u64", "Beta": "u64"}})
    new = _meta(2, Pallet={"storage": {"Gamma": "u64"}})
    assert [(c.kind, c.item) for c in diff_runtime_extrinsics(old, new)] == [
        ("storage_removed", "Alpha"),
        ("storage_removed", "Beta"),
    ]


def test_storage_rename_requires_single_matching_type():
    old = _meta(1, Pallet={"storage": {"Alpha": "u64"}})
    two_candidates = _meta(2, Pallet={"storage": {"Beta": "u64", "Gamma": "u64"}})
    other_type = _meta(2, Pallet={"storage": {"Beta": "u32"}})
    assert [c.kind for c in diff_runtime_extrinsics(old, two_candidates)] == ["storage_removed"]
    assert [c.kind for c in diff_runtime_extrinsics(old, other_type)] == ["storage_removed"]


def test_storage_type_changes_on_same_name_are_out_of_scope():
    old = _meta(1, Pallet={"storage": {"Alpha": "u64"}})
    new = _meta(2, Pallet={"storage": {"Alpha": "u128"}})
    assert diff_runtime_extrinsics(old, new) == []


def test_output_is_independent_of_input_order():
    old_calls = {"a": [("x", "u8")], "b": [("y", "u8")], "c": []}
    new_calls = {"a": [("x", "u16")], "b": [("y", "u16")]}
    old = _meta(1, Zeta={"calls": old_calls}, Alpha={"calls": old_calls})
    new = _meta(2, Zeta={"calls": new_calls}, Alpha={"calls": new_calls})
    reversed_old = _meta(1, Alpha={"calls": dict(reversed(old_calls.items()))},
                         Zeta={"calls": dict(reversed(old_calls.items()))})
    first = diff_runtime_extrinsics(old, new)
    assert first == diff_runtime_extrinsics(reversed_old, new)
    assert [(c.pallet, c.kind, c.item) for c in first] == [
        ("Alpha", "call_args_changed", "a"),
        ("Alpha", "call_args_changed", "b"),
        ("Alpha", "call_removed", "c"),
        ("Zeta", "call_args_changed", "a"),
        ("Zeta", "call_args_changed", "b"),
        ("Zeta", "call_removed", "c"),
    ]


def test_missing_and_null_sections_are_treated_as_empty():
    old = {"pallets": {"Pallet": None}}
    new = {"pallets": {"Pallet": {"calls": None, "storage": None, "events": None}}}
    assert diff_runtime_extrinsics(old, new) == []
    assert diff_runtime_extrinsics({}, {}) == []


@pytest.mark.parametrize("old, new", [
    ([], {}),
    ({"pallets": ["SubtensorModule"]}, {}),
    ({"pallets": {"Pallet": "calls"}}, {}),
    ({"pallets": {"Pallet": {"calls": "add_stake"}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"Pallet": {"calls": {"c": "u16"}}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"Pallet": {"calls": {"c": [("x",)]}}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"Pallet": {"calls": {"c": [{"name": "x", "type": ""}]}}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"Pallet": {"storage": ["Tempo"]}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"Pallet": {"events": "StakeAdded"}}}, {"pallets": {"Pallet": {}}}),
    ({"pallets": {"": {}}}, {}),
])
def test_malformed_snapshots_raise_value_error(old, new):
    with pytest.raises(ValueError):
        diff_runtime_extrinsics(old, new)


def test_summary_counts_severities_and_lists_breaking_items():
    changes = [
        ExtrinsicChange("event_added", "SubtensorModule", "StakeMoved", "info", "-"),
        ExtrinsicChange("pallet_removed", "AdminUtils", None, "breaking", "-"),
        ExtrinsicChange("call_args_renamed", "SubtensorModule", "add_stake", "warning", "-"),
        ExtrinsicChange("call_removed", "SubtensorModule", "burn", "breaking", "-"),
    ]
    assert summarize_breaking_extrinsics(changes) == {
        "total": 4,
        "by_severity": {"breaking": 2, "warning": 1, "info": 1},
        "has_breaking": True,
        "breaking": ["call_removed: SubtensorModule.burn", "pallet_removed: AdminUtils"],
    }


def test_summary_of_no_changes():
    assert summarize_breaking_extrinsics([]) == {
        "total": 0,
        "by_severity": {"breaking": 0, "warning": 0, "info": 0},
        "has_breaking": False,
        "breaking": [],
    }


def test_summary_rejects_unknown_severity():
    with pytest.raises(ValueError):
        summarize_breaking_extrinsics([ExtrinsicChange("call_removed", "P", "c", "critical", "-")])
