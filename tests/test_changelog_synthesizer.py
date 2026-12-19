"""Tests for Finney runtime-upgrade changelog synthesis."""

import pytest

from subnet_upgrade_radar.changelog_synthesizer import (
    Changelog,
    render_release_notes,
    synthesize_changelog,
)
from subnet_upgrade_radar.diff import MetadataChange

BEFORE = {
    "spec_version": 505,
    "pallets": {
        "Legacy": {"calls": ["old_call"], "storage": {}},
        "SubtensorModule": {
            "calls": ["sudo_set_subnet_emission_weights", "serve_axon"],
            "storage": {"SubnetEmissionWeights": "Vec<u16>", "Tempo": "u16", "OldMap": "u8"},
        },
    },
}
AFTER = {
    "spec_version": 506,
    "pallets": {
        "Commitments": {"calls": ["set_commitment"], "storage": {}},
        "SubtensorModule": {
            "calls": ["serve_axon", "sudo_set_subnet_emission_weights_v2"],
            "storage": {"SubnetEmissionWeights": "Vec<u64>", "Tempo": "u16", "MinStake": "u64"},
        },
    },
}


def test_breaking_changes_and_checklist_follow_diff_order():
    changelog = synthesize_changelog(BEFORE, AFTER)
    assert (changelog.from_spec, changelog.to_spec) == (505, 506)
    assert changelog.has_breaking_changes
    assert [(c.kind, c.pallet, c.item) for c in changelog.breaking] == [
        ("pallet_removed", "Legacy", None),
        ("call_removed", "SubtensorModule", "sudo_set_subnet_emission_weights"),
        ("storage_removed", "SubtensorModule", "OldMap"),
        ("storage_type_changed", "SubtensorModule", "SubnetEmissionWeights"),
    ]
    assert changelog.checklist == (
        "Remove every extrinsic and storage query that targets pallet Legacy.",
        "Replace submissions of extrinsic SubtensorModule.sudo_set_subnet_emission_weights "
        "with its supported successor.",
        "Stop querying storage SubtensorModule.OldMap and switch to its replacement.",
        "Update decoders and encoders for storage SubtensorModule.SubnetEmissionWeights to its new type.",
    )


def test_additions_are_sorted_and_informational():
    changelog = synthesize_changelog(BEFORE, AFTER)
    assert changelog.additions == (
        MetadataChange(
            kind="pallet_added", pallet="Commitments", item=None,
            severity="info", detail="Pallet Commitments added in target runtime.",
        ),
        MetadataChange(
            kind="call_added", pallet="SubtensorModule", item="sudo_set_subnet_emission_weights_v2",
            severity="info", detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights_v2 added.",
        ),
        MetadataChange(
            kind="storage_added", pallet="SubtensorModule", item="MinStake",
            severity="info", detail="Storage item SubtensorModule.MinStake added with type u64.",
        ),
    )


def test_render_release_notes_full_document():
    notes = render_release_notes(synthesize_changelog(BEFORE, AFTER))
    assert notes == (
        "# Finney runtime upgrade 505 -> 506\n"
        "\n"
        "## Summary\n"
        "- Breaking changes: 4\n"
        "- Additions: 3\n"
        "\n"
        "## Breaking changes\n"
        "- Pallet Legacy removed in target runtime.\n"
        "- Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.\n"
        "- Storage item SubtensorModule.OldMap removed.\n"
        "- Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.\n"
        "\n"
        "## Additions\n"
        "- Pallet Commitments added in target runtime.\n"
        "- Extrinsic SubtensorModule.sudo_set_subnet_emission_weights_v2 added.\n"
        "- Storage item SubtensorModule.MinStake added with type u64.\n"
        "\n"
        "## Migration checklist\n"
        "- [ ] Remove every extrinsic and storage query that targets pallet Legacy.\n"
        "- [ ] Replace submissions of extrinsic SubtensorModule.sudo_set_subnet_emission_weights "
        "with its supported successor.\n"
        "- [ ] Stop querying storage SubtensorModule.OldMap and switch to its replacement.\n"
        "- [ ] Update decoders and encoders for storage SubtensorModule.SubnetEmissionWeights "
        "to its new type.\n"
    )


def test_output_is_deterministic_regardless_of_input_ordering():
    reordered_after = {
        "pallets": {
            "SubtensorModule": {
                "storage": dict(reversed(list(AFTER["pallets"]["SubtensorModule"]["storage"].items()))),
                "calls": list(reversed(AFTER["pallets"]["SubtensorModule"]["calls"])),
            },
            "Commitments": AFTER["pallets"]["Commitments"],
        },
        "spec_version": 506,
    }
    first = render_release_notes(synthesize_changelog(BEFORE, AFTER))
    assert render_release_notes(synthesize_changelog(BEFORE, reordered_after)) == first
    assert render_release_notes(synthesize_changelog(BEFORE, AFTER)) == first


def test_identical_snapshots_render_empty_sections():
    changelog = synthesize_changelog(BEFORE, BEFORE)
    assert changelog == Changelog(from_spec=505, to_spec=505, breaking=(), additions=(), checklist=())
    assert not changelog.has_breaking_changes
    notes = render_release_notes(changelog)
    assert "## Breaking changes\n- None.\n" in notes
    assert "## Additions\n- None.\n" in notes
    assert notes.endswith("## Migration checklist\n- No migration steps required.\n")


def test_missing_spec_versions_and_pallets_are_tolerated():
    changelog = synthesize_changelog({}, {"pallets": {"Drand": None}})
    assert (changelog.from_spec, changelog.to_spec) == (None, None)
    assert [c.kind for c in changelog.additions] == ["pallet_added"]
    assert render_release_notes(changelog).startswith("# Finney runtime upgrade unknown -> unknown\n")


def test_null_pallet_bodies_and_sections_are_treated_as_empty():
    before = {"spec_version": 1, "pallets": {"Balances": None}}
    after = {"spec_version": 2, "pallets": {"Balances": {"calls": None, "storage": {"TotalIssuance": "u64"}}}}
    changelog = synthesize_changelog(before, after)
    assert changelog.breaking == ()
    assert [(c.kind, c.item) for c in changelog.additions] == [("storage_added", "TotalIssuance")]


@pytest.mark.parametrize("spec", ["506", 5.0, True])
def test_non_integer_spec_version_is_rejected(spec):
    with pytest.raises(ValueError, match="after spec_version must be an integer"):
        synthesize_changelog({"spec_version": 505}, {"spec_version": spec})


@pytest.mark.parametrize("bad", [None, [], "metadata"])
def test_non_mapping_snapshot_is_rejected(bad):
    with pytest.raises(TypeError, match="must be mappings"):
        synthesize_changelog(bad, {})
    with pytest.raises(TypeError, match="must be mappings"):
        synthesize_changelog({}, bad)
