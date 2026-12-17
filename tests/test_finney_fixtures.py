import re

import pytest

from subnet_upgrade_radar import diff_runtime_metadata
from subnet_upgrade_radar import finney_fixtures
from subnet_upgrade_radar.finney_fixtures import (
    get_builtin_snapshot,
    list_builtin_specs,
    verify_builtin_integrity,
)
from subnet_upgrade_radar.normalize import normalize_substrate_metadata, snapshot_sha256
from subnet_upgrade_radar.report import render_json

SPECS = [504, 505, 506, 507, 508]


def _subtensor(spec_version):
    return get_builtin_snapshot(spec_version)["pallets"]["SubtensorModule"]


def test_lists_builtin_specs_in_ascending_order():
    assert list_builtin_specs() == SPECS


def test_list_builtin_specs_returns_independent_lists():
    specs = list_builtin_specs()
    specs.append(999)
    assert list_builtin_specs() == SPECS


@pytest.mark.parametrize("spec_version", SPECS)
def test_snapshots_are_canonical_normalized_shape(spec_version):
    snapshot = get_builtin_snapshot(spec_version)

    assert snapshot["spec_version"] == spec_version
    assert list(snapshot["pallets"]) == ["Balances", "SubtensorModule"]
    for pallet in snapshot["pallets"].values():
        assert pallet["calls"] == sorted(set(pallet["calls"]))
        assert list(pallet["storage"]) == sorted(pallet["storage"])
        assert all(isinstance(value, str) and value for value in pallet["storage"].values())


@pytest.mark.parametrize("spec_version", SPECS)
def test_snapshots_round_trip_through_normalize(spec_version):
    snapshot = get_builtin_snapshot(spec_version)
    raw = {
        "metadata": {"V15": {"pallets": [
            {
                "name": name,
                "calls": pallet["calls"],
                "storage": {"entries": [{"name": item, "type": t} for item, t in pallet["storage"].items()]},
            }
            for name, pallet in snapshot["pallets"].items()
        ]}},
    }
    assert normalize_substrate_metadata(raw, spec_version=spec_version) == snapshot


def test_subnet_emission_weights_widen_from_u16_to_u64_at_506():
    assert [_subtensor(spec)["storage"]["SubnetEmissionWeights"] for spec in SPECS] == [
        "Vec<u16>", "Vec<u16>", "Vec<u64>", "Vec<u64>", "Vec<u64>",
    ]


def test_emission_weights_v2_call_replaces_legacy_call():
    legacy = "sudo_set_subnet_emission_weights"
    v2 = "sudo_set_subnet_emission_weights_v2"
    assert [(legacy in _subtensor(s)["calls"], v2 in _subtensor(s)["calls"]) for s in SPECS] == [
        (True, False), (True, False), (True, True), (False, True), (False, True),
    ]


def test_owner_cut_enabled_is_deprecated_then_removed():
    assert [
        ("sudo_set_owner_cut_enabled" in _subtensor(s)["calls"], "OwnerCutEnabled" in _subtensor(s)["storage"])
        for s in SPECS
    ] == [(True, True), (True, True), (True, True), (False, True), (False, False)]


def test_commit_reveal_weights_introduced_at_505():
    assert "CommitRevealWeightsEnabled" not in _subtensor(504)["storage"]
    assert {"commit_weights", "reveal_weights"}.isdisjoint(_subtensor(504)["calls"])
    for spec in SPECS[1:]:
        subtensor = _subtensor(spec)
        assert subtensor["storage"]["CommitRevealWeightsEnabled"] == "bool"
        assert subtensor["storage"]["CommitRevealWeightsInterval"] == "u64"
        assert {"commit_weights", "reveal_weights"} <= set(subtensor["calls"])


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (504, 505, []),
        (505, 506, [("storage_type_changed", "SubnetEmissionWeights")]),
        (506, 507, [
            ("call_removed", "sudo_set_owner_cut_enabled"),
            ("call_removed", "sudo_set_subnet_emission_weights"),
        ]),
        (507, 508, [
            ("storage_type_changed", "MinerEmissionFloor"),
            ("storage_removed", "OwnerCutEnabled"),
        ]),
    ],
)
def test_consecutive_upgrade_diffs(before, after, expected):
    changes = diff_runtime_metadata(get_builtin_snapshot(before), get_builtin_snapshot(after))
    assert [(c.kind, c.item) for c in changes] == expected
    assert all(c.pallet == "SubtensorModule" for c in changes)


def test_full_range_report_maps_changes_to_migration_rules():
    changes = diff_runtime_metadata(get_builtin_snapshot(504), get_builtin_snapshot(508))
    report = render_json(changes, 504, 508)

    assert '"FINNEY-506-EMISSION-WEIGHTS-U64"' in report
    assert '"FINNEY-507-EMISSION-WEIGHTS-V2-CALL"' in report
    assert '"FINNEY-508-MINER-VALIDATOR-FLOORS"' in report


def test_returned_snapshots_are_independent_copies():
    snapshot = get_builtin_snapshot(506)
    snapshot["pallets"]["SubtensorModule"]["storage"]["SubnetEmissionWeights"] = "Vec<u8>"
    snapshot["pallets"]["SubtensorModule"]["calls"].clear()
    snapshot["pallets"].pop("Balances")

    fresh = get_builtin_snapshot(506)
    assert fresh is not snapshot
    assert fresh["pallets"]["SubtensorModule"]["storage"]["SubnetEmissionWeights"] == "Vec<u64>"
    assert fresh["pallets"]["SubtensorModule"]["calls"]
    assert "Balances" in fresh["pallets"]
    assert verify_builtin_integrity()


def test_snapshots_are_deterministic():
    for spec in SPECS:
        assert get_builtin_snapshot(spec) == get_builtin_snapshot(spec)
    assert verify_builtin_integrity() == verify_builtin_integrity()


def test_verify_builtin_integrity_returns_sha256_digests():
    digests = verify_builtin_integrity()

    assert list(digests) == SPECS
    assert len(set(digests.values())) == len(SPECS)
    for spec, digest in digests.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert digest == snapshot_sha256(get_builtin_snapshot(spec))


def test_verify_builtin_integrity_detects_tampering(monkeypatch):
    tampered = dict(finney_fixtures._SNAPSHOTS)
    tampered[506] = tampered[506].replace("Vec<u64>", "Vec<u16>")
    monkeypatch.setattr(finney_fixtures, "_SNAPSHOTS", tampered)

    with pytest.raises(RuntimeError, match="snapshot 506 failed integrity check"):
        verify_builtin_integrity()


def test_builtin_data_is_read_only():
    with pytest.raises(TypeError):
        finney_fixtures._SNAPSHOTS[999] = "{}"
    with pytest.raises(TypeError):
        finney_fixtures._EXPECTED_SHA256[504] = "0" * 64


@pytest.mark.parametrize("spec_version", [503, 509, 0, -1, 10**9])
def test_rejects_unknown_spec_versions(spec_version):
    with pytest.raises(ValueError, match=rf"no built-in Finney snapshot for spec {spec_version} "
                                         r"\(available: 504, 505, 506, 507, 508\)"):
        get_builtin_snapshot(spec_version)


@pytest.mark.parametrize("spec_version", [None, "505", 505.0, True, [505], b"505"])
def test_rejects_non_integer_spec_versions(spec_version):
    with pytest.raises(ValueError, match="spec_version must be an integer"):
        get_builtin_snapshot(spec_version)
