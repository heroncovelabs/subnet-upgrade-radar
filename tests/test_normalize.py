import re

import pytest

from subnet_upgrade_radar import diff_runtime_metadata
from subnet_upgrade_radar.normalize import normalize_substrate_metadata, snapshot_sha256
from subnet_upgrade_radar.report import render_markdown

# V14-shaped: calls as a variants enum, storage types as {"Plain": ...} / {"Map": ...}.
FINNEY_505_V14 = {
    "spec_version": 505,
    "metadata": {
        "V14": {
            "pallets": [
                {
                    "name": "SubtensorModule",
                    "index": 7,
                    "calls": {"variants": [
                        {"name": "sudo_set_subnet_emission_weights", "index": 1},
                        {"name": "burned_register", "index": 0},
                    ]},
                    "storage": {
                        "prefix": "SubtensorModule",
                        "entries": [
                            {"name": "SubnetEmissionWeights", "modifier": "Default",
                             "type": {"Map": {"hashers": ["Identity"], "key": "u16", "value": "Vec<u16>"}}},
                            {"name": "MinerEmissionFloor", "modifier": "Default", "type": {"Plain": "u16"}},
                        ],
                    },
                    "events": {"variants": [{"name": "WeightsSet"}]},
                    "constants": [{"name": "InitialTempo", "type": "u16", "value": "0x6801"}],
                },
                {"name": "Balances", "calls": {"variants": [{"name": "transfer_allow_death"}]}},
            ],
        }
    },
}

# V15-shaped: calls as a plain list, storage types as strings or a bare "value" key.
FINNEY_506_V15 = {
    "metadata": {
        "V15": {
            "pallets": [
                {"name": "Balances", "calls": ["transfer_allow_death"], "storage": None},
                {
                    "name": "SubtensorModule",
                    "calls": [{"name": "sudo_set_subnet_emission_weights_v2"}, "burned_register"],
                    "storage": {"entries": [
                        {"name": "MinerEmissionFloor", "value": "u16"},
                        {"name": "SubnetEmissionWeights", "type": "Vec<u64>"},
                    ]},
                },
            ],
        }
    },
}


def test_normalizes_v14_finney_subtensor_module():
    snapshot = normalize_substrate_metadata(FINNEY_505_V14)

    assert snapshot == {
        "spec_version": 505,
        "pallets": {
            "Balances": {"calls": ["transfer_allow_death"], "storage": {}},
            "SubtensorModule": {
                "calls": ["burned_register", "sudo_set_subnet_emission_weights"],
                "storage": {"MinerEmissionFloor": "u16", "SubnetEmissionWeights": "Vec<u16>"},
            },
        },
    }
    assert list(snapshot["pallets"]) == ["Balances", "SubtensorModule"]
    assert list(snapshot["pallets"]["SubtensorModule"]["storage"]) == [
        "MinerEmissionFloor",
        "SubnetEmissionWeights",
    ]


def test_normalizes_v15_finney_subtensor_module_with_spec_override():
    snapshot = normalize_substrate_metadata(FINNEY_506_V15, spec_version=506)

    assert snapshot["spec_version"] == 506
    assert snapshot["pallets"]["SubtensorModule"] == {
        "calls": ["burned_register", "sudo_set_subnet_emission_weights_v2"],
        "storage": {"MinerEmissionFloor": "u16", "SubnetEmissionWeights": "Vec<u64>"},
    }


def test_accepts_unwrapped_pallet_list_without_spec_version():
    snapshot = normalize_substrate_metadata({"pallets": [{"name": "SubtensorModule"}]})

    assert snapshot == {"spec_version": None, "pallets": {"SubtensorModule": {"calls": [], "storage": {}}}}


def test_normalized_snapshots_chain_into_diff_and_markdown():
    before = normalize_substrate_metadata(FINNEY_505_V14)
    after = normalize_substrate_metadata(FINNEY_506_V15, spec_version=506)

    changes = diff_runtime_metadata(before, after)
    assert [(c.kind, c.item) for c in changes] == [
        ("call_removed", "sudo_set_subnet_emission_weights"),
        ("storage_type_changed", "SubnetEmissionWeights"),
    ]

    markdown = render_markdown(changes, before["spec_version"], after["spec_version"])
    assert markdown.startswith("# Finney runtime migration report: spec 505 -> 506\n")
    assert "- Breaking changes: 2" in markdown
    assert (
        "| breaking | storage_type_changed | SubtensorModule | SubnetEmissionWeights | "
        "Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>. | "
        "FINNEY-506-EMISSION-WEIGHTS-U64 |"
    ) in markdown


def test_snapshot_sha256_is_deterministic_and_key_order_invariant():
    snapshot = normalize_substrate_metadata(FINNEY_505_V14)
    reordered = {
        "pallets": {
            "SubtensorModule": {
                "storage": {"SubnetEmissionWeights": "Vec<u16>", "MinerEmissionFloor": "u16"},
                "calls": ["burned_register", "sudo_set_subnet_emission_weights"],
            },
            "Balances": {"storage": {}, "calls": ["transfer_allow_death"]},
        },
        "spec_version": 505,
    }

    digest = snapshot_sha256(snapshot)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert digest == snapshot_sha256(reordered)
    assert digest == snapshot_sha256(normalize_substrate_metadata(FINNEY_505_V14))
    assert digest != snapshot_sha256(normalize_substrate_metadata(FINNEY_506_V15, spec_version=506))


@pytest.mark.parametrize("raw", [None, [], "metadata", 505, b"{}"])
def test_rejects_non_mapping_input(raw):
    with pytest.raises(ValueError, match="must be a mapping"):
        normalize_substrate_metadata(raw)


@pytest.mark.parametrize(
    ("raw", "spec_version", "message"),
    [
        ({}, None, "pallets list"),
        ({"pallets": {"SubtensorModule": {}}}, None, "pallets list"),
        ({"metadata": {"V14": []}}, None, "V14 metadata must be a mapping"),
        ({"pallets": ["SubtensorModule"]}, None, "each pallet must be a mapping"),
        ({"pallets": [{"calls": []}]}, None, "pallet must have a non-empty string name"),
        ({"pallets": [{"name": "A"}, {"name": "A"}]}, None, "duplicate pallet A"),
        ({"pallets": [{"name": "A", "calls": "transfer"}]}, None, "calls must be a list"),
        ({"pallets": [{"name": "A", "calls": [{"index": 0}]}]}, None, "call in pallet A"),
        ({"pallets": [{"name": "A", "storage": []}]}, None, "storage must be a mapping"),
        ({"pallets": [{"name": "A", "storage": {"entries": [{"name": "X"}]}}]}, None, "A.X must have a string type"),
        ({"pallets": []}, "505", "spec_version must be an integer"),
    ],
)
def test_rejects_malformed_metadata(raw, spec_version, message):
    with pytest.raises(ValueError, match=message):
        normalize_substrate_metadata(raw, spec_version=spec_version)


def test_snapshot_sha256_rejects_invalid_snapshots():
    with pytest.raises(ValueError, match="must be a mapping"):
        snapshot_sha256(["not", "a", "mapping"])
    with pytest.raises(ValueError, match="not JSON-serializable"):
        snapshot_sha256({"pallets": {1, 2}})
