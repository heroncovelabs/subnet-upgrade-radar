from subnet_upgrade_radar import MetadataChange, diff_runtime_metadata


def test_detects_finney_emission_weight_type_change():
    before = {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": ["sudo_set_subnet_emission_weights"],
                "storage": {"SubnetEmissionWeights": "Vec<u16>"},
            }
        },
    }
    after = {
        "spec_version": 506,
        "pallets": {
            "SubtensorModule": {
                "calls": ["sudo_set_subnet_emission_weights_v2"],
                "storage": {"SubnetEmissionWeights": "Vec<u64>"},
            }
        },
    }
    changes = diff_runtime_metadata(before, after)
    assert changes == [
        MetadataChange(
            kind="call_removed",
            pallet="SubtensorModule",
            item="sudo_set_subnet_emission_weights",
            severity="breaking",
            detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
        ),
        MetadataChange(
            kind="storage_type_changed",
            pallet="SubtensorModule",
            item="SubnetEmissionWeights",
            severity="breaking",
            detail="Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.",
        ),
    ]
