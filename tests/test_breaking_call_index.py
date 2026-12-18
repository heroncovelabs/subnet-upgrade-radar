import copy

import pytest

from subnet_upgrade_radar.breaking_call_index import (
    CALL_INDEX_SHIFTED,
    INDEX_REUSED,
    PALLET_AND_CALL_INDEX_SHIFTED,
    PALLET_INDEX_SHIFTED,
    find_call_index_shifts,
    index_extrinsic_calls,
)


def _meta(pallets, spec_version=505):
    return {"spec_version": spec_version, "pallets": pallets}


BEFORE = _meta({
    "System": {"calls": ["remark"]},
    "Balances": {"calls": ["transfer_allow_death", "transfer_keep_alive"]},
    "SubtensorModule": {
        "index": 7,
        "calls": ["set_weights", "add_stake", "remove_stake"],
    },
})


def test_index_uses_implicit_and_explicit_indices_and_sorts_keys():
    assert index_extrinsic_calls(BEFORE) == {
        "Balances.transfer_allow_death": (1, 0),
        "Balances.transfer_keep_alive": (1, 1),
        "SubtensorModule.add_stake": (7, 1),
        "SubtensorModule.remove_stake": (7, 2),
        "SubtensorModule.set_weights": (7, 0),
        "System.remark": (0, 0),
    }
    assert list(index_extrinsic_calls(BEFORE)) == sorted(index_extrinsic_calls(BEFORE))


def test_implicit_index_follows_previous_explicit_index():
    meta = _meta({
        "A": {"index": 10, "calls": [{"name": "x", "index": 4}, "y"]},
        "B": {"calls": ["z"]},
    })
    assert index_extrinsic_calls(meta) == {"A.x": (10, 4), "A.y": (10, 5), "B.z": (11, 0)}


def test_empty_and_callless_pallets_still_consume_indices():
    assert index_extrinsic_calls({}) == {}
    assert index_extrinsic_calls(_meta({})) == {}
    meta = _meta({"Timestamp": None, "Aura": {"calls": []}, "Sudo": {"calls": ["sudo"]}})
    assert index_extrinsic_calls(meta) == {"Sudo.sudo": (2, 0)}


def test_identical_metadata_has_no_shifts():
    assert find_call_index_shifts(BEFORE, copy.deepcopy(BEFORE)) == []


def test_pinned_indices_survive_reordering():
    after = _meta({
        "SubtensorModule": {"index": 7, "calls": [
            {"name": "remove_stake", "index": 2},
            {"name": "set_weights", "index": 0},
            {"name": "add_stake", "index": 1},
        ]},
        "Balances": {"index": 1, "calls": ["transfer_allow_death", "transfer_keep_alive"]},
        "System": {"index": 0, "calls": ["remark"]},
    })
    assert find_call_index_shifts(BEFORE, after) == []


def test_pallet_insertion_shifts_every_later_pallet():
    after = _meta({
        "System": {"calls": ["remark"]},
        "Utility": {"calls": ["batch"]},
        "Balances": {"calls": ["transfer_allow_death", "transfer_keep_alive"]},
        "SubtensorModule": {"index": 7, "calls": ["set_weights", "add_stake", "remove_stake"]},
    })
    shifts = find_call_index_shifts(BEFORE, after)
    assert [(s["kind"], s["call"], s["before"], s["after"]) for s in shifts] == [
        (PALLET_INDEX_SHIFTED, "transfer_allow_death", (1, 0), (2, 0)),
        (PALLET_INDEX_SHIFTED, "transfer_keep_alive", (1, 1), (2, 1)),
    ]
    assert shifts[0]["reused_by"] == "Utility.batch"
    assert shifts[1]["reused_by"] is None
    assert shifts[1]["detail"] == (
        "Extrinsic Balances.transfer_keep_alive moved from call index (1, 1) to (2, 1); "
        "previously encoded extrinsics will fail to decode."
    )


def test_call_reorder_within_pallet_reports_reuse():
    after = _meta({
        "System": {"calls": ["remark"]},
        "Balances": {"calls": ["transfer_allow_death", "transfer_keep_alive"]},
        "SubtensorModule": {"index": 7, "calls": ["add_stake", "set_weights", "remove_stake"]},
    })
    assert find_call_index_shifts(BEFORE, after) == [
        {
            "kind": CALL_INDEX_SHIFTED,
            "pallet": "SubtensorModule",
            "call": "add_stake",
            "before": (7, 1),
            "after": (7, 0),
            "reused_by": "SubtensorModule.set_weights",
            "severity": "breaking",
            "detail": (
                "Extrinsic SubtensorModule.add_stake moved from call index (7, 1) to (7, 0); "
                "previously encoded extrinsics will dispatch SubtensorModule.set_weights instead."
            ),
        },
        {
            "kind": CALL_INDEX_SHIFTED,
            "pallet": "SubtensorModule",
            "call": "set_weights",
            "before": (7, 0),
            "after": (7, 1),
            "reused_by": "SubtensorModule.add_stake",
            "severity": "breaking",
            "detail": (
                "Extrinsic SubtensorModule.set_weights moved from call index (7, 0) to (7, 1); "
                "previously encoded extrinsics will dispatch SubtensorModule.add_stake instead."
            ),
        },
    ]


def test_pallet_and_call_index_both_shift():
    before = _meta({"A": {"calls": ["x", "y"]}})
    after = _meta({"B": {"calls": []}, "A": {"calls": ["y", "x"]}})
    shifts = find_call_index_shifts(before, after)
    assert [(s["kind"], s["call"], s["before"], s["after"]) for s in shifts] == [
        (PALLET_AND_CALL_INDEX_SHIFTED, "x", (0, 0), (1, 1)),
        (PALLET_AND_CALL_INDEX_SHIFTED, "y", (0, 1), (1, 0)),
    ]


def test_removed_call_whose_index_is_reused_is_flagged():
    before = _meta({"SubtensorModule": {"calls": ["sudo_set_weights", "register"]}})
    after = _meta({"SubtensorModule": {"calls": [
        {"name": "sudo_set_weights_v2", "index": 0},
        {"name": "register", "index": 1},
    ]}})
    assert find_call_index_shifts(before, after) == [{
        "kind": INDEX_REUSED,
        "pallet": "SubtensorModule",
        "call": "sudo_set_weights",
        "before": (0, 0),
        "after": None,
        "reused_by": "SubtensorModule.sudo_set_weights_v2",
        "severity": "breaking",
        "detail": (
            "Extrinsic SubtensorModule.sudo_set_weights was removed and its call index (0, 0) "
            "now encodes SubtensorModule.sudo_set_weights_v2; "
            "previously encoded extrinsics will dispatch the wrong call."
        ),
    }]


def test_plain_removals_and_additions_are_not_shifts():
    before = _meta({"A": {"calls": ["x", "y", "z"]}})
    after = _meta({"A": {"calls": ["x", "y", {"name": "w", "index": 5}]}, "B": {"calls": ["n"]}})
    assert find_call_index_shifts(before, after) == []


def test_results_are_sorted_and_inputs_untouched():
    before = _meta({"Zeta": {"calls": ["a"]}, "Alpha": {"calls": ["b", "a"]}})
    after = _meta({"Alpha": {"calls": ["a", "b"]}, "Zeta": {"calls": ["a"]}})
    snapshot = copy.deepcopy((before, after))
    shifts = find_call_index_shifts(before, after)
    assert [(s["pallet"], s["call"]) for s in shifts] == [
        ("Alpha", "a"), ("Alpha", "b"), ("Zeta", "a"),
    ]
    assert find_call_index_shifts(before, after) == shifts
    assert (before, after) == snapshot


@pytest.mark.parametrize(
    "metadata, message",
    [
        ("not a mapping", "metadata must be a mapping"),
        ({"pallets": ["System"]}, "pallets must be a mapping"),
        ({"pallets": {"": {}}}, "non-empty strings"),
        ({"pallets": {"A": "bad"}}, "pallet A must be a mapping"),
        ({"pallets": {"A": {"calls": "x"}}}, "calls must be a list"),
        ({"pallets": {"A": {"calls": [""]}}}, "call names must be non-empty"),
        ({"pallets": {"A": {"calls": [{"index": 0}]}}}, "call names must be non-empty"),
        ({"pallets": {"A": {"calls": ["x", "x"]}}}, "A.x is defined more than once"),
        ({"pallets": {"A": {"index": 256}}}, "pallet A index must be an integer"),
        ({"pallets": {"A": {"index": -1}}}, "pallet A index must be an integer"),
        ({"pallets": {"A": {"index": True}}}, "pallet A index must be an integer"),
        ({"pallets": {"A": {"index": 255}, "B": {}}}, "pallet B implicit index exceeds 255"),
        ({"pallets": {"A": {"index": 3}, "B": {"index": 3}}}, "reuses pallet index 3 of A"),
        (
            {"pallets": {"A": {"calls": [{"name": "x", "index": 1}, {"name": "y", "index": 1}]}}},
            "A.y reuses call index 1 of A.x",
        ),
        ({"pallets": {"A": {"calls": [{"name": "x", "index": "0"}]}}}, "A.x index must be"),
        ({"pallets": {"A": {"calls": [{"name": "x", "index": 255}, "y"]}}}, "A.y implicit index"),
    ],
)
def test_malformed_metadata_raises(metadata, message):
    with pytest.raises(ValueError, match=message):
        index_extrinsic_calls(metadata)


def test_find_shifts_validates_both_sides():
    with pytest.raises(ValueError):
        find_call_index_shifts(BEFORE, {"pallets": ["System"]})
    with pytest.raises(ValueError):
        find_call_index_shifts(None, BEFORE)
