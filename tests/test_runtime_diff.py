import copy

import pytest

from subnet_upgrade_radar.runtime_diff import diff_runtime_metadata


BEFORE = {
    "spec_version": 505,
    "pallets": {
        "Balances": {
            "index": 5,
            "calls": ["transfer_allow_death", "force_transfer"],
            "storage": {"TotalIssuance": "u128"},
            "events": {"Transfer": ["AccountId", "AccountId", "u128"]},
        },
        "SubtensorModule": {
            "index": 7,
            "calls": ["set_weights", "burned_register", "sudo_set_weights"],
            "storage": {"Weights": "Vec<u16>", "TotalStake": "u64"},
            "events": {"NeuronRegistered": ["u16", "u16", "AccountId"], "WeightsSet": ["u16", "u16"]},
        },
        "Legacy": {"index": 9, "calls": ["ping"]},
    },
}


def test_identical_metadata_reports_no_changes():
    report = diff_runtime_metadata(BEFORE, copy.deepcopy(BEFORE))
    assert report == {
        "from_spec_version": 505,
        "to_spec_version": 505,
        "breaking": False,
        "summary": {"breaking": 0, "info": 0},
        "changes": [],
    }


def test_full_upgrade_reports_all_categories_in_deterministic_order():
    after = {
        "spec_version": 506,
        "pallets": {
            "Balances": {
                "index": 6,
                "calls": ["transfer_allow_death", "force_transfer"],
                "storage": {"TotalIssuance": "u128"},
                "events": {"Transfer": ["AccountId", "AccountId", "u128"]},
            },
            "SubtensorModule": {
                "index": 7,
                "calls": ["burned_register", "set_weights", "commit_weights"],
                "storage": {"Weights": "Vec<u64>", "StakeWeight": "Vec<u16>"},
                "events": {"NeuronRegistered": ["u16", "u16", "AccountId", "u64"], "WeightsCommitted": []},
            },
            "Crowdloan": {"index": 9},
        },
    }
    report = diff_runtime_metadata(BEFORE, after)
    summary = [(c["kind"], c["pallet"], c["item"], c["severity"]) for c in report["changes"]]
    assert summary == [
        ("pallet_index_changed", "Balances", None, "breaking"),
        ("pallet_added", "Crowdloan", None, "info"),
        ("pallet_removed", "Legacy", None, "breaking"),
        ("call_index_changed", "SubtensorModule", "burned_register", "breaking"),
        ("call_added", "SubtensorModule", "commit_weights", "info"),
        ("call_index_changed", "SubtensorModule", "set_weights", "breaking"),
        ("call_removed", "SubtensorModule", "sudo_set_weights", "breaking"),
        ("storage_added", "SubtensorModule", "StakeWeight", "info"),
        ("storage_removed", "SubtensorModule", "TotalStake", "breaking"),
        ("storage_type_changed", "SubtensorModule", "Weights", "breaking"),
        ("event_signature_changed", "SubtensorModule", "NeuronRegistered", "breaking"),
        ("event_added", "SubtensorModule", "WeightsCommitted", "info"),
        ("event_removed", "SubtensorModule", "WeightsSet", "breaking"),
    ]
    assert report["from_spec_version"] == 505
    assert report["to_spec_version"] == 506
    assert report["breaking"] is True
    assert report["summary"] == {"breaking": 9, "info": 4}


def test_change_records_carry_before_after_and_detail():
    after = copy.deepcopy(BEFORE)
    sub = after["pallets"]["SubtensorModule"]
    sub["calls"] = ["burned_register", "set_weights", "sudo_set_weights"]
    sub["events"]["NeuronRegistered"] = ["u16", "AccountId"]
    after["pallets"]["Balances"]["index"] = 4
    del after["pallets"]["Legacy"]
    changes = {(c["kind"], c["item"]): c for c in diff_runtime_metadata(BEFORE, after)["changes"]}

    assert changes[("call_index_changed", "set_weights")] == {
        "kind": "call_index_changed",
        "pallet": "SubtensorModule",
        "item": "set_weights",
        "severity": "breaking",
        "before": 0,
        "after": 1,
        "detail": "Extrinsic SubtensorModule.set_weights index shifted from 0 to 1.",
    }
    assert changes[("event_signature_changed", "NeuronRegistered")]["detail"] == (
        "Event SubtensorModule.NeuronRegistered signature changed "
        "from (u16, u16, AccountId) to (u16, AccountId)."
    )
    assert changes[("event_signature_changed", "NeuronRegistered")]["before"] == ["u16", "u16", "AccountId"]
    assert changes[("pallet_index_changed", None)]["detail"] == "Pallet Balances index shifted from 5 to 4."
    assert changes[("pallet_removed", None)]["before"] == 9


def test_appending_a_call_is_not_breaking():
    after = copy.deepcopy(BEFORE)
    after["pallets"]["SubtensorModule"]["calls"].append("swap_hotkey")
    report = diff_runtime_metadata(BEFORE, after)
    assert report["breaking"] is False
    assert report["changes"] == [{
        "kind": "call_added",
        "pallet": "SubtensorModule",
        "item": "swap_hotkey",
        "severity": "info",
        "before": None,
        "after": 3,
        "detail": "Extrinsic SubtensorModule.swap_hotkey added at index 3.",
    }]


def test_explicit_call_index_mapping_ignores_listing_order():
    before = {"pallets": {"P": {"calls": {"a": 0, "b": 1}}}}
    reordered = {"pallets": {"P": {"calls": {"b": 1, "a": 0}}}}
    assert diff_runtime_metadata(before, reordered)["changes"] == []

    shifted = {"pallets": {"P": {"calls": {"a": 0, "b": 2}}}}
    (change,) = diff_runtime_metadata(before, shifted)["changes"]
    assert (change["kind"], change["item"], change["before"], change["after"]) == ("call_index_changed", "b", 1, 2)


def test_list_and_mapping_call_forms_are_equivalent():
    as_list = {"pallets": {"P": {"calls": ["a", "b"]}}}
    as_mapping = {"pallets": {"P": {"calls": {"a": 0, "b": 1}}}}
    assert diff_runtime_metadata(as_list, as_mapping)["changes"] == []


def test_event_name_list_means_fieldless_events():
    before = {"pallets": {"P": {"events": ["Ping"]}}}
    after = {"pallets": {"P": {"events": {"Ping": ["u8"]}}}}
    (change,) = diff_runtime_metadata(before, after)["changes"]
    assert change["kind"] == "event_signature_changed"
    assert change["detail"] == "Event P.Ping signature changed from () to (u8)."


def test_pallet_index_ignored_when_either_side_omits_it():
    before = {"pallets": {"P": {"index": 3}}}
    after = {"pallets": {"P": {}}}
    assert diff_runtime_metadata(before, after)["changes"] == []


def test_empty_and_missing_sections_are_treated_as_empty():
    report = diff_runtime_metadata({}, {"pallets": None})
    assert report == {
        "from_spec_version": None,
        "to_spec_version": None,
        "breaking": False,
        "summary": {"breaking": 0, "info": 0},
        "changes": [],
    }
    after = {"pallets": {"P": None}}
    (change,) = diff_runtime_metadata({}, after)["changes"]
    assert change["kind"] == "pallet_added"
    assert change["after"] is None


def test_output_is_independent_of_input_ordering():
    reversed_before = {
        "spec_version": 505,
        "pallets": {name: BEFORE["pallets"][name] for name in reversed(list(BEFORE["pallets"]))},
    }
    after = copy.deepcopy(BEFORE)
    del after["pallets"]["Legacy"]
    after["pallets"]["SubtensorModule"]["storage"] = {"Weights": "Vec<u64>"}
    assert diff_runtime_metadata(BEFORE, after) == diff_runtime_metadata(reversed_before, after)


def test_inputs_are_not_mutated():
    before = copy.deepcopy(BEFORE)
    after = copy.deepcopy(BEFORE)
    after["pallets"]["SubtensorModule"]["calls"].reverse()
    after_copy = copy.deepcopy(after)
    diff_runtime_metadata(before, after)
    assert before == BEFORE
    assert after == after_copy


@pytest.mark.parametrize(
    "meta, message",
    [
        ([], "before metadata must be a mapping"),
        ({"spec_version": "505"}, "before spec_version must be an integer"),
        ({"spec_version": True}, "before spec_version must be an integer"),
        ({"pallets": ["P"]}, "before pallets must be a mapping"),
        ({"pallets": {"": {}}}, "before pallet names must be non-empty strings"),
        ({"pallets": {"P": []}}, "before pallet P must be a mapping"),
        ({"pallets": {"P": {"index": -1}}}, "before pallet P index must be a non-negative integer"),
        ({"pallets": {"P": {"index": 1}, "Q": {"index": 1}}}, "duplicate pallet indices"),
        ({"pallets": {"P": {"calls": "a"}}}, "calls must be a list or a mapping"),
        ({"pallets": {"P": {"calls": ["a", "a"]}}}, "duplicate call names"),
        ({"pallets": {"P": {"calls": {"a": 0, "b": 0}}}}, "duplicate call indices"),
        ({"pallets": {"P": {"calls": {"a": None}}}}, "must give every call an index"),
        ({"pallets": {"P": {"calls": {"a": "0"}}}}, "call a index must be a non-negative integer"),
        ({"pallets": {"P": {"storage": ["X"]}}}, "storage must be a mapping"),
        ({"pallets": {"P": {"storage": {"X": 1}}}}, "storage X type must be a non-empty string"),
        ({"pallets": {"P": {"events": "E"}}}, "events must be a list or a mapping"),
        ({"pallets": {"P": {"events": ["E", "E"]}}}, "duplicate event names"),
        ({"pallets": {"P": {"events": {"E": [1]}}}}, "event E fields must be a list of type strings"),
    ],
)
def test_malformed_metadata_raises_value_error(meta, message):
    with pytest.raises(ValueError, match=message):
        diff_runtime_metadata(meta, {})


def test_after_side_errors_name_the_after_snapshot():
    with pytest.raises(ValueError, match="after pallet P"):
        diff_runtime_metadata({}, {"pallets": {"P": {"calls": 3}}})
