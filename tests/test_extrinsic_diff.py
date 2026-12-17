import dataclasses

import pytest

from subnet_upgrade_radar.extrinsic_diff import ArgChange, diff_extrinsic_signatures

CALL = "SubtensorModule.add_stake"


def _args(*pairs):
    return [{"name": name, "type": type_name} for name, type_name in pairs]


def test_identical_signatures_produce_no_changes():
    calls = {CALL: _args(("hotkey", "AccountId"), ("amount", "u64"))}
    assert diff_extrinsic_signatures(calls, calls) == []


def test_empty_and_none_inputs_produce_no_changes():
    assert diff_extrinsic_signatures({}, {}) == []
    assert diff_extrinsic_signatures(None, None) == []
    assert diff_extrinsic_signatures({CALL: []}, None) == []


def test_added_argument():
    before = {CALL: _args(("hotkey", "AccountId"))}
    after = {CALL: _args(("hotkey", "AccountId"), ("netuid", "u16"))}
    assert diff_extrinsic_signatures(before, after) == [
        ArgChange(
            kind="arg_added", call=CALL, arg="netuid", before=None, after="u16",
            detail=f"Argument netuid: u16 added to {CALL}.",
        )
    ]


def test_removed_argument():
    before = {CALL: _args(("hotkey", "AccountId"), ("amount", "u64"))}
    after = {CALL: _args(("hotkey", "AccountId"))}
    [change] = diff_extrinsic_signatures(before, after)
    assert (change.kind, change.arg, change.before, change.after) == ("arg_removed", "amount", "u64", None)


def test_retyped_argument():
    before = {CALL: _args(("amount", "u64"))}
    after = {CALL: _args(("amount", "Compact<u64>"))}
    [change] = diff_extrinsic_signatures(before, after)
    assert (change.kind, change.before, change.after) == ("arg_retyped", "u64", "Compact<u64>")
    assert "u64" in change.detail and "Compact<u64>" in change.detail


def test_reordered_arguments_report_positions():
    before = {CALL: _args(("hotkey", "AccountId"), ("amount", "u64"), ("netuid", "u16"))}
    after = {CALL: _args(("amount", "u64"), ("hotkey", "AccountId"), ("netuid", "u16"))}
    changes = diff_extrinsic_signatures(before, after)
    assert [(c.kind, c.arg, c.before, c.after) for c in changes] == [
        ("arg_reordered", "amount", "1", "0"),
        ("arg_reordered", "hotkey", "0", "1"),
    ]


def test_insertion_does_not_flag_following_arguments_as_reordered():
    before = {CALL: _args(("hotkey", "AccountId"), ("amount", "u64"))}
    after = {CALL: _args(("netuid", "u16"), ("hotkey", "AccountId"), ("amount", "u64"))}
    changes = diff_extrinsic_signatures(before, after)
    assert [c.kind for c in changes] == ["arg_added"]


def test_combined_changes_are_sorted_by_call_kind_arg():
    before = {
        "B.call": _args(("x", "u8"), ("y", "u8")),
        "A.call": _args(("a", "u8"), ("b", "u8"), ("gone", "bool")),
    }
    after = {
        "A.call": _args(("b", "u16"), ("a", "u8"), ("new", "bool")),
        "B.call": _args(("x", "u32")),
    }
    changes = diff_extrinsic_signatures(before, after)
    assert [(c.call, c.kind, c.arg) for c in changes] == [
        ("A.call", "arg_added", "new"),
        ("A.call", "arg_removed", "gone"),
        ("A.call", "arg_reordered", "a"),
        ("A.call", "arg_reordered", "b"),
        ("A.call", "arg_retyped", "b"),
        ("B.call", "arg_removed", "y"),
        ("B.call", "arg_retyped", "x"),
    ]


def test_calls_present_on_only_one_side_are_ignored():
    before = {"Old.call": _args(("a", "u8"))}
    after = {"New.call": _args(("a", "u16"))}
    assert diff_extrinsic_signatures(before, after) == []


def test_tuple_args_and_whitespace_are_normalized():
    before = {f" {CALL} ": [("hotkey", " AccountId ")]}
    after = {CALL: _args(("hotkey", "AccountId"))}
    assert diff_extrinsic_signatures(before, after) == []


def test_none_argument_list_is_treated_as_empty():
    [change] = diff_extrinsic_signatures({CALL: None}, {CALL: _args(("a", "u8"))})
    assert change.kind == "arg_added"


def test_output_is_deterministic_regardless_of_input_order():
    before = {f"P.c{i}": _args(("a", "u8"), ("b", "u8")) for i in range(5)}
    after = {f"P.c{i}": _args(("b", "u16"), ("c", "u8")) for i in reversed(range(5))}
    first = diff_extrinsic_signatures(before, after)
    second = diff_extrinsic_signatures(dict(reversed(list(before.items()))), after)
    assert first == second
    assert first == diff_extrinsic_signatures(before, after)


def test_inputs_are_not_mutated_and_result_is_frozen():
    before = {CALL: _args(("a", "u8"))}
    after = {CALL: _args(("a", "u16"))}
    snapshot = (repr(before), repr(after))
    [change] = diff_extrinsic_signatures(before, after)
    assert (repr(before), repr(after)) == snapshot
    with pytest.raises(dataclasses.FrozenInstanceError):
        change.kind = "other"


@pytest.mark.parametrize(
    "calls",
    [
        ["not", "a", "mapping"],
        {"": []},
        {1: []},
        {CALL: "hotkey"},
        {CALL: [42]},
        {CALL: [("only-name",)]},
        {CALL: [{"name": "", "type": "u8"}]},
        {CALL: [{"name": "a"}]},
        {CALL: [{"name": "a", "type": 3}]},
        {CALL: _args(("a", "u8"), ("a", "u16"))},
        {CALL: [], f" {CALL}": []},
    ],
)
def test_malformed_inputs_raise_value_error(calls):
    with pytest.raises(ValueError):
        diff_extrinsic_signatures(calls, {})
    with pytest.raises(ValueError):
        diff_extrinsic_signatures({}, calls)
