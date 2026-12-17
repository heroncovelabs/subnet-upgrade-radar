import copy

import pytest

from subnet_upgrade_radar.pallet_index import (
    build_lifecycle_index,
    lookup_symbol,
    render_deprecation_table,
)


def _snap(version, pallets):
    return {"spec_version": version, "pallets": pallets}


SNAPSHOTS = [
    _snap(505, {
        "SubtensorModule": {
            "calls": ["burned_register", "sudo_set_weights"],
            "storage": {"Weights": "Vec<u16>", "TotalStake": "u64"},
        },
        "Legacy": {"calls": ["ping"], "storage": {}},
    }),
    _snap(506, {
        "SubtensorModule": {
            "calls": ["burned_register", "sudo_set_weights_v2"],
            "storage": {"Weights": "Vec<u64>", "TotalStake": "u64"},
        },
        "Legacy": {"calls": ["ping"], "storage": {}},
    }),
    _snap(507, {
        "SubtensorModule": {
            "calls": ["burned_register", "sudo_set_weights_v2"],
            "storage": {"Weights": "Vec<u64>"},
        },
    }),
]


def test_tracks_first_last_seen_type_changes_and_removals():
    index = build_lifecycle_index(SNAPSHOTS)
    assert index["spec_versions"] == [505, 506, 507]

    assert lookup_symbol(index, "Legacy") == {
        "kind": "pallet", "pallet": "Legacy", "item": None,
        "first_seen": 505, "last_seen": 506, "type_changed_at": [],
        "removed_at": 507, "type": None,
    }
    weights = lookup_symbol(index, "SubtensorModule", "Weights")
    assert weights["kind"] == "storage"
    assert (weights["first_seen"], weights["last_seen"], weights["removed_at"]) == (505, 507, None)
    assert weights["type_changed_at"] == [506]
    assert weights["type"] == "Vec<u64>"

    old_call = lookup_symbol(index, "SubtensorModule", "sudo_set_weights")
    assert (old_call["kind"], old_call["last_seen"], old_call["removed_at"]) == ("call", 505, 506)
    new_call = lookup_symbol(index, "SubtensorModule", "sudo_set_weights_v2")
    assert (new_call["first_seen"], new_call["removed_at"]) == (506, None)
    assert lookup_symbol(index, "SubtensorModule", "TotalStake")["removed_at"] == 507
    assert lookup_symbol(index, "Legacy", "ping")["removed_at"] == 507


def test_symbols_are_sorted_by_pallet_kind_item():
    index = build_lifecycle_index(SNAPSHOTS)
    keys = [(r["pallet"], r["kind"], r["item"]) for r in index["symbols"]]
    assert keys == [
        ("Legacy", "pallet", None),
        ("Legacy", "call", "ping"),
        ("SubtensorModule", "pallet", None),
        ("SubtensorModule", "call", "burned_register"),
        ("SubtensorModule", "call", "sudo_set_weights"),
        ("SubtensorModule", "call", "sudo_set_weights_v2"),
        ("SubtensorModule", "storage", "TotalStake"),
        ("SubtensorModule", "storage", "Weights"),
    ]


def test_input_order_does_not_matter_and_output_is_deterministic():
    original = copy.deepcopy(SNAPSHOTS)
    forward = build_lifecycle_index(SNAPSHOTS)
    reverse = build_lifecycle_index(list(reversed(SNAPSHOTS)))
    assert forward == reverse == build_lifecycle_index(iter(SNAPSHOTS))
    assert render_deprecation_table(forward) == render_deprecation_table(reverse)
    assert SNAPSHOTS == original


def test_readded_symbol_keeps_first_seen_and_clears_removed_at():
    index = build_lifecycle_index([
        _snap(1, {"P": {"storage": {"S": "u8"}}}),
        _snap(2, {"P": {}}),
        _snap(3, {"P": {"storage": {"S": "u16"}}}),
    ])
    record = lookup_symbol(index, "P", "S")
    assert (record["first_seen"], record["last_seen"], record["removed_at"]) == (1, 3, None)
    assert record["type_changed_at"] == [3]


def test_empty_and_sparse_inputs():
    assert build_lifecycle_index([]) == {"spec_versions": [], "symbols": []}
    index = build_lifecycle_index([{"spec_version": 9}, _snap(10, {"P": None})])
    assert index["spec_versions"] == [9, 10]
    assert lookup_symbol(index, "P")["first_seen"] == 10
    assert render_deprecation_table(build_lifecycle_index([])) == "No removed or type-changed symbols.\n"


def test_lookup_unknown_and_kind_disambiguation():
    index = build_lifecycle_index([
        _snap(1, {"P": {"calls": ["dup"], "storage": {"dup": "u32"}}}),
    ])
    assert lookup_symbol(index, "P", "dup")["kind"] == "call"
    assert lookup_symbol(index, "P", "dup", kind="storage")["type"] == "u32"
    assert lookup_symbol(index, "P", "missing") is None
    assert lookup_symbol(index, "Nope") is None
    with pytest.raises(ValueError):
        lookup_symbol(index, "P", "dup", kind="event")
    with pytest.raises(ValueError):
        lookup_symbol({}, "P")


def test_render_deprecation_table():
    table = render_deprecation_table(build_lifecycle_index(SNAPSHOTS))
    assert table == (
        "| Kind | Symbol | First seen | Last seen | Type changed at | Removed at |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| pallet | Legacy | 505 | 506 | - | 507 |\n"
        "| call | Legacy.ping | 505 | 506 | - | 507 |\n"
        "| call | SubtensorModule.sudo_set_weights | 505 | 505 | - | 506 |\n"
        "| storage | SubtensorModule.TotalStake | 505 | 506 | - | 507 |\n"
        "| storage | SubtensorModule.Weights | 505 | 507 | 506 | - |\n"
    )


def test_render_rejects_malformed_index():
    with pytest.raises(ValueError):
        render_deprecation_table({"symbols": "nope"})
    with pytest.raises(ValueError):
        render_deprecation_table(None)


@pytest.mark.parametrize("snapshots", [
    "not-a-list",
    {"spec_version": 1},
    None,
    [None],
    [{"pallets": {}}],
    [{"spec_version": "505", "pallets": {}}],
    [{"spec_version": True, "pallets": {}}],
    [_snap(1, {}), _snap(1, {})],
    [_snap(1, ["P"])],
    [_snap(1, {"P": "body"})],
    [_snap(1, {"": {}})],
    [_snap(1, {"P": {"calls": "transfer"}})],
    [_snap(1, {"P": {"calls": [42]}})],
    [_snap(1, {"P": {"storage": ["S"]}})],
    [_snap(1, {"P": {"storage": {"S": 7}}})],
])
def test_malformed_input_raises_value_error(snapshots):
    with pytest.raises(ValueError):
        build_lifecycle_index(snapshots)


def test_error_messages_do_not_echo_values():
    secret = "sk-very-secret-token"
    with pytest.raises(ValueError) as excinfo:
        build_lifecycle_index([{"spec_version": secret, "pallets": {}}])
    assert secret not in str(excinfo.value)
