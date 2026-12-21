import pytest

from subnet_upgrade_radar.deprecation_tracker import track_deprecations


def _names(entries):
    return [e["name"] for e in entries]


def test_classification_and_sorting():
    items = [
        {"name": "c", "removal_block": 50_000},
        {"name": "b", "removal_block": 1_050},
        {"name": "a", "removal_block": 900},
        {"name": "z", "removal_block": 100},
        {"name": "n"},
    ]
    out = track_deprecations(items, current_block=1_000)
    assert _names(out["removed_breaking"]) == ["z", "a"]
    assert _names(out["imminent_removal"]) == ["b"]
    assert _names(out["active_warning"]) == ["c", "n"]
    assert out["imminent_removal"][0]["blocks_remaining"] == 50


def test_boundaries():
    out = track_deprecations(
        [{"name": "eq", "removal_block": 10}, {"name": "edge", "removal_block": 15}, {"name": "out", "removal_block": 16}],
        current_block=10,
        imminent_window=5,
    )
    assert _names(out["removed_breaking"]) == ["eq"]
    assert _names(out["imminent_removal"]) == ["edge"]
    assert _names(out["active_warning"]) == ["out"]


def test_deterministic_tie_break_and_empty():
    a = [{"name": "y", "removal_block": 5}, {"name": "x", "removal_block": 5}]
    assert track_deprecations(a, current_block=0, imminent_window=10) == track_deprecations(
        list(reversed(a)), current_block=0, imminent_window=10
    )
    assert _names(track_deprecations(a, current_block=0, imminent_window=10)["imminent_removal"]) == ["x", "y"]
    assert track_deprecations([], current_block=1) == {
        "active_warning": [],
        "imminent_removal": [],
        "removed_breaking": [],
    }


def test_input_not_mutated():
    item = {"name": " m ", "kind": "rpc", "removal_block": 1}
    out = track_deprecations([item], current_block=5)
    assert item == {"name": " m ", "kind": "rpc", "removal_block": 1}
    assert out["removed_breaking"][0]["name"] == "m"


@pytest.mark.parametrize(
    "items,block",
    [
        ([{"removal_block": 1}], 1),
        ([{"name": "a", "removal_block": -1}], 1),
        ([{"name": "a", "removal_block": True}], 1),
        ([{"name": "a"}, {"name": "a"}], 1),
        (["a"], 1),
        ([], -1),
        ([], None),
    ],
)
def test_invalid(items, block):
    with pytest.raises(ValueError):
        track_deprecations(items, current_block=block)
