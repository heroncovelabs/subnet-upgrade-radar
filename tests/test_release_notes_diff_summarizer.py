"""Contract-level tests for summarizeReleaseNotesDiff."""

import dataclasses

import pytest

from subnet_upgrade_radar.release_notes_diff_summarizer import (
    ReleaseNotesDiff,
    summarizeReleaseNotesDiff,
)


def _notes(version, headings):
    return {"version": version, "headings": headings}


def test_added_changed_removed_with_counts():
    before = _notes("1.0.0", {"Fixes": ["a"], "Removals": "x", "Same": "s"})
    after = _notes("1.1.0", {"Fixes": ["a", "b"], "Security": "y", "Same": "s"})
    result = summarizeReleaseNotesDiff(before, after)
    assert result == ReleaseNotesDiff(
        before_version="1.0.0",
        after_version="1.1.0",
        added=("Security",),
        changed=("Fixes",),
        removed=("Removals",),
    )
    assert result.counts == {"added": 1, "changed": 1, "removed": 1, "total": 3}


def test_ordering_ignores_insertion_order():
    names = ["beta", "Alpha", "alpha", "Gamma"]
    expected = ("Alpha", "alpha", "beta", "Gamma")
    for ordered in (names, names[::-1]):
        headings = {name: "" for name in ordered}
        changed = {name: "new" for name in ordered}
        empty = _notes("0", {})
        full = _notes("1", headings)
        assert summarizeReleaseNotesDiff(empty, full).added == expected
        assert summarizeReleaseNotesDiff(full, empty).removed == expected
        assert summarizeReleaseNotesDiff(full, _notes("2", changed)).changed == expected


def test_formatting_only_differences_are_not_changes():
    before = _notes("1", {" Fixes ": "\none  \r\ntwo\r\n\n"})
    after = _notes("2", {"Fixes": ("one", "two")})
    assert summarizeReleaseNotesDiff(before, after).counts["total"] == 0


def test_line_order_and_heading_case_are_significant():
    before = _notes("1", {"Fixes": ["a", "b"], "Notes": "n"})
    after = _notes("2", {"Fixes": ["b", "a"], "notes": "n"})
    result = summarizeReleaseNotesDiff(before, after)
    assert result.changed == ("Fixes",)
    assert result.added == ("notes",)
    assert result.removed == ("Notes",)


def test_result_is_frozen():
    result = summarizeReleaseNotesDiff(_notes("1", {}), _notes("2", {}))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.added = ("x",)


@pytest.mark.parametrize(
    "bad, error",
    [
        (None, TypeError),
        ({"headings": {}}, ValueError),
        (_notes(" ", {}), ValueError),
        (_notes("1", ["Fixes"]), TypeError),
        (_notes("1", {1: "x"}), TypeError),
        (_notes("1", {"  ": "x"}), ValueError),
        (_notes("1", {"A": "x", " A": "y"}), ValueError),
        (_notes("1", {"A": None}), TypeError),
        (_notes("1", {"A": [1]}), TypeError),
    ],
)
def test_invalid_input_is_rejected_on_either_side(bad, error):
    good = _notes("1", {})
    with pytest.raises(error):
        summarizeReleaseNotesDiff(bad, good)
    with pytest.raises(error):
        summarizeReleaseNotesDiff(good, bad)
