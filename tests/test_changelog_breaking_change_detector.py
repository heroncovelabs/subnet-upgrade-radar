"""Tests for the changelog breaking-change detector."""

import pytest

from subnet_upgrade_radar.changelog_breaking_change_detector import (
    MARKER_BANG,
    MARKER_FOOTER,
    MARKER_PREFIX,
    MARKER_TAG,
    BreakingChangeEntry,
    detectChangelogBreakingChanges,
)


def test_conventional_bang_header():
    records = detectChangelogBreakingChanges(
        [{"version": "1.4.0", "text": "feat(api)!: drop v1 weight endpoints"}]
    )
    assert records == [
        BreakingChangeEntry(
            index=0,
            version="1.4.0",
            scope="api",
            markers=(MARKER_BANG,),
            summary="drop v1 weight endpoints",
            text="feat(api)!: drop v1 weight endpoints",
        )
    ]


def test_footer_description_becomes_summary():
    text = (
        "refactor(subtensor): rename emission storage\n"
        "\n"
        "BREAKING CHANGE: SubnetEmissionWeights now stores Vec<u64>\n"
    )
    [record] = detectChangelogBreakingChanges([text])
    assert record.markers == (MARKER_FOOTER,)
    assert record.scope == "subtensor"
    assert record.version is None
    assert record.summary == "SubnetEmissionWeights now stores Vec<u64>"
    assert record.text == text.strip()


def test_hyphenated_footer_and_bang_are_both_reported_sorted():
    text = "fix!: tighten hotkey checks\nBREAKING-CHANGE: unregistered hotkeys are rejected"
    [record] = detectChangelogBreakingChanges([text])
    assert record.markers == (MARKER_FOOTER, MARKER_BANG)
    assert record.scope is None
    assert record.summary == "unregistered hotkeys are rejected"


def test_inline_tags_are_detected_and_stripped_from_summary():
    records = detectChangelogBreakingChanges(
        [
            "- [BREAKING] removed sudo_set_subnet_emission_weights",
            "* Storage Tempo changed type (breaking)",
        ]
    )
    assert [r.markers for r in records] == [(MARKER_TAG,), (MARKER_TAG,)]
    assert [r.summary for r in records] == [
        "removed sudo_set_subnet_emission_weights",
        "Storage Tempo changed type",
    ]


def test_breaking_prefix_header():
    [record] = detectChangelogBreakingChanges(["Breaking: serve_axon requires protocol 4"])
    assert record.markers == (MARKER_PREFIX,)
    assert record.scope is None
    assert record.summary == "serve_axon requires protocol 4"


def test_non_breaking_entries_are_skipped_and_index_tracks_input_position():
    records = detectChangelogBreakingChanges(
        [
            "feat: add commitments pallet",
            "fix(cli): typo in help text",
            {"version": 507, "text": "chore!: bump minimum Python to 3.11"},
            "docs: mention breaking changes policy",
            "   ",
        ]
    )
    assert [(r.index, r.version, r.markers) for r in records] == [(2, "507", (MARKER_BANG,))]


def test_lowercase_footer_and_plain_mentions_are_not_markers():
    records = detectChangelogBreakingChanges(
        [
            "feat: something\nbreaking change: not a valid footer",
            "fix: avoid nonbreaking regressions",
            "feat: support [breaking-news] feed",
        ]
    )
    assert records == []


def test_empty_input_returns_empty_list():
    assert detectChangelogBreakingChanges([]) == []
    assert detectChangelogBreakingChanges(iter(())) == []


def test_output_is_deterministic_and_input_not_mutated():
    entries = [
        {"version": "2.0.0", "text": "feat(sdk)!: new Synapse API\n[breaking] old API removed"},
        "fix: retry rpc",
        "BREAKING CHANGE: weights must be normalized",
    ]
    snapshot = [dict(e) if isinstance(e, dict) else e for e in entries]
    first = detectChangelogBreakingChanges(entries)
    second = detectChangelogBreakingChanges(entries)
    assert first == second
    assert entries == snapshot
    assert first[0].markers == (MARKER_TAG, MARKER_BANG)
    assert first[0].summary == "new Synapse API"
    assert first[1].index == 2
    assert first[1].markers == (MARKER_FOOTER,)
    assert first[1].summary == "weights must be normalized"


def test_empty_footer_description_falls_back_to_header():
    [record] = detectChangelogBreakingChanges(["perf(rpc): batch requests\nBREAKING CHANGE:"])
    assert record.summary == "batch requests"


def test_to_dict_is_json_friendly():
    [record] = detectChangelogBreakingChanges([{"version": "1.0", "text": "feat!: x"}])
    assert record.to_dict() == {
        "index": 0,
        "version": "1.0",
        "scope": None,
        "markers": [MARKER_BANG],
        "summary": "x",
        "text": "feat!: x",
    }


def test_blank_version_is_treated_as_missing():
    [record] = detectChangelogBreakingChanges([{"version": "  ", "text": "feat!: x"}])
    assert record.version is None


def test_records_are_frozen():
    [record] = detectChangelogBreakingChanges(["feat!: x"])
    with pytest.raises(AttributeError):
        record.summary = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("entries", ["feat!: x", b"feat!: x", {"text": "feat!: x"}, None, 3])
def test_rejects_non_iterable_entries(entries):
    with pytest.raises(TypeError):
        detectChangelogBreakingChanges(entries)


@pytest.mark.parametrize(
    "entry",
    [None, 5, {"version": "1.0"}, {"text": 7}, {"text": "x", "version": True}, {"text": "x", "version": 1.5}],
)
def test_rejects_malformed_entries(entry):
    with pytest.raises(TypeError):
        detectChangelogBreakingChanges([entry])


def test_rejects_negative_integer_version():
    with pytest.raises(ValueError):
        detectChangelogBreakingChanges([{"version": -1, "text": "feat!: x"}])
