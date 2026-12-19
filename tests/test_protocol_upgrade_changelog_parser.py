"""Tests for the runtime upgrade changelog parser."""

import pytest

from subnet_upgrade_radar.protocol_upgrade_changelog_parser import (
    BREAKING_MARKER_PATTERN,
    ChangelogEntry,
    format_breaking_summary,
    parse_protocol_upgrade_changelog,
    parse_spec_blocks,
    summarize_breaking_changes,
)

SAMPLE = """
# Runtime upgrades

## Runtime upgrade 505 -> 506
- Pallet SubtensorModule
- +call SubtensorModule.sudo_set_subnet_emission_weights_v2
- -call SubtensorModule.sudo_set_subnet_emission_weights
- Breaking: removed extrinsic SubtensorModule.sudo_set_subnet_emission_weights
- Pallet Commitments added call Commitments.set_commitment

## Runtime upgrade 506 -> 507
Spec version: 507
- add call SubtensorModule.new_call
- [breaking] storage changed for SubtensorModule.Tempo
- Minor refactor of report.py
"""


def test_parse_sample_structure():
    entries = parse_protocol_upgrade_changelog(SAMPLE)
    assert [e.spec_version for e in entries] == [506, 506, 506, 506, 506, 507, 507, 507]
    assert all(isinstance(e, ChangelogEntry) for e in entries)

    first = entries[0]
    assert first.pallets == ("SubtensorModule",)
    assert first.calls_added == ()
    assert first.calls_removed == ()
    assert first.breaking is False
    assert first.text == "- Pallet SubtensorModule"
    assert first.level == 0

    assert entries[1].pallets == ("SubtensorModule",)
    assert entries[1].calls_added == ("SubtensorModule.sudo_set_subnet_emission_weights_v2",)
    assert entries[1].breaking is False

    assert entries[2].calls_removed == ("SubtensorModule.sudo_set_subnet_emission_weights",)
    assert entries[2].calls_added == ()
    assert entries[2].breaking is False

    assert entries[3].breaking is True
    assert entries[3].calls_removed == ("SubtensorModule.sudo_set_subnet_emission_weights",)
    assert entries[3].pallets == ("SubtensorModule",)

    assert entries[4].pallets == ("Commitments",)
    assert entries[4].calls_added == ("Commitments.set_commitment",)
    assert entries[4].breaking is False

    assert entries[5].calls_added == ("SubtensorModule.new_call",)
    assert entries[6].breaking is True
    assert entries[6].pallets == ()
    assert entries[6].text == "- [breaking] storage changed for SubtensorModule.Tempo"
    assert entries[7].breaking is False


def test_preamble_and_unrelated_headings_are_ignored():
    text = """
Some intro text mentioning Pallet Foo and -call Foo.bar.

## Runtime upgrade 100 -> 101
- Pallet Alpha
# Appendix
- -call Ignored.call
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert len(entries) == 1
    assert entries[0].spec_version == 101
    assert entries[0].pallets == ("Alpha",)


def test_empty_and_whitespace_input_returns_empty_list():
    assert parse_protocol_upgrade_changelog("") == []
    assert parse_protocol_upgrade_changelog("\n\n   \n") == []
    assert parse_protocol_upgrade_changelog("## Runtime upgrade 1 -> 2\n\n") == []


def test_entries_are_sorted_by_spec_version_then_position():
    text = """
## Runtime upgrade 510
- +call B.one

## Runtime upgrade 500
- +call A.one
- +call A.two
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert [e.spec_version for e in entries] == [500, 500, 510]
    assert [e.calls_added for e in entries] == [("A.one",), ("A.two",), ("B.one",)]
    assert entries[0].level == 1
    assert entries[1].level == 1
    assert entries[2].level == 0


def test_numeric_spec_ordering_not_lexical():
    text = """
## Runtime upgrade 507
- [breaking] z

## Runtime upgrade 1000
- [breaking] y

## Runtime upgrade 99
- [breaking] x
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert [e.spec_version for e in entries] == [99, 507, 1000]


def test_breaking_marker_variants():
    text = """
## Runtime upgrade 10
- breaking: removed foo
- [BREAKING] changed bar
- (breaking) changed baz
- !breaking changed qux
- BREAKING
- removed call Foo.bar (breaking change requires migration)
- Plenty of nonbreaking changes here
- A breaking thing happens; honestly
- breaking something subtle
- non-breaking change
- a nonbreaking change
- BREAKING CHANGE in API
"""
    entries = parse_protocol_upgrade_changelog(text)
    flags = [e.breaking for e in entries]
    assert flags == [True, True, True, True, True, True, False, False, False, False, False, True]


def test_bullets_and_numbered_lists_are_accepted():
    text = """
## Runtime upgrade 11
* +call P.a
+ -call P.old
1. added call P.b
2) removed extrinsic P.c
- added pallet Q
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert entries[0].calls_added == ("P.a",)
    assert entries[1].calls_removed == ("P.old",)
    assert entries[2].calls_added == ("P.b",)
    assert entries[3].calls_removed == ("P.c",)
    assert entries[4].pallets == ("Q",)


def test_multiple_calls_on_one_line_are_sorted_and_deduplicated():
    text = """
## Runtime upgrade 12
- added call Z.b, added call A.a, removed call Z.b, +call A.c
"""
    entries = parse_protocol_upgrade_changelog(text)
    entry = entries[0]
    assert entry.calls_added == ("A.a", "A.c", "Z.b")
    assert entry.calls_removed == ("Z.b",)
    assert entry.pallets == ("A", "Z")


def test_bare_call_names_without_pallet():
    text = """
## Runtime upgrade 13
- add call sudo_set_weights
- remove call old_thing
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert entries[0].calls_added == ("sudo_set_weights",)
    assert entries[0].pallets == ()
    assert entries[1].calls_removed == ("old_thing",)


def test_pallet_mentions_do_not_capture_call_references():
    text = """
## Runtime upgrade 14
- added call Foo.bar and extra pallet text
- Pallet Baz
- deprecated pallet Qux
- removed call alpha.beta
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert entries[0].pallets == ("Foo",)
    assert entries[0].calls_added == ("Foo.bar",)
    assert entries[1].pallets == ("Baz",)
    assert entries[2].pallets == ("Qux",)
    assert entries[3].pallets == ("alpha",)
    assert entries[3].calls_removed == ("alpha.beta",)


def test_case_insensitive_keywords_preserve_name_case():
    text = """
## runtime upgrade 15
- ADDED CALL SubtensorModule.Foo
- Removed Call SubtensorModule.Bar
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert entries[0].calls_added == ("SubtensorModule.Foo",)
    assert entries[1].calls_removed == ("SubtensorModule.Bar",)


def test_spec_line_forms():
    text = """
spec_version = 20
- [breaking] a
Spec-Version: 21
- [breaking] b
spec version: 21 -> 22
- [breaking] c
### Upgrade to spec version v23
- [breaking] d
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert [e.spec_version for e in entries] == [20, 21, 22, 23]


def test_code_fences_are_skipped():
    text = """
## Runtime upgrade 30
- [breaking] real change
```
- +call Fake.call
```
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert len(entries) == 1
    assert entries[0].text == "- [breaking] real change"


def test_accepts_iterable_of_lines():
    lines = ["## Runtime upgrade 40", "- +call A.b"]
    entries = parse_protocol_upgrade_changelog(lines)
    assert entries == [
        ChangelogEntry(
            spec_version=40,
            text="- +call A.b",
            pallets=("A",),
            calls_added=("A.b",),
            level=0,
        )
    ]


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        parse_protocol_upgrade_changelog([1, 2, 3])  # type: ignore[list-item]


def test_entry_is_frozen_and_normalizes_in_constructor():
    entry = ChangelogEntry(
        spec_version=5,
        text="x",
        pallets=("B", "A", "A"),
        calls_added=("B.x", "A.x"),
        breaking=1,  # type: ignore[arg-type]
    )
    assert entry.pallets == ("A", "B")
    assert entry.calls_added == ("A.x", "B.x")
    assert entry.breaking is True
    assert entry.to_dict() == {
        "spec_version": 5,
        "level": 0,
        "pallets": ["A", "B"],
        "calls_added": ["A.x", "B.x"],
        "calls_removed": [],
        "breaking": True,
        "text": "x",
    }
    with pytest.raises(Exception):
        entry.spec_version = 6  # type: ignore[misc]


def test_entries_hashable_and_equal():
    a = ChangelogEntry(spec_version=1, text="t", pallets=("P",))
    b = ChangelogEntry(spec_version=1, text="t", pallets=("P",))
    assert a == b
    assert hash(a) == hash(b)


def test_summarize_breaking_changes_groups_and_sorts():
    entries = parse_protocol_upgrade_changelog(SAMPLE)
    summary = summarize_breaking_changes(entries)
    assert list(summary) == [506, 507]
    assert [e.spec_version for e in summary[506]] == [506]
    assert summary[506][0].text.startswith("- Breaking:")
    assert [e.text for e in summary[507]] == [
        "- [breaking] storage changed for SubtensorModule.Tempo"
    ]


def test_summarize_omits_specs_without_breaking_entries():
    entries = parse_protocol_upgrade_changelog(SAMPLE)
    summary = summarize_breaking_changes(entries)
    assert 505 not in summary
    assert all(all(e.breaking for e in group) for group in summary.values())


def test_summarize_accepts_mapping_entries_and_preserves_order():
    mappings = [
        {"spec_version": 3, "text": "b", "breaking": True},
        {"spec_version": 2, "text": "not breaking", "breaking": False},
        {"spec_version": 3, "text": "a", "breaking": True},
        {"spec_version": 1, "text": "z", "breaking": True},
    ]
    summary = summarize_breaking_changes(mappings)
    assert list(summary) == [1, 3]
    assert [e.text for e in summary[3]] == ["b", "a"]
    assert all(isinstance(e, ChangelogEntry) for group in summary.values() for e in group)


def test_summarize_empty():
    assert summarize_breaking_changes([]) == {}


def test_summarize_rejects_other_types():
    with pytest.raises(TypeError):
        summarize_breaking_changes(["not an entry"])  # type: ignore[list-item]


def test_parse_is_deterministic_across_calls():
    assert parse_protocol_upgrade_changelog(SAMPLE) == parse_protocol_upgrade_changelog(SAMPLE)


def test_parse_spec_blocks_groups_all_entries_in_order():
    blocks = parse_spec_blocks(SAMPLE)
    assert list(blocks) == [506, 507]
    assert len(blocks[506]) == 5
    assert len(blocks[507]) == 3
    assert all(e.spec_version == 506 for e in blocks[506])


def test_format_breaking_summary_renders_sorted_text():
    entries = parse_protocol_upgrade_changelog(SAMPLE)
    rendered = format_breaking_summary(entries)
    assert rendered == (
        "Spec 506: 1 breaking change(s)\n"
        "  - - Breaking: removed extrinsic SubtensorModule.sudo_set_subnet_emission_weights\n"
        "Spec 507: 1 breaking change(s)\n"
        "  - - [breaking] storage changed for SubtensorModule.Tempo"
    )
    assert format_breaking_summary([]) == ""


def test_breaking_marker_pattern_public_constant():
    assert BREAKING_MARKER_PATTERN.search("Breaking: x")
    assert BREAKING_MARKER_PATTERN.search("x [breaking]")
    assert BREAKING_MARKER_PATTERN.search("x (breaking)")
    assert not BREAKING_MARKER_PATTERN.search("non-breaking change")


def test_dotted_pallet_mentions_are_ignored():
    text = """
## Runtime upgrade 50
- Pallet SubtensorModule.max_validators_limit
- +call Other.call
"""
    entries = parse_protocol_upgrade_changelog(text)
    assert entries[0].pallets == ()
    assert entries[1].pallets == ("Other",)


def test_module_imports_only_stdlib():
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "src" / "subnet_upgrade_radar" / "protocol_upgrade_changelog_parser.py"
    tree = ast.parse(source.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "dataclasses", "re", "typing"}
