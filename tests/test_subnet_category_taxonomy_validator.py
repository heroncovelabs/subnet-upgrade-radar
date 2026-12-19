import pytest

from subnet_upgrade_radar.subnet_category_taxonomy_validator import (
    CategoryProblem,
    render_category_problems,
    validate_subnet_categories,
)

TAXONOMY = {
    "categories": {
        "ai": None,
        "ai/inference": "ai",
        "ai/inference/llm": "ai/inference",
        "ai/training": "ai",
        "storage": None,
    },
    "deprecated": {
        "llm": "ai/inference/llm",
        "misc": None,
    },
}


def _entry(netuid, *categories):
    return {"netuid": netuid, "categories": list(categories)}


def test_valid_entries_have_no_problems():
    entries = [
        _entry(1, "ai", "ai/inference", "ai/inference/llm"),
        _entry(9, "storage"),
        _entry(18, "ai/training", "ai", "storage"),
        _entry(21),
    ]
    assert validate_subnet_categories(entries, taxonomy=TAXONOMY) == []
    assert validate_subnet_categories([], taxonomy=TAXONOMY) == []


def test_unknown_category_is_reported():
    problems = validate_subnet_categories([_entry(3, "ai", "gaming")], taxonomy=TAXONOMY)
    assert problems == [
        CategoryProblem(0, 3, "gaming", "unknown_category", "category 'gaming' is not in the taxonomy")
    ]


def test_tags_are_case_sensitive():
    problems = validate_subnet_categories([_entry(3, "AI")], taxonomy=TAXONOMY)
    assert [p.code for p in problems] == ["unknown_category"]


def test_deprecated_category_suggests_replacement():
    problems = validate_subnet_categories([_entry(4, "llm", "misc")], taxonomy=TAXONOMY)
    assert problems == [
        CategoryProblem(
            0, 4, "llm", "deprecated_category", "category 'llm' is deprecated; use 'ai/inference/llm' instead"
        ),
        CategoryProblem(0, 4, "misc", "deprecated_category", "category 'misc' is deprecated"),
    ]


def test_child_without_parent_is_reported_for_each_missing_link():
    problems = validate_subnet_categories([_entry(5, "ai/inference/llm")], taxonomy=TAXONOMY)
    assert problems == [
        CategoryProblem(
            0, 5, "ai/inference/llm", "missing_parent",
            "category 'ai/inference/llm' requires parent category 'ai/inference'",
        )
    ]
    problems = validate_subnet_categories([_entry(5, "ai/inference", "ai/inference/llm")], taxonomy=TAXONOMY)
    assert problems == [
        CategoryProblem(
            0, 5, "ai/inference", "missing_parent", "category 'ai/inference' requires parent category 'ai'"
        )
    ]


def test_duplicate_category_is_reported_once_per_repeat():
    problems = validate_subnet_categories([_entry(6, "storage", "storage", "storage")], taxonomy=TAXONOMY)
    assert [(p.category, p.code) for p in problems] == [
        ("storage", "duplicate_category"),
        ("storage", "duplicate_category"),
    ]


@pytest.mark.parametrize("tag", ["", "   ", None, 7])
def test_invalid_tags_are_reported(tag):
    problems = validate_subnet_categories([_entry(7, "storage", tag)], taxonomy=TAXONOMY)
    assert problems == [
        CategoryProblem(0, 7, "", "invalid_tag", f"tag {tag!r} must be a non-empty string")
    ]


@pytest.mark.parametrize(
    ("entry", "netuid", "detail"),
    [
        ("not-a-mapping", None, "entry must be a mapping"),
        ({"categories": ["ai"]}, None, "netuid must be a non-negative integer"),
        ({"netuid": True, "categories": ["ai"]}, None, "netuid must be a non-negative integer"),
        ({"netuid": -1, "categories": ["ai"]}, None, "netuid must be a non-negative integer"),
        ({"netuid": 8}, 8, "categories must be a list of tags"),
        ({"netuid": 8, "categories": "ai"}, 8, "categories must be a list of tags"),
    ],
)
def test_malformed_entries_are_reported(entry, netuid, detail):
    problems = validate_subnet_categories([entry], taxonomy=TAXONOMY)
    assert problems == [CategoryProblem(0, netuid, "", "invalid_entry", detail)]


def test_problems_are_sorted_by_entry_then_tag_then_code():
    entries = [
        _entry(30, "zeta", "ai/training", "llm", "ai/training"),
        _entry(2, "storage", "gaming"),
    ]
    problems = validate_subnet_categories(entries, taxonomy=TAXONOMY)
    assert [(p.index, p.netuid, p.category, p.code) for p in problems] == [
        (0, 30, "ai/training", "duplicate_category"),
        (0, 30, "ai/training", "missing_parent"),
        (0, 30, "llm", "deprecated_category"),
        (0, 30, "zeta", "unknown_category"),
        (1, 2, "gaming", "unknown_category"),
    ]


def test_result_is_deterministic_and_does_not_mutate_input():
    entries = [_entry(1, "zeta", "ai/inference", "misc"), _entry(2, "llm")]
    snapshot = [dict(e, categories=list(e["categories"])) for e in entries]
    first = validate_subnet_categories(entries, taxonomy=TAXONOMY)
    second = validate_subnet_categories(iter(entries), taxonomy=TAXONOMY)
    assert first == second
    assert entries == snapshot


def test_accepts_tuples_of_tags():
    entries = [{"netuid": 1, "categories": ("ai", "ai/training")}]
    assert validate_subnet_categories(entries, taxonomy=TAXONOMY) == []


def test_render_lists_problems_and_all_clear():
    entries = [_entry(4, "llm"), "bad"]
    problems = validate_subnet_categories(entries, taxonomy=TAXONOMY)
    assert render_category_problems(problems) == (
        "netuid 4: [deprecated_category] category 'llm' is deprecated; use 'ai/inference/llm' instead\n"
        "entry #1: [invalid_entry] entry must be a mapping"
    )
    assert render_category_problems([]) == "No category problems found."


@pytest.mark.parametrize(
    ("taxonomy", "message"),
    [
        ("nope", "taxonomy must be a mapping"),
        ({"categories": ["ai"]}, "must be mappings"),
        ({"categories": {"ai/x": "ai"}}, "category 'ai/x' has unknown parent 'ai'"),
        ({"categories": {"a": "b", "b": "a"}}, "category 'a' is part of a parent cycle"),
        ({"categories": {"ai": None}, "deprecated": {"ai": None}}, "deprecated tag 'ai' is also an allowed category"),
        ({"categories": {"ai": None}, "deprecated": {"ml": "x"}}, "deprecated tag 'ml' has unknown replacement 'x'"),
    ],
)
def test_inconsistent_taxonomy_is_rejected(taxonomy, message):
    with pytest.raises(ValueError, match=message):
        validate_subnet_categories([], taxonomy=taxonomy)


def test_taxonomy_is_keyword_only():
    with pytest.raises(TypeError):
        validate_subnet_categories([], TAXONOMY)  # type: ignore[misc]
