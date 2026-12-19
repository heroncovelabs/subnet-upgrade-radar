"""Deterministic unit tests for the capability directory search index."""

import itertools
import random

import pytest

from subnet_upgrade_radar.capability_directory_search_index import (
    DEFAULT_LIMIT,
    EXACT_MATCH_MULTIPLIER,
    FIELD_WEIGHTS,
    MIN_PREFIX_LENGTH,
    NETUID_MAX,
    DirectoryEntry,
    SearchHit,
    normalize_tags,
    search_capability_directory,
    tokenize,
)


def make_entry(**overrides):
    fields = {
        "subnet_id": 18,
        "name": "Text generation",
        "tags": ("text-generation", "LLM"),
        "summary": "Serves completions through the standard synapse.",
    }
    fields.update(overrides)
    return DirectoryEntry(**fields)


@pytest.fixture
def directory():
    return [
        make_entry(),
        DirectoryEntry(
            subnet_id=9,
            name="Pretraining",
            tags=("pretraining", "training"),
            summary="Incentivised pretraining of text models.",
        ),
        DirectoryEntry(
            subnet_id=21,
            name="Object storage",
            tags=("storage", "retrieval"),
            summary="Durable storage for datasets and checkpoints.",
        ),
        DirectoryEntry(
            subnet_id=53,
            name="Ormas Agents",
            tags=("coding-agent", "marketplace"),
            summary="Coding-agent job marketplace subnet.",
        ),
        DirectoryEntry(
            subnet_id=0,
            name="Root",
            tags=(),
            summary="",
        ),
    ]


def ids(hits):
    return [hit.subnet_id for hit in hits]


# --- tokenize / normalize_tags ------------------------------------------------


def test_tokenize_lowercases_and_splits_on_non_word_characters():
    assert tokenize("Text-generation, LLM_v2! (text)") == (
        "text",
        "generation",
        "llm_v2",
        "text",
    )


def test_tokenize_of_blank_text_is_empty():
    assert tokenize("") == ()
    assert tokenize("  --- !!  ") == ()


@pytest.mark.parametrize("value", [None, 5, ["a"]])
def test_tokenize_rejects_non_strings(value):
    with pytest.raises(ValueError):
        tokenize(value)


def test_normalize_tags_strips_lowercases_and_dedupes():
    assert normalize_tags(["  LLM ", "llm", "", "   ", "Text  Gen"]) == ("llm", "text gen")


def test_normalize_tags_accepts_none_and_empty():
    assert normalize_tags(None) == ()
    assert normalize_tags([]) == ()
    assert normalize_tags(iter(["a", "A", "b"])) == ("a", "b")


@pytest.mark.parametrize("tags", ["llm", b"llm", {"a": 1}, 5, ["x", 1], [None]])
def test_normalize_tags_rejects_malformed_input(tags):
    with pytest.raises(ValueError):
        normalize_tags(tags)


# --- DirectoryEntry -----------------------------------------------------------


def test_entry_normalises_tags_and_defaults():
    entry = DirectoryEntry(subnet_id=7, name="  Hello ", tags=["LLM", " llm ", "x"])
    assert entry.subnet_id == 7
    assert entry.name == "  Hello "
    assert entry.tags == ("llm", "x")
    assert entry.summary == ""
    assert entry.subnet == 7
    assert entry.netuid == 7


def test_entry_accepts_list_set_and_tuple_tags_and_ignores_none():
    assert DirectoryEntry(1, "A", ["b", "a"]).tags == ("b", "a")
    assert DirectoryEntry(1, "A", {"b", "a"}).tags == ("a", "b")
    assert DirectoryEntry(1, "A", None).tags == ()


def test_entry_is_frozen_and_hashable():
    entry = make_entry()
    with pytest.raises(Exception):
        entry.subnet_id = 19  # type: ignore[misc]
    assert hash(entry) == hash(make_entry())


def test_entry_from_mapping_round_trips():
    data = make_entry().to_dict()
    assert DirectoryEntry.from_mapping(data) == make_entry()
    assert DirectoryEntry.from_mapping({"subnet_id": 3, "name": "N"}).tags == ()


@pytest.mark.parametrize(
    "data",
    [
        "not-a-mapping",
        [],
        {"name": "missing id"},
        {"subnet_id": 1},
        {"subnet_id": 1, "name": "N", "extra": True},
        {"subnet_id": True, "name": "N"},
        {"subnet_id": 1, "name": "N", "tags": "llm"},
    ],
)
def test_entry_from_mapping_rejects_malformed_input(data):
    with pytest.raises(ValueError):
        DirectoryEntry.from_mapping(data)


@pytest.mark.parametrize("subnet_id", [-1, NETUID_MAX + 1, True, False, 1.0, "18", None])
def test_entry_rejects_invalid_subnet_id(subnet_id):
    with pytest.raises(ValueError):
        DirectoryEntry(subnet_id=subnet_id, name="N")


@pytest.mark.parametrize("subnet_id", [0, 18, NETUID_MAX])
def test_entry_accepts_boundary_subnet_ids(subnet_id):
    assert DirectoryEntry(subnet_id=subnet_id, name="N").subnet_id == subnet_id


@pytest.mark.parametrize("name", ["", "   ", 18, None, "two\nlines", "carriage\rreturn"])
def test_entry_rejects_invalid_name(name):
    with pytest.raises(ValueError):
        DirectoryEntry(subnet_id=1, name=name)


@pytest.mark.parametrize("summary", [None, 3, ["x"], "bad\nnewline"])
def test_entry_rejects_invalid_summary(summary):
    with pytest.raises(ValueError):
        DirectoryEntry(subnet_id=1, name="N", summary=summary)


@pytest.mark.parametrize("tags", ["llm", 5, ["a", 1], {"a": 1}])
def test_entry_rejects_invalid_tags(tags):
    with pytest.raises(ValueError):
        DirectoryEntry(subnet_id=1, name="N", tags=tags)


# --- search: happy paths and ordering ----------------------------------------


def test_empty_query_returns_no_hits(directory):
    assert search_capability_directory(directory, "") == []
    assert search_capability_directory(directory, "   ---  ") == []


def test_empty_directory_returns_no_hits():
    assert search_capability_directory([], "text") == []


def test_no_match_returns_empty(directory):
    assert search_capability_directory(directory, "quantum") == []


def test_single_token_ranks_name_above_summary_only_match(directory):
    # sn18: "text" is a tag token (from "text-generation") and a name token ->
    # 4 + 3 plus one extra copy of the best weight (4) = 11. The hyphenated tag
    # splits into "text" and "generation" and "text" is not in the summary.
    # sn9: only a summary token -> 2 * 1 = 2.
    hits = search_capability_directory(directory, "text")
    assert ids(hits) == [18, 9]
    assert [hit.score for hit in hits] == [11, 2]
    assert hits[0] == SearchHit(entry=make_entry(), score=11, matched=("text",))
    assert hits[0].name == "Text generation"
    assert hits[0].tags == ("text-generation", "llm")
    assert hits[0].summary.startswith("Serves")


def test_tag_beat_name_beat_summary_weights():
    entries = [
        DirectoryEntry(1, "Gamma", ("alpha",), "plain"),
        DirectoryEntry(2, "Alpha", (), "plain"),
        DirectoryEntry(3, "Beta", (), "alpha in summary"),
    ]
    hits = search_capability_directory(entries, "alpha")
    # tag 2*4, name 2*3, summary 2*1
    assert ids(hits) == [1, 2, 3]
    assert [hit.score for hit in hits] == [8, 6, 2]


def test_token_present_in_several_fields_sums_field_weights():
    entry = DirectoryEntry(5, "Text tools", ("text",), "text helper")
    hits = search_capability_directory([entry], "text")
    # tags 4 + name 3 + summary 1, plus one extra copy of the best weight (4)
    assert hits[0].score == (4 + 3 + 1) + 4
    assert hits[0].matched == ("text",)


def test_repeated_token_and_repeated_field_occurrences_count_once():
    a = DirectoryEntry(1, "text text", ("text", "TEXT"), "text text text")
    b = DirectoryEntry(2, "text", (), "")
    assert search_capability_directory([a, b], "text TEXT text") == search_capability_directory(
        [a, b], "text"
    )
    assert search_capability_directory([a, b], "text")[0].matched == ("text",)


def test_multiple_query_tokens_are_anded_and_additive(directory):
    # Only sn9 carries both "text" and "pretraining". "text" matches the summary
    # (2 * 1 = 2). "pretraining" is exact in the tag (4), name (3) and summary (1),
    # plus one extra copy of the best weight (4) -> 12. Total 14.
    hits = search_capability_directory(directory, "text pretraining")
    assert ids(hits) == [9]
    assert hits[0].score == 2 + (4 + 3 + 1) + 4
    assert hits[0].matched == ("text", "pretraining")


def test_and_semantics_exclude_partial_matches(directory):
    assert ids(search_capability_directory(directory, "storage")) == [21]
    assert ids(search_capability_directory(directory, "storage agents")) == []
    assert ids(search_capability_directory(directory, "storage checkpoint")) == [21]


def test_ordering_is_score_desc_then_subnet_id_asc():
    entries = [
        DirectoryEntry(30, "Widget", (), "x"),
        DirectoryEntry(10, "Widget", (), "x"),
        DirectoryEntry(20, "Widget", (), "x"),
    ]
    assert ids(search_capability_directory(entries, "widget")) == [10, 20, 30]


def test_matched_tokens_follow_first_query_order_without_duplicates():
    entry = DirectoryEntry(1, "Alpha beta", (), "gamma")
    hits = search_capability_directory([entry], "gamma BETA gamma al")
    assert hits[0].matched == ("gamma", "beta", "al")
    assert hits[0].score == 2 + 2 * 3 + 3


# --- prefix scoring -----------------------------------------------------------


def test_prefix_matches_are_weighted_by_best_field():
    entries = [
        DirectoryEntry(1, "Storage", ("unrelated",), "unrelated"),
        DirectoryEntry(2, "Other", ("storage-node",), "unrelated"),
        DirectoryEntry(3, "Other", (), "uses storage"),
        DirectoryEntry(4, "Other", (), "unrelated"),
    ]
    hits = search_capability_directory(entries, "stor")
    assert ids(hits) == [2, 1, 3]
    assert [hit.score for hit in hits] == [4, 3, 1]
    assert all(hit.matched == ("stor",) for hit in hits)


def test_exact_match_outranks_prefix_match():
    entries = [DirectoryEntry(1, "Storage", (), ""), DirectoryEntry(2, "Stored", (), "")]
    hits = search_capability_directory(entries, "storage")
    assert ids(hits) == [1]  # "stored" does not match the exact token "storage"
    hits = search_capability_directory(entries, "stor")
    assert ids(hits) == [1, 2]  # same field weight, tie broken by subnet id


def test_short_tokens_require_an_exact_match():
    entries = [
        DirectoryEntry(1, "Alpha", (), ""),
        DirectoryEntry(2, "Alpine", ("alpha",), ""),
    ]
    assert MIN_PREFIX_LENGTH == 2
    assert ids(search_capability_directory(entries, "a")) == []
    # "al" prefixes the tag "alpha" on sn2 (weight 4) and the name "alpha" on
    # sn1 (weight 3).
    hits = search_capability_directory(entries, "al")
    assert ids(hits) == [2, 1]
    assert [hit.score for hit in hits] == [FIELD_WEIGHTS["tags"], FIELD_WEIGHTS["name"]]
    assert all(hit.matched == ("al",) for hit in hits)


def test_min_prefix_length_boundary():
    entries = [DirectoryEntry(1, "Zeta", (), ""), DirectoryEntry(2, "Ze", (), "")]
    assert ids(search_capability_directory(entries, "z")) == []
    assert ids(search_capability_directory(entries, "ze")) == [2, 1]
    hits = search_capability_directory(entries, "ze")
    assert [hit.score for hit in hits] == [2 * 3, 3]  # exact "ze" vs prefix of "zeta"


def test_prefix_matches_tags_too_and_takes_the_best_field_weight():
    entry = DirectoryEntry(1, "Other", ("inference", "training"), "")
    hits = search_capability_directory([entry], "infer")
    assert hits[0].score == FIELD_WEIGHTS["tags"]
    assert hits[0].matched == ("infer",)
    # "tra" matches the tag "training" (4) only
    hits = search_capability_directory([entry], "tra")
    assert hits[0].score == FIELD_WEIGHTS["tags"]


def test_prefix_is_not_an_infix_or_suffix_match():
    entries = [DirectoryEntry(1, "Database", ("retrieval",), "")]
    assert search_capability_directory(entries, "base") == []
    assert search_capability_directory(entries, "trie") == []


def test_prefix_tokens_and_exact_tokens_combine_with_and():
    entries = [
        DirectoryEntry(1, "Storage node", (), "local store"),
        DirectoryEntry(2, "Storage node", (), "remote cache"),
    ]
    hits = search_capability_directory(entries, "stor cache")
    assert ids(hits) == [2]
    # "stor" is a name prefix (3), "cache" an exact summary token (2 * 1)
    assert hits[0].score == 3 + 2
    assert hits[0].matched == ("stor", "cache")


# --- subnet id term -----------------------------------------------------------


def test_subnet_id_matches_exactly_with_highest_weight(directory):
    hits = search_capability_directory(directory, "18")
    assert ids(hits) == [18]
    assert hits[0].score == 2 * FIELD_WEIGHTS["subnet_id"]
    assert hits[0].matched == ("18",)


def test_subnet_id_is_never_matched_by_prefix(directory):
    assert search_capability_directory(directory, "1") == []
    assert search_capability_directory(directory, "21") != []
    assert search_capability_directory(directory, "2") == []


def test_subnet_id_combined_with_word_token(directory):
    hits = search_capability_directory(directory, "21 storage")
    assert ids(hits) == [21]
    # "21" is the id term (2 * 8); "storage" is a tag (4), name (3) and summary (1)
    # token plus one extra copy of the best weight (4) -> 12.
    assert hits[0].score == 2 * FIELD_WEIGHTS["subnet_id"] + (4 + 3 + 1) + 4


def test_subnet_id_also_counts_as_a_matching_word_token():
    # "7" is both the id term of subnet 7 and a word token of a tag on subnet 7.
    entry = DirectoryEntry(7, "Other", ("7",), "")
    hits = search_capability_directory([entry], "7")
    assert hits[0].score == (FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["subnet_id"]) + FIELD_WEIGHTS["subnet_id"]
    # On subnet 1 the same tag still matches exactly: 2 * 4 = 8.
    other = DirectoryEntry(1, "Other", ("7",), "")
    hits = search_capability_directory([other], "7")
    assert hits[0].score == 2 * FIELD_WEIGHTS["tags"] == 8


def test_zero_subnet_is_addressable_by_id():
    hits = search_capability_directory([DirectoryEntry(0, "Root", (), "")], "0")
    assert ids(hits) == [0]


# --- limit, determinism, input validation ------------------------------------


def test_default_limit_caps_hits():
    entries = [DirectoryEntry(n + 1, "Common name", (), "") for n in range(DEFAULT_LIMIT + 5)]
    hits = search_capability_directory(entries, "common")
    assert ids(hits) == list(range(1, DEFAULT_LIMIT + 1))
    assert len(hits) == DEFAULT_LIMIT == 10


def test_explicit_limit_and_none_limit():
    entries = [DirectoryEntry(n + 1, "Common name", (), "") for n in range(5)]
    assert ids(search_capability_directory(entries, "common", limit=2)) == [1, 2]
    assert ids(search_capability_directory(entries, "common", limit=None)) == [1, 2, 3, 4, 5]
    assert search_capability_directory(entries, "common", limit=0) == []
    assert ids(search_capability_directory(entries, "common", limit=100)) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("limit", [-1, 1.5, True, "3", []])
def test_invalid_limit_raises(directory, limit):
    with pytest.raises(ValueError):
        search_capability_directory(directory, "text", limit=limit)


def test_invalid_query_raises(directory):
    for query in (None, 18, ["text"]):
        with pytest.raises(ValueError):
            search_capability_directory(directory, query)


def test_invalid_entries_raise():
    entries = [make_entry()]
    for bad in ("not-a-list", {"subnet_id": 1}, None, [{"subnet_id": 1, "name": "x"}], 5):
        # mappings and strings are not entry iterables
        with pytest.raises(ValueError):
            search_capability_directory(bad, "text")
    with pytest.raises(ValueError):
        search_capability_directory([make_entry(), make_entry(name="Another text entry")], "text")


def test_duplicate_subnet_ids_raise_even_when_limit_is_zero():
    with pytest.raises(ValueError):
        search_capability_directory([make_entry(), make_entry(subnet_id=18, name="Other")], "text", limit=0)


def test_entries_can_be_any_iterable_and_are_not_mutated(directory):
    original = list(directory)
    assert search_capability_directory(list(directory), "text")
    assert search_capability_directory(tuple(directory), "text")
    assert search_capability_directory(iter(reversed(directory)), "text") == search_capability_directory(
        directory, "text"
    )
    assert directory == original


def test_results_do_not_depend_on_input_order(directory):
    baseline = search_capability_directory(directory, "text stor 21")
    rng = random.Random(1234)
    for _ in range(10):
        shuffled = list(directory)
        rng.shuffle(shuffled)
        assert search_capability_directory(shuffled, "text stor 21") == baseline


def test_all_permutations_of_a_small_directory_rank_identically():
    entries = [
        DirectoryEntry(1, "Storage", ("storage",), ""),
        DirectoryEntry(2, "Stored", (), "storage storage"),
        DirectoryEntry(3, "Other", (), "stor"),
        DirectoryEntry(4, "Storage", (), ""),
    ]
    expected = search_capability_directory(entries, "stor")
    # sn3 has the exact summary token "stor" (2); every other hit is a prefix
    # match: sn1's tag (4) beats the name matches of sn2 and sn4 (3, tie broken
    # by subnet id). The summary on sn2 scores nothing because "storage" is
    # only a longer token, not the query token "stor" itself.
    assert ids(expected) == [1, 2, 4, 3]
    assert [hit.score for hit in expected] == [4, 3, 3, 2]
    for permutation in itertools.permutations(entries):
        assert search_capability_directory(list(permutation), "stor") == expected


def test_repeated_calls_return_equal_results(directory):
    first = search_capability_directory(directory, "text")
    second = search_capability_directory(directory, "text")
    assert first == second
    assert first is not second


def test_hits_expose_entry_fields():
    entry = make_entry()
    hit = search_capability_directory([entry], "text")[0]
    assert hit.entry is entry
    assert hit.subnet_id == 18
    assert hit.name == entry.name
    assert hit.tags == entry.tags
    assert hit.summary == entry.summary
    assert hit.score == (FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["name"]) + (
        EXACT_MATCH_MULTIPLIER - 1
    ) * FIELD_WEIGHTS["tags"]


# --- the canned directory exercises several scoring rules together ------------


def test_canned_directory_query_scores(directory):
    # "stor" is not an exact token anywhere; on sn21 it prefixes "storage" in
    # the tag, name and summary, and a prefix match scores the best field only
    # (the tag, weight 4) -> 4.
    hits = search_capability_directory(directory, "stor")
    assert ids(hits) == [21]
    assert hits[0].score == FIELD_WEIGHTS["tags"]
    assert hits[0].matched == ("stor",)

    # "agent" is the exact token of "coding-agent" in sn53's tag (4) and summary
    # (1), plus one extra copy of the best weight (4) -> 9. The plural "agents"
    # in the name is only a prefix of the query token, which does not count.
    hits = search_capability_directory(directory, "agent")
    assert ids(hits) == [53]
    assert hits[0].score == FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["summary"] + FIELD_WEIGHTS["tags"]
    assert hits[0].matched == ("agent",)

    # "marketplace" is exact in sn53's tag (4) and summary (1), plus the best
    # weight again (4) -> 13.
    hits = search_capability_directory(directory, "marketplace")
    assert ids(hits) == [53]
    assert hits[0].score == 4 + 1 + 4

    # "pretrain" is not an exact token; it prefixes "pretraining" in sn9's tag,
    # name and summary, so only the best field counts (tag, weight 4) -> 4.
    hits = search_capability_directory(directory, "pretrain")
    assert ids(hits) == [9]
    assert hits[0].score == FIELD_WEIGHTS["tags"]
    assert hits[0].matched == ("pretrain",)


def test_canned_directory_multi_token_query_keeps_only_full_matches(directory):
    # "storage" is exact on sn21; "stor" alone prefixes sn21 too.
    assert ids(search_capability_directory(directory, "stor storage")) == [21]
    # sn0 has no matching token other than its id: "0" matches its id term only.
    hits = search_capability_directory(directory, "0")
    assert ids(hits) == [0]
    assert hits[0].score == EXACT_MATCH_MULTIPLIER * FIELD_WEIGHTS["subnet_id"]
    assert ids(search_capability_directory(directory, "roo")) == [0]
    assert ids(search_capability_directory(directory, "root")) == [0]
