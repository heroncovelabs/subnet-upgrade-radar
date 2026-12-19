import json

import pytest

from subnet_upgrade_radar.capability_map.static_site_search_index import (
    FIELD_WEIGHTS,
    INDEX_VERSION,
    build_search_index,
    search_index,
)


def _entries():
    return [
        {
            "id": "sn18-text",
            "name": "Text generation",
            "netuid": 18,
            "layer": "Inference",
            "tier": "observed",
            "tags": ["text-generation", "LLM"],
            "summary": "Serves completions through the standard synapse.",
        },
        {
            "id": "sn9-pretrain",
            "name": "Pretraining",
            "netuid": 9,
            "layer": "training",
            "tier": "documented",
            "tags": ["pretraining"],
            "summary": "Incentivised pretraining of text models.",
        },
        {
            "id": "sn21-storage",
            "name": "Object storage",
            "netuid": 21,
            "layer": "storage",
            "tier": "reported",
            "tags": ["object-storage"],
        },
        {"id": "offchain-sdk", "name": "Agent SDK", "layer": "agents", "tags": ["sdk"]},
    ]


def _ids(hits):
    return [hit["id"] for hit in hits]


@pytest.fixture
def index():
    return build_search_index(_entries())


def test_payload_shape_and_json_round_trip(index):
    assert index["version"] == INDEX_VERSION
    assert index["field_weights"] == FIELD_WEIGHTS
    assert [doc["id"] for doc in index["documents"]] == [
        "offchain-sdk",
        "sn18-text",
        "sn21-storage",
        "sn9-pretrain",
    ]
    assert list(index["terms"]) == sorted(index["terms"])
    assert json.loads(json.dumps(index)) == index


def test_documents_are_normalised(index):
    doc = index["documents"][1]
    assert doc == {
        "id": "sn18-text",
        "name": "Text generation",
        "netuid": 18,
        "layer": "inference",
        "tier": "observed",
        "tags": ["llm", "text-generation"],
        "summary": "Serves completions through the standard synapse.",
    }
    sdk = index["documents"][0]
    assert sdk["netuid"] is None and sdk["tier"] == "" and sdk["summary"] == ""


def test_postings_carry_summed_field_weights(index):
    assert index["terms"]["sn:18"] == [[1, FIELD_WEIGHTS["netuid"]]]
    assert index["terms"]["layer:inference"] == [[1, FIELD_WEIGHTS["layer"]]]
    assert index["terms"]["tier:observed"] == [[1, FIELD_WEIGHTS["tier"]]]
    assert index["terms"]["tag:text-generation"] == [[1, FIELD_WEIGHTS["tags"]]]
    # "text" is a tag token, a name token and a summary token across documents.
    assert index["terms"]["text"] == [
        [1, FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["name"]],
        [3, FIELD_WEIGHTS["summary"]],
    ]


def test_build_is_independent_of_input_order():
    forward = build_search_index(_entries())
    backward = build_search_index(list(reversed(_entries())))
    assert json.dumps(forward, sort_keys=True) == json.dumps(backward, sort_keys=True)
    assert json.dumps(forward) == json.dumps(build_search_index(_entries()))


def test_empty_entries_build_empty_index():
    index = build_search_index([])
    assert index["documents"] == [] and index["terms"] == {}
    assert search_index(index, "anything") == []


def test_search_by_subnet_id(index):
    for query in ("sn:18", "netuid:18", "sn:SN18", "sn:018", "sn18", "18"):
        assert _ids(search_index(index, query)) == ["sn18-text"], query


def test_search_by_layer_tier_and_tag(index):
    assert _ids(search_index(index, "layer:Training")) == ["sn9-pretrain"]
    assert _ids(search_index(index, "tier:reported")) == ["sn21-storage"]
    assert _ids(search_index(index, "tag:object-storage")) == ["sn21-storage"]
    assert _ids(search_index(index, "tag:llm")) == ["sn18-text"]


def test_qualified_terms_require_exact_values(index):
    assert search_index(index, "layer:infer") == []
    assert search_index(index, "tag:text") == []


def test_ranking_prefers_heavier_fields_then_id(index):
    hits = search_index(index, "text")
    assert _ids(hits) == ["sn18-text", "sn9-pretrain"]
    assert [hit["score"] for hit in hits] == [
        2 * (FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["name"]),
        2 * FIELD_WEIGHTS["summary"],
    ]
    tied = build_search_index([{"id": "b", "name": "alpha"}, {"id": "a", "name": "alpha"}])
    assert _ids(search_index(tied, "alpha")) == ["a", "b"]


def test_terms_are_combined_with_and(index):
    assert _ids(search_index(index, "text layer:inference")) == ["sn18-text"]
    assert search_index(index, "text layer:storage") == []
    assert search_index(index, "storage unknownword") == []


def test_prefix_matching_scores_below_exact(index):
    hits = search_index(index, "pretrain")
    assert _ids(hits) == ["sn9-pretrain"]
    # Only "pretraining" is indexed, so this is a prefix match at plain weight.
    assert hits[0]["score"] == (FIELD_WEIGHTS["tags"] + FIELD_WEIGHTS["name"] + FIELD_WEIGHTS["summary"])
    prefix = search_index(index, "stor")
    assert _ids(prefix) == ["sn21-storage"]
    exact = search_index(index, "storage")
    assert prefix[0]["score"] < exact[0]["score"]
    # Single characters never prefix-match.
    assert search_index(index, "s") == []


def test_query_is_case_and_punctuation_insensitive(index):
    assert search_index(index, "Object-STORAGE!") == search_index(index, "object storage")
    assert search_index(index, "agent agent") == search_index(index, "agent")


def test_hits_are_copies_with_scores(index):
    hit = search_index(index, "sdk")[0]
    hit["name"] = "changed"
    assert index["documents"][0]["name"] == "Agent SDK"
    assert set(hit) == set(index["documents"][0]) | {"score"}


def test_limit(index):
    assert len(search_index(index, "te")) == 2
    assert _ids(search_index(index, "te", limit=1)) == ["sn18-text"]
    assert search_index(index, "text", limit=0) == []


def test_empty_and_unknown_queries(index):
    assert search_index(index, "") == []
    assert search_index(index, "   ") == []
    assert search_index(index, "!!!") == []
    assert search_index(index, "nonexistent") == []
    assert search_index(index, "sn:999") == []


def test_unknown_field_prefix_is_treated_as_text(index):
    assert _ids(search_index(index, "foo:sdk")) == []
    assert _ids(search_index(index, "agent:sdk")) == ["offchain-sdk"]


def test_search_works_on_json_round_tripped_index(index):
    loaded = json.loads(json.dumps(index))
    assert search_index(loaded, "layer:inference text") == search_index(index, "layer:inference text")


@pytest.mark.parametrize(
    "entries",
    [
        "not-a-list",
        {"id": "x"},
        None,
        ["not-a-mapping"],
        [{"name": "no id"}],
        [{"id": "   "}],
        [{"id": 5}],
        [{"id": "x", "netuid": -1}],
        [{"id": "x", "netuid": 65536}],
        [{"id": "x", "netuid": True}],
        [{"id": "x", "netuid": "18"}],
        [{"id": "x", "tags": "llm"}],
        [{"id": "x", "tags": [1]}],
        [{"id": "x", "layer": 3}],
        [{"id": "x"}, {"id": "x"}],
    ],
)
def test_invalid_entries_raise(entries):
    with pytest.raises(ValueError):
        build_search_index(entries)


def test_blank_tags_are_dropped_and_duplicates_merged():
    index = build_search_index([{"id": "x", "tags": ["LLM", " llm ", "", "  "]}])
    assert index["documents"][0]["tags"] == ["llm"]
    assert index["terms"]["tag:llm"] == [[0, FIELD_WEIGHTS["tags"]]]


@pytest.mark.parametrize("limit", [-1, 1.5, True, "3"])
def test_invalid_limit_raises(index, limit):
    with pytest.raises(ValueError):
        search_index(index, "text", limit=limit)


def test_invalid_index_or_query_raises(index):
    with pytest.raises(ValueError):
        search_index({"version": 99, "documents": [], "terms": {}}, "text")
    with pytest.raises(ValueError):
        search_index([], "text")
    with pytest.raises(ValueError):
        search_index(index, None)
