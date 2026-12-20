import itertools

import pytest

from subnet_upgrade_radar.capability_tag_normalizer import (
    CANONICAL_CAPABILITIES,
    CAPABILITY_ALIASES,
    CapabilityTagNormalization,
    normalizeCapabilityTags,
    normalize_capability_tags,
    slugify_tag,
)


def test_canonical_tags_pass_through_sorted():
    result = normalizeCapabilityTags(["training", "inference", "storage"])
    assert result == CapabilityTagNormalization(
        tags=("inference", "storage", "training"),
    )


def test_free_form_spellings_are_slugified_and_aliased():
    result = normalizeCapabilityTags(
        [" LLM Inference ", "Text_Gen", "Data-Scraping", "Fine Tuning!", "TTS"]
    )
    assert result.tags == (
        "data-scraping",
        "inference",
        "text-generation",
        "text-to-speech",
        "training",
    )
    assert result.unrecognized == ()
    assert result.aliases == (
        ("fine-tuning", "training"),
        ("llm-inference", "inference"),
        ("text-gen", "text-generation"),
        ("tts", "text-to-speech"),
    )


def test_duplicates_collapse_across_canonical_and_alias_forms():
    result = normalizeCapabilityTags(
        ["inference", "INFERENCE", "serving", "model inference", "serving"]
    )
    assert result.tags == ("inference",)
    assert result.aliases == (
        ("model-inference", "inference"),
        ("serving", "inference"),
    )


def test_unknown_tags_are_reported_not_mapped():
    result = normalizeCapabilityTags(["Quantum Oracle", "inference", "quantum_oracle", "zk"])
    assert result.tags == ("inference",)
    assert result.unrecognized == ("quantum-oracle", "zk")
    assert result.aliases == ()


def test_blank_tags_are_ignored():
    result = normalizeCapabilityTags(["", "   ", "--", "__", "storage"])
    assert result == CapabilityTagNormalization(tags=("storage",))


def test_empty_input_yields_empty_result():
    assert normalizeCapabilityTags([]) == CapabilityTagNormalization()
    assert normalizeCapabilityTags(iter(())) == CapabilityTagNormalization()


def test_accepts_any_iterable_including_generators_and_sets():
    tags = ["agent", "gpu", "embeddings"]
    expected = normalizeCapabilityTags(tags)
    assert normalizeCapabilityTags(tag for tag in tags) == expected
    assert normalizeCapabilityTags(tuple(tags)) == expected
    assert normalizeCapabilityTags(set(tags)) == expected
    assert expected.tags == ("agents", "compute", "embeddings")


def test_result_is_independent_of_input_order():
    tags = ["Video", "asr", "translation", "mystery", "codegen"]
    results = {normalizeCapabilityTags(list(order)) for order in itertools.permutations(tags)}
    assert len(results) == 1


def test_to_dict_is_json_friendly():
    result = normalizeCapabilityTags(["txt2img", "weird tag"])
    assert result.to_dict() == {
        "tags": ["image-generation"],
        "unrecognized": ["weird-tag"],
        "aliases": [["txt2img", "image-generation"]],
    }


def test_result_is_frozen():
    result = normalizeCapabilityTags(["storage"])
    with pytest.raises(AttributeError):
        result.tags = ()


def test_snake_case_name_is_same_function():
    assert normalize_capability_tags is normalizeCapabilityTags


@pytest.mark.parametrize(
    ("raw", "slug"),
    [
        ("Inference", "inference"),
        ("  text   to  image ", "text-to-image"),
        ("Speech__Recognition", "speech-recognition"),
        ("-gpu-", "gpu"),
        ("Model/Training", "model-training"),
        ("café", "caf"),
        ("", ""),
    ],
)
def test_slugify_tag(raw, slug):
    assert slugify_tag(raw) == slug


def test_alias_table_targets_canonical_taxonomy_without_shadowing():
    assert set(CAPABILITY_ALIASES.values()) <= CANONICAL_CAPABILITIES
    assert not set(CAPABILITY_ALIASES) & CANONICAL_CAPABILITIES
    for name in list(CAPABILITY_ALIASES) + sorted(CANONICAL_CAPABILITIES):
        assert slugify_tag(name) == name


@pytest.mark.parametrize("tags", ["inference", b"inference", {"inference": 1}, None, 42])
def test_rejects_non_iterable_or_string_container(tags):
    with pytest.raises(TypeError):
        normalizeCapabilityTags(tags)


@pytest.mark.parametrize("bad", [None, 3, b"storage", ("storage",)])
def test_rejects_non_string_tags(bad):
    with pytest.raises(TypeError, match="capability tag must be a string"):
        normalizeCapabilityTags(["storage", bad])
