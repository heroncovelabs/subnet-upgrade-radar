"""Deterministic unit tests for the static badge metadata generator."""

import json
import random
from types import SimpleNamespace

import pytest

from subnet_upgrade_radar import static_badge_metadata_generator as mod
from subnet_upgrade_radar.static_badge_metadata_generator import (
    ALT_SEPARATOR,
    CAPABILITIES_WORD,
    CAPABILITY_COUNT,
    CAPABILITY_ORDER,
    COLOR_EMPTY,
    COLOR_PARTIAL,
    COLOR_READY,
    DEFAULT_LABEL_NAME,
    DEFAULT_NAME,
    MAX_NAME_LENGTH,
    MAX_NETUID,
    BadgeMetadata,
    CapabilitySummary,
    badge_alt_text,
    badge_color,
    badge_label,
    badge_message,
    badge_name,
    generateBadgeMetadata,
    generate_badge_metadata,
    slugify,
    to_json,
)

FULL_STACK = CAPABILITY_ORDER


def make_summary(**overrides):
    fields = {
        "netuid": 76,
        "name": "Ormas",
        "capabilities": ("agents", "inference"),
        "gaps": (),
    }
    fields.update(overrides)
    return CapabilitySummary(**fields)


def make_mapping(**overrides):
    fields = {
        "netuid": 76,
        "name": "Ormas",
        "capabilities": ["agents", "inference"],
        "gaps": [],
    }
    fields.update(overrides)
    return fields


@pytest.fixture
def badges():
    return [
        generate_badge_metadata(
            CapabilitySummary(
                netuid=19,
                name="ByteLeap",
                capabilities=("compute", "storage", "training"),
                gaps=("inference",),
            )
        ),
        generate_badge_metadata(
            CapabilitySummary(
                netuid=53,
                name="Engy",
                capabilities=FULL_STACK,
                gaps=(),
            )
        ),
        generate_badge_metadata(CapabilitySummary(netuid=0, name="", capabilities=(), gaps=())),
    ]


# --- constants and exports ----------------------------------------------------


def test_capability_stack_is_the_canonical_eight_layers():
    assert CAPABILITY_ORDER == (
        "compute",
        "storage",
        "data",
        "training",
        "inference",
        "agents",
        "applications",
        "distribution",
    )
    assert CAPABILITY_COUNT == 8 == len(CAPABILITY_ORDER)
    assert CAPABILITIES_WORD == "capabilities"
    assert (COLOR_READY, COLOR_PARTIAL, COLOR_EMPTY) == ("green", "yellow", "lightgrey")


def test_all_public_names_are_exported():
    for name in mod.__all__:
        assert hasattr(mod, name), name
    assert "generateBadgeMetadata" in mod.__all__
    assert "generate_badge_metadata" in mod.__all__
    assert "BadgeMetadata" in mod.__all__
    assert "to_json" in mod.__all__


# --- slugify ------------------------------------------------------------------


def test_slugify_lowercases_and_collapses_runs_of_unsafe_characters():
    assert slugify("Ormas capabilities") == "ormas-capabilities"
    assert slugify("  Hello,   World!!  ") == "hello-world"
    assert slugify("A_B/C.D") == "a-b-c-d"
    assert slugify("Multiple---hyphens") == "multiple-hyphens"
    assert slugify("Ormas  Capabilities 76") == "ormas-capabilities-76"


def test_slugify_drops_non_ascii_and_returns_empty_when_nothing_remains():
    assert slugify("Café capabilities") == "caf-capabilities"
    assert slugify("日本語") == ""
    assert slugify("!!!") == ""
    assert slugify("") == ""
    assert slugify("   ") == ""


def test_slugify_caps_length_at_max_name_length():
    long_text = "word " * 40
    slug = slugify(long_text)
    assert len(slug) <= MAX_NAME_LENGTH
    assert slug == slug.strip("-")
    assert not slug.endswith("-")
    assert slug.startswith("word-word")
    # A cut that would land on a hyphen trims the hyphen rather than leaving it.
    exact_fit = slugify("a" * MAX_NAME_LENGTH + " b")
    assert exact_fit == "a" * MAX_NAME_LENGTH


def test_slugify_output_is_always_url_safe_and_idempotent():
    samples = ["Ormas", "  a  b  ", "x.y.z", "100% ready!", "MiXeD--CASE__42"]
    for sample in samples:
        slug = slugify(sample)
        assert slug == slugify(slug)
        assert all(ch in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in slug)
        assert "--" not in slug


@pytest.mark.parametrize("value", [None, 5, ["a"], b"bytes"])
def test_slugify_rejects_non_strings(value):
    with pytest.raises(ValueError):
        slugify(value)


# --- CapabilitySummary --------------------------------------------------------


def test_summary_normalises_capabilities_and_gaps():
    summary = CapabilitySummary(
        netuid=7,
        name="  Hello\tWorld  ",
        capabilities=["  Compute ", "agents", "AGENTS", "data\nlayer", " data   layer "],
        gaps=["Storage", " storage "],
    )
    assert summary.netuid == 7
    assert summary.subnet_id == 7
    assert summary.name == "Hello World"
    assert summary.capabilities == ("agents", "compute", "data layer")
    assert summary.gaps == ("storage",)


def test_summary_accepts_any_iterable_and_defaults():
    summary = CapabilitySummary(1, "Name")
    assert summary.capabilities == ()
    assert summary.gaps == ()
    assert summary.netuid == 1
    assert summary.name == "Name"


def test_summary_accepts_none_netuid_and_blank_name():
    summary = CapabilitySummary(None, "   ")
    assert summary.netuid is None
    assert summary.subnet_id is None
    assert summary.name == ""


def test_summary_netuid_bounds():
    assert CapabilitySummary(0, "Root").netuid == 0
    assert CapabilitySummary(MAX_NETUID, "Max").netuid == MAX_NETUID
    for bad in (-1, MAX_NETUID + 1, True, False, 1.0, "7"):
        with pytest.raises(ValueError):
            CapabilitySummary(bad, "Bad")


def test_summary_rejects_non_string_name():
    for bad in (5, b"bytes", ["x"]):
        with pytest.raises(ValueError):
            CapabilitySummary(1, bad)
    assert CapabilitySummary(1, None).name == ""


def test_summary_rejects_string_or_non_iterable_capabilities():
    for bad in ("agents", b"agents", 5):
        with pytest.raises(ValueError):
            CapabilitySummary(1, "X", capabilities=bad)
    for bad in ("storage", b"storage", 5):
        with pytest.raises(ValueError):
            CapabilitySummary(1, "X", gaps=bad)
    # A mapping is an iterable of its keys, which are then validated as strings.
    assert CapabilitySummary(1, "X", capabilities={"agents": True}).capabilities == ("agents",)


def test_summary_rejects_non_string_or_blank_capability_items():
    for bad in (["agents", 1], [None], [b"agents"], ["agents", ""], ["   "]):
        with pytest.raises(ValueError):
            CapabilitySummary(1, "X", capabilities=bad)
    for bad in (["storage", 1], [None], ["storage", "  "]):
        with pytest.raises(ValueError):
            CapabilitySummary(1, "X", gaps=bad)


def test_summary_deduplicates_gaps_and_sorts_independently_of_input_order():
    first = CapabilitySummary(9, "X", capabilities=["b", "a", "B"], gaps=["y", "x", "Y"])
    second = CapabilitySummary(9, "X", capabilities=iter(["A", "B", "a"]), gaps=("X", "y"))
    assert first == second
    assert first.capabilities == ("a", "b")
    assert first.gaps == ("x", "y")


def test_summary_from_mapping_full_and_minimal():
    full = CapabilitySummary.from_mapping(
        {"netuid": 8, "name": "Data", "capabilities": ["data", "Data"], "gaps": ["training"]}
    )
    assert full == CapabilitySummary(8, "Data", ("data",), ("training",))
    minimal = CapabilitySummary.from_mapping({"name": "Unnamed"})
    assert minimal == CapabilitySummary(None, "Unnamed", (), ())


def test_summary_from_mapping_accepts_netuid_aliases():
    for alias in ("subnet_id", "subnet"):
        summary = CapabilitySummary.from_mapping({"name": "X", alias: 12})
        assert summary.netuid == 12
    # An explicit netuid wins over an alias.
    summary = CapabilitySummary.from_mapping({"name": "X", "netuid": 1, "subnet_id": 2})
    assert summary.netuid == 1
    # Alias order is deterministic when netuid is absent.
    summary = CapabilitySummary.from_mapping({"name": "X", "subnet_id": 3, "subnet": 4})
    assert summary.netuid == 3


def test_summary_from_mapping_accepts_empty_name_and_none_netuid():
    summary = CapabilitySummary.from_mapping({"name": "", "netuid": None})
    assert summary.name == ""
    assert summary.netuid is None


@pytest.mark.parametrize("data", [{}, {"netuid": 5}, {"netuid": 5, "capabilities": ["data"]}])
def test_summary_from_mapping_requires_name(data):
    with pytest.raises(ValueError, match="name"):
        CapabilitySummary.from_mapping(data)


@pytest.mark.parametrize("data", [{"name": "X", "extra": 1}, {"name": "X", "Netuid": 1}])
def test_summary_from_mapping_rejects_unknown_keys(data):
    with pytest.raises(ValueError, match="unknown"):
        CapabilitySummary.from_mapping(data)


@pytest.mark.parametrize("data", [None, ["name"], "name", 5, [("name", "X")]])
def test_summary_from_mapping_rejects_non_mappings(data):
    with pytest.raises(ValueError):
        CapabilitySummary.from_mapping(data)


def test_summary_to_dict_is_sorted_and_json_serialisable():
    summary = make_summary(capabilities=["agents", "compute"], gaps=["storage"])
    payload = summary.to_dict()
    assert payload == {
        "capabilities": ["agents", "compute"],
        "gaps": ["storage"],
        "name": "Ormas",
        "netuid": 76,
    }
    assert list(payload) == sorted(payload)
    assert json.loads(json.dumps(payload)) == payload
    assert CapabilitySummary.from_mapping(payload) == summary


# --- BadgeMetadata ------------------------------------------------------------


def test_badge_metadata_is_frozen_and_compares_by_value():
    a = BadgeMetadata("L", "M", "green", "L: M", "l")
    b = BadgeMetadata("L", "M", "green", "L: M", "l")
    assert a == b
    assert hash(a) == hash(b)
    with pytest.raises(Exception):
        a.label = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": ""},
        {"label": "   "},
        {"message": ""},
        {"color": ""},
        {"alt": ""},
        {"name": ""},
        {"name": "Uppercase"},
        {"name": "has space"},
        {"name": "slash/name"},
        {"name": "under_score"},
        {"name": "dash--dash"},
        {"name": "-leading"},
        {"name": "trailing-"},
        {"label": "two\nlines"},
        {"message": "tab\there"},
        {"alt": "bell\x07"},
        {"color": "red\x00tide"},
    ],
)
def test_badge_metadata_rejects_invalid_fields(kwargs):
    fields = {"label": "L", "message": "M", "color": "green", "alt": "L: M", "name": "l-m"}
    fields.update(kwargs)
    with pytest.raises(ValueError):
        BadgeMetadata(**fields)


@pytest.mark.parametrize("field_name", ["label", "message", "color", "alt", "name"])
def test_badge_metadata_rejects_non_string_fields(field_name):
    fields = {"label": "L", "message": "M", "color": "green", "alt": "L: M", "name": "l-m"}
    fields[field_name] = 5
    with pytest.raises(ValueError):
        BadgeMetadata(**fields)


def test_badge_metadata_accepts_url_safe_names():
    for name in ("a", "0", "subnet-capabilities", "ormas-capabilities-76", "x-0-65535"):
        assert BadgeMetadata("L", "M", "green", "L: M", name).name == name


def test_badge_metadata_to_dict_and_from_mapping_round_trip():
    badge = BadgeMetadata("Ormas capabilities", "2/8 ready", "yellow", "Ormas capabilities: 2/8 ready", "ormas-capabilities-76")
    payload = badge.to_dict()
    assert payload == {
        "alt": "Ormas capabilities: 2/8 ready",
        "color": "yellow",
        "label": "Ormas capabilities",
        "message": "2/8 ready",
        "name": "ormas-capabilities-76",
    }
    assert list(payload) == sorted(payload)
    assert BadgeMetadata.from_mapping(payload) == badge


def test_badge_metadata_from_mapping_rejects_missing_unknown_and_non_mapping():
    payload = {
        "label": "L",
        "message": "M",
        "color": "green",
        "alt": "L: M",
        "name": "l-m",
    }
    for key in payload:
        partial = {k: v for k, v in payload.items() if k != key}
        with pytest.raises(ValueError, match="missing"):
            BadgeMetadata.from_mapping(partial)
    with pytest.raises(ValueError, match="unknown"):
        BadgeMetadata.from_mapping({**payload, "extra": 1})
    for bad in (None, "badge", 5, [("label", "L")]):
        with pytest.raises(ValueError):
            BadgeMetadata.from_mapping(bad)


# --- badge helpers ------------------------------------------------------------


def test_badge_label_uses_name_or_default_and_flattens_whitespace():
    assert badge_label(make_summary(name="Ormas")) == "Ormas capabilities"
    assert badge_label(make_summary(name="  Ormas   Labs  ")) == "Ormas Labs capabilities"
    assert badge_label(make_summary(name="Line\tOne\nTwo")) == "Line One Two capabilities"
    assert badge_label(make_summary(name="")) == f"{DEFAULT_LABEL_NAME} {CAPABILITIES_WORD}"
    assert badge_label(make_summary(name="   ")) == "Subnet capabilities"


def test_badge_message_reports_ready_layers_against_stack_size():
    assert badge_message(make_summary(capabilities=("agents", "inference"))) == "2 capabilities"
    assert badge_message(make_summary(capabilities=())) == "0 capabilities"
    summary = make_summary(capabilities=FULL_STACK)
    assert badge_message(summary) == f"{CAPABILITY_COUNT} capabilities"


def test_badge_message_counts_only_offered_capabilities_without_gap():
    summary = make_summary(
        capabilities=("compute", "storage", "training", "inference"),
        gaps=("storage", "inference"),
    )
    assert badge_message(summary) == f"2/{CAPABILITY_COUNT} ready"


def test_badge_message_ignores_gaps_that_are_not_offered():
    summary = make_summary(capabilities=("compute",), gaps=("storage",))
    assert badge_message(summary) == f"1/{CAPABILITY_COUNT} ready"
    assert badge_color(summary) == COLOR_PARTIAL


def test_badge_message_counts_offered_layers_once_per_capability():
    summary = make_summary(capabilities=["compute", "Compute", " compute ", "storage"], gaps=())
    assert badge_message(summary) == "2 capabilities"


def test_badge_message_clamps_ready_layers_to_stack_size():
    many = tuple(f"layer-{i}" for i in range(CAPABILITY_COUNT + 5))
    assert badge_message(make_summary(capabilities=many)) == f"{CAPABILITY_COUNT} capabilities"
    assert badge_color(make_summary(capabilities=many)) == COLOR_READY
    assert badge_message(make_summary(capabilities=many, gaps=("layer-0",))) == f"{CAPABILITY_COUNT}/{CAPABILITY_COUNT} ready"
    assert badge_color(make_summary(capabilities=many, gaps=("layer-0",))) == COLOR_READY


def test_badge_color_thresholds():
    assert badge_color(make_summary(capabilities=())) == COLOR_EMPTY
    assert badge_color(make_summary(capabilities=("compute",), gaps=("compute",))) == COLOR_EMPTY
    assert badge_color(make_summary(capabilities=("compute",))) == COLOR_PARTIAL
    assert badge_color(make_summary(capabilities=("compute",), gaps=("storage",))) == COLOR_PARTIAL
    assert badge_color(make_summary(capabilities=("compute", "storage"))) == COLOR_PARTIAL
    assert badge_color(make_summary(capabilities=FULL_STACK)) == COLOR_READY
    # Every offered layer blocked by a gap is empty even when gaps are recorded.
    summary = make_summary(capabilities=("a", "b"), gaps=("a", "b"))
    assert badge_color(summary) == COLOR_EMPTY
    assert badge_message(summary) == f"0/{CAPABILITY_COUNT} ready"


def test_badge_color_full_ready_stack_with_stale_gap_stays_ready():
    summary = make_summary(capabilities=CAPABILITY_ORDER, gaps=("something-else",))
    assert badge_color(summary) == COLOR_READY
    assert badge_message(summary) == f"{CAPABILITY_COUNT}/{CAPABILITY_COUNT} ready"


def test_badge_alt_text_joins_label_and_message():
    assert badge_alt_text("Ormas capabilities", "2/8 ready") == "Ormas capabilities: 2/8 ready"
    assert ALT_SEPARATOR == ": "
    for bad in ((None, "M"), ("L", None), (1, "M"), ("L", 2)):
        with pytest.raises(ValueError):
            badge_alt_text(*bad)


def test_badge_name_is_url_safe_and_suffixed_with_netuid():
    assert badge_name(make_summary()) == "ormas-capabilities-76"
    assert badge_name(make_summary(netuid=0, name="Root")) == "root-capabilities-0"
    assert badge_name(make_summary(netuid=None, name="Ormas")) == "ormas-capabilities"
    assert badge_name(make_summary(netuid=MAX_NETUID, name="Max")) == f"max-capabilities-{MAX_NETUID}"


def test_badge_name_falls_back_when_nothing_url_safe_remains():
    assert badge_name(make_summary(name="", netuid=None)) == DEFAULT_NAME
    assert badge_name(make_summary(name="!!!", netuid=None)) == DEFAULT_NAME
    assert badge_name(make_summary(name="日本語", netuid=None)) == DEFAULT_NAME
    # With a netuid the fallback is still suffixed.
    assert badge_name(make_summary(name="日本語", netuid=7)) == f"{DEFAULT_NAME}-7"


def test_badge_name_is_capped_and_hyphen_clean():
    name = "Supercalifragilisticexpialidocious Subnet Capabilities Extra Words"
    badge_named = badge_name(make_summary(name=name, netuid=None))
    assert len(badge_named) <= MAX_NAME_LENGTH
    assert "--" not in badge_named
    assert badge_named == badge_named.strip("-")
    assert badge_named.endswith("-capabilities")
    # The netuid suffix is appended after the capped slug.
    with_netuid = badge_name(make_summary(name=name, netuid=12))
    assert with_netuid == f"{badge_named}-12"
    assert len(with_netuid) <= MAX_NAME_LENGTH + len("-12")


def test_badge_name_keeps_numeric_names_distinct_by_netuid():
    assert badge_name(make_summary(name="42", netuid=1)) == "42-capabilities-1"
    assert badge_name(make_summary(name="42", netuid=2)) == "42-capabilities-2"


# --- generate_badge_metadata --------------------------------------------------


def test_generate_full_happy_path():
    summary = CapabilitySummary(
        netuid=76,
        name="Ormas",
        capabilities=("agents", "inference"),
        gaps=("compute",),
    )
    badge = generate_badge_metadata(summary)
    assert badge == BadgeMetadata(
        label="Ormas capabilities",
        message="2/8 ready",
        color="yellow",
        alt="Ormas capabilities: 2/8 ready",
        name="ormas-capabilities-76",
    )


def test_generate_without_gaps_reports_capability_count():
    badge = generate_badge_metadata(make_summary(capabilities=("compute", "storage")))
    assert badge == BadgeMetadata(
        label="Ormas capabilities",
        message="2 capabilities",
        color="yellow",
        alt="Ormas capabilities: 2 capabilities",
        name="ormas-capabilities-76",
    )


def test_generate_full_stack_is_green():
    badge = generate_badge_metadata(make_summary(capabilities=FULL_STACK))
    assert badge.color == COLOR_READY
    assert badge.message == "8 capabilities"
    assert badge.alt == "Ormas capabilities: 8 capabilities"
    assert badge.name == "ormas-capabilities-76"


def test_generate_empty_summary_is_lightgrey():
    badge = generate_badge_metadata(CapabilitySummary(None, ""))
    assert badge == BadgeMetadata(
        label="Subnet capabilities",
        message="0 capabilities",
        color="lightgrey",
        alt="Subnet capabilities: 0 capabilities",
        name="subnet-capabilities",
    )


def test_generate_accepts_mapping_alias_and_attribute_inputs():
    expected = generate_badge_metadata(make_summary())
    assert generate_badge_metadata(make_mapping()) == expected
    assert generate_badge_metadata(
        {"subnet_id": 76, "name": " Ormas ", "capabilities": ["inference", "agents"], "gaps": []}
    ) == expected
    assert generate_badge_metadata(
        {"subnet": 76, "name": "Ormas", "capabilities": ("agents", "inference")}
    ) == expected
    assert generate_badge_metadata(
        SimpleNamespace(netuid=76, name="Ormas", capabilities=["agents", "inference"], gaps=())
    ) == expected


def test_generate_accepts_attribute_objects_without_optional_fields():
    obj = SimpleNamespace(netuid=None, name="Attr")
    badge = generate_badge_metadata(obj)
    assert badge.label == "Attr capabilities"
    assert badge.name == "attr-capabilities"


def test_generate_camel_case_alias_matches_snake_case():
    summary = make_summary(gaps=("storage",))
    assert generateBadgeMetadata(summary) == generate_badge_metadata(summary)
    assert generateBadgeMetadata(make_mapping(gaps=["storage"])) == generate_badge_metadata(
        make_mapping(gaps=["storage"])
    )


def test_generate_is_independent_of_capability_and_gap_ordering():
    a = make_summary(
        capabilities=["compute", "storage", "training"],
        gaps=["training", "inference"],
    )
    b = make_summary(
        capabilities=["training", "COMPUTE", " storage "],
        gaps=["INFERENCE", " training "],
    )
    assert generate_badge_metadata(a) == generate_badge_metadata(b)


def test_capability_ids_are_case_insensitive_for_gap_matching():
    summary = make_summary(capabilities=["Compute", "Storage"], gaps=["compute"])
    assert badge_message(summary) == f"1/{CAPABILITY_COUNT} ready"
    assert badge_color(summary) == COLOR_PARTIAL


def test_generate_for_every_subset_size_matches_thresholds():
    for size in range(CAPABILITY_COUNT + 1):
        capabilities = CAPABILITY_ORDER[:size]
        badge = generate_badge_metadata(make_summary(capabilities=capabilities))
        expected_color = COLOR_EMPTY if size == 0 else (COLOR_READY if size == CAPABILITY_COUNT else COLOR_PARTIAL)
        assert badge.color == expected_color
        assert badge.message == f"{size} capabilities"
        assert badge.alt == f"{badge.label}{ALT_SEPARATOR}{badge.message}"


def test_generate_agrees_with_individual_helpers():
    for summary in (
        make_summary(),
        make_summary(capabilities=(), gaps=()),
        make_summary(capabilities=FULL_STACK),
        make_summary(capabilities=("compute", "agents"), gaps=("agents", "storage")),
        CapabilitySummary(None, "  "),
    ):
        badge = generate_badge_metadata(summary)
        assert badge.label == badge_label(summary)
        assert badge.message == badge_message(summary)
        assert badge.color == badge_color(summary)
        assert badge.alt == badge_alt_text(badge.label, badge.message)
        assert badge.name == badge_name(summary)


def test_generate_strips_control_characters_from_name():
    badge = generate_badge_metadata(make_summary(name="Or\x00mas\x1b Labs", netuid=3))
    assert badge.label == "Or mas Labs capabilities"
    assert badge.name == "or-mas-labs-capabilities-3"
    assert badge.label.isprintable()
    assert badge.name == badge_name(make_summary(name="Or\x00mas\x1b Labs", netuid=3))


def test_generate_output_is_always_url_safe():
    names = ["Ormas", "", "  ", "!!!", "日本語", "A/B..C", "UPPER lower 123", "tab\tname"]
    for name in names:
        badge = generate_badge_metadata(make_summary(name=name, netuid=5))
        assert badge.name.replace("-", "").isalnum()
        assert badge.name == badge.name.lower()
        assert "--" not in badge.name
        assert badge.name == badge_name(make_summary(name=name, netuid=5))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        5,
        "Ormas",
        ["name"],
        b"Ormas",
    ],
)
def test_generate_rejects_unsupported_summary_types(bad):
    with pytest.raises(ValueError):
        generate_badge_metadata(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"netuid": 5},
        {"name": "X", "extra": 1},
        {"name": "X", "netuid": -1},
        {"name": "X", "netuid": MAX_NETUID + 1},
        {"name": "X", "netuid": True},
        {"name": "X", "capabilities": "agents"},
        {"name": "X", "gaps": "storage"},
        {"name": 5},
        {"name": "X", "capabilities": [1]},
    ],
)
def test_generate_rejects_malformed_mappings(bad):
    with pytest.raises(ValueError):
        generate_badge_metadata(bad)


def test_generate_rejects_attribute_objects_with_unknown_fields():
    obj = SimpleNamespace(netuid=1, name="X", capabilities=(), gaps=(), typo=1)
    with pytest.raises(ValueError, match="unknown"):
        generate_badge_metadata(obj)
    with pytest.raises(ValueError, match="name"):
        generate_badge_metadata(SimpleNamespace(netuid=1))


def test_generate_does_not_mutate_mapping_inputs():
    capabilities = ["agents", "compute"]
    gaps = ["storage"]
    mapping = {"netuid": 1, "name": "X", "capabilities": capabilities, "gaps": gaps}
    generate_badge_metadata(mapping)
    assert capabilities == ["agents", "compute"]
    assert gaps == ["storage"]
    assert mapping == {"netuid": 1, "name": "X", "capabilities": ["agents", "compute"], "gaps": ["storage"]}


# --- to_json ------------------------------------------------------------------


def test_to_json_is_sorted_key_newline_terminated_and_round_trips(badges):
    for badge in badges:
        text = to_json(badge)
        assert text.endswith("\n")
        payload = json.loads(text)
        assert list(payload) == ["alt", "color", "label", "message", "name"]
        assert payload == badge.to_dict()
        assert BadgeMetadata.from_mapping(payload) == badge
        assert text == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_to_json_output_is_byte_identical_across_calls(badges):
    for badge in badges:
        assert to_json(badge) == to_json(badge)
        assert to_json(badge) == to_json(dict(badge.to_dict()))
        assert to_json(badge) == to_json(BadgeMetadata.from_mapping(badge.to_dict()))


def test_to_json_expected_document():
    badge = generate_badge_metadata(
        CapabilitySummary(netuid=76, name="Ormas", capabilities=("agents",), gaps=())
    )
    assert to_json(badge) == (
        "{\n"
        '  "alt": "Ormas capabilities: 1 capabilities",\n'
        '  "color": "yellow",\n'
        '  "label": "Ormas capabilities",\n'
        '  "message": "1 capabilities",\n'
        '  "name": "ormas-capabilities-76"\n'
        "}\n"
    )


def test_to_json_serialises_mappings_with_sorted_keys():
    badge = generate_badge_metadata(make_summary())
    payload = dict(reversed(list(badge.to_dict().items())))
    assert to_json(payload) == to_json(badge)
    nested = {"b": {"z": 1, "a": 2}, "a": [3, 2, 1]}
    assert to_json(nested) == '{\n  "a": [\n    3,\n    2,\n    1\n  ],\n  "b": {\n    "a": 2,\n    "z": 1\n  }\n}\n'


def test_to_json_preserves_non_ascii_label_in_unicode_text():
    badge = generate_badge_metadata(make_summary(name="Café", netuid=None))
    text = to_json(badge)
    assert '"label": "Café capabilities"' in text
    assert json.loads(text)["label"] == "Café capabilities"


@pytest.mark.parametrize("bad", [None, 5, "badge", ["label"]])
def test_to_json_rejects_unsupported_types(bad):
    with pytest.raises(ValueError):
        to_json(bad)


def test_to_json_rejects_non_serialisable_mappings():
    with pytest.raises(ValueError):
        to_json({"label": object()})


# --- determinism --------------------------------------------------------------


def test_generation_and_serialisation_are_order_independent():
    rng = random.Random(20261219)
    base_caps = ["compute", "Storage", "training", "inference", "agents"]
    base_gaps = ["storage", "INFERENCE"]
    reference = generate_badge_metadata(make_summary(capabilities=base_caps, gaps=base_gaps))
    reference_json = to_json(reference)
    for _ in range(25):
        caps = rng.sample(base_caps, len(base_caps))
        gaps = rng.sample(base_gaps, len(base_gaps))
        summary = make_summary(capabilities=caps, gaps=gaps)
        badge = generate_badge_metadata(summary)
        assert badge == reference
        assert to_json(badge) == reference_json
        # A mapping built from the same data yields the identical badge too.
        assert generate_badge_metadata(summary.to_dict()) == reference


def test_generation_never_reads_the_clock_or_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBNET_UPGRADE_RADAR_BADGE_NAME", "from-env")
    monkeypatch.chdir(tmp_path)
    badge = generate_badge_metadata(CapabilitySummary(76, "Ormas", ("agents",), ()))
    assert badge.name == "ormas-capabilities-76"
    assert list(tmp_path.iterdir()) == []
