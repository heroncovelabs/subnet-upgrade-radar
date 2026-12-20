"""Deterministic unit tests for the static markdown directory generator."""

import random
import re
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from subnet_upgrade_radar.static_markdown_directory_generator import (
    CAPABILITY_PATH_PREFIX,
    DEFAULT_CAPABILITY_LAYER,
    DEFAULT_DOCUMENT_TITLE,
    DEFAULT_SUBNET_NAME,
    DEFAULT_TITLE,
    FALLBACK_SLUG_PREFIX,
    HASH_LENGTH,
    INDEX_PATH,
    LIST_PAGE_PATH,
    MAX_CAPABILITY_LENGTH,
    MAX_SLUG_LENGTH,
    NETUID_MAX,
    READINESS_BLOCKED,
    READINESS_EMPTY,
    READINESS_READY,
    SLUG_HASH_SEPARATOR,
    SUBNET_PATH_PREFIX,
    DirectoryEntry,
    capability_page_path,
    capability_slug,
    format_readiness,
    generateStaticMarkdownDirectory,
    generate_static_markdown_directory,
    readiness,
    render_latest_markdown,
    subnet_label,
    subnet_link,
)

_LINK = re.compile(r"\]\(([^)\n]*)\)")


# --- helpers -----------------------------------------------------------------


def make_entry(**overrides):
    fields = {
        "netuid": 18,
        "name": "Text generation",
        "capabilities": ("inference", "inference:streaming"),
        "summary": "Serves completions through the standard synapse.",
        "gaps": (),
    }
    fields.update(overrides)
    return DirectoryEntry(**fields)


def make_record(**overrides):
    record = {
        "netuid": 18,
        "name": "Text generation",
        "capabilities": ["inference", "inference:streaming"],
        "summary": "Serves completions through the standard synapse.",
        "gaps": [],
    }
    record.update(overrides)
    return record


def make_mapping(**overrides):
    """A mapping for an entry with no gaps and no summary, ready by the readiness rule."""
    record = {"netuid": 76, "name": "Ormas", "capabilities": ["agents", "agents:coding"]}
    record.update(overrides)
    return record


@pytest.fixture
def directory():
    return [
        make_entry(),
        DirectoryEntry(
            netuid=9,
            name="Pretraining",
            capabilities=("training", "inference"),
            summary="Incentivised pretraining of text models.",
            gaps=("training", "storage"),
        ),
        DirectoryEntry(
            netuid=21,
            name="Object storage",
            capabilities=("storage", "storage:retrieval"),
            summary="Durable storage for datasets and checkpoints.",
        ),
        DirectoryEntry(netuid=0, name="", capabilities=(), summary="", gaps=("compute",)),
        DirectoryEntry(
            netuid=53,
            name="Ormas Agents",
            capabilities=("agents:coding",),
            summary="Coding-agent job marketplace subnet.",
        ),
        DirectoryEntry(netuid=7, capabilities=("inference:streaming",)),
    ]


def link_targets(content):
    """Return the destination of every real Markdown link in ``content``.

    Code spans (protected by backticks) and backslash-escaped brackets (``\\]``,
    ``\\[``) cannot open a link, so they are masked before scanning.
    """
    masked = re.sub(r"`[^`\n]*`", lambda match: " " * len(match.group(0)), content)
    masked = re.sub(r"\\[\[\]()]", "  ", masked)
    return _LINK.findall(masked)


def resolve_link(page_path, target):
    """Resolve a relative link ``target`` found on ``page_path`` into a site path."""
    joined = PurePosixPath(page_path).parent / target
    parts = []
    for part in joined.parts:
        if part == "..":
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts)


def assert_links_resolve(files):
    for path, content in files.items():
        targets = link_targets(content)
        assert targets, f"{path} has no links"
        for target in targets:
            assert " " not in target and ")" not in target and "\n" not in target
            assert resolve_link(path, target) in files, (path, target)


def table_rows(index_text):
    """Split the body rows of Markdown tables in ``index_text`` into cells, honouring ``\\|``."""
    rows = []
    for line in index_text.splitlines():
        if not line.startswith("|"):
            continue
        cells, current, position = [], "", 1
        while position < len(line) - 1:
            character = line[position]
            if character == "\\" and line[position + 1] == "|":
                current += "\\|"
                position += 2
                continue
            if character == "|":
                cells.append(current.strip())
                current = ""
            else:
                current += character
            position += 1
        cells.append(current.strip())
        if cells[0] == "Subnet" or set(cells[0]) == {"-"}:
            continue  # header row or the | --- | divider
        rows.append(cells)
    return rows


# --- constants ---------------------------------------------------------------


def test_module_exports_and_constants():
    assert DEFAULT_TITLE == DEFAULT_DOCUMENT_TITLE
    assert INDEX_PATH == "index.md"
    assert LIST_PAGE_PATH == "latest.md"
    assert SUBNET_PATH_PREFIX == "subnets"
    assert CAPABILITY_PATH_PREFIX == "capabilities"
    assert DEFAULT_CAPABILITY_LAYER == "capability"
    assert DEFAULT_SUBNET_NAME == "Subnet {netuid}"
    assert NETUID_MAX == 65535
    assert (READINESS_READY, READINESS_BLOCKED, READINESS_EMPTY) == ("ready", "blocked", "empty")
    assert SLUG_HASH_SEPARATOR not in "abcdefghijklmnopqrstuvwxyz0123456789-"
    assert HASH_LENGTH == 4
    assert len(generateStaticMarkdownDirectory.__doc__) > 10


# --- DirectoryEntry ----------------------------------------------------------


def test_entry_defaults_and_normalisation():
    entry = DirectoryEntry(7, "  Hello   World ", ["LLM", " llm ", "x"], " one\nline ", ["B", "a"])
    assert entry.netuid == 7
    assert entry.subnet_id == 7 and entry.subnet == 7
    assert entry.name == "Hello World"
    assert entry.summary == "one line"
    assert entry.capabilities == ("llm", "x")
    assert entry.gaps == ("a", "b")
    assert entry.display_name == "Hello World"


def test_entry_accepts_empty_value_and_blank_name_falls_back():
    entry = DirectoryEntry(netuid=0)
    assert entry.name == "" and entry.capabilities == () and entry.summary == "" and entry.gaps == ()
    assert entry.display_name == "Subnet 0"
    assert DirectoryEntry(5, "  ").display_name == "Subnet 5"


def test_entry_capability_ids_keep_layer_prefix_and_split_whitespace():
    entry = DirectoryEntry(1, "X", [" Inference : Text-Gen ", "inference:streaming"])
    assert entry.capabilities == ("inference : text-gen", "inference:streaming")


def test_entry_accepts_any_iterable_and_none_for_name_and_summary():
    assert DirectoryEntry(1, None, iter(["a", "A", "b"]), None, iter(["g"])).capabilities == ("a", "b")
    assert DirectoryEntry(1, None).name == "" and DirectoryEntry(1, None).summary == ""
    assert DirectoryEntry(1, "A", {"b", "a"}).capabilities == ("a", "b")


def test_entry_is_frozen_and_hashable():
    entry = make_entry()
    with pytest.raises(Exception):
        entry.netuid = 19  # type: ignore[misc]
    assert hash(entry) == hash(make_entry())


def test_entry_from_mapping_and_to_dict_round_trip():
    data = make_record()
    entry = DirectoryEntry.from_mapping(data)
    assert entry == make_entry()
    assert entry.to_dict() == {
        "capabilities": ["inference", "inference:streaming"],
        "gaps": [],
        "name": "Text generation",
        "netuid": 18,
        "summary": "Serves completions through the standard synapse.",
    }
    assert list(entry.to_dict()) == sorted(entry.to_dict())
    assert DirectoryEntry.from_mapping(entry.to_dict()) == entry
    assert DirectoryEntry.from_mapping({"netuid": 3, "name": "N"}).capabilities == ()
    assert DirectoryEntry.from_mapping({"netuid": 3, "name": "N", "summary": None}).summary == ""


def test_entry_from_mapping_accepts_netuid_aliases_with_precedence():
    assert DirectoryEntry.from_mapping({"subnet_id": 5, "name": "A"}).netuid == 5
    assert DirectoryEntry.from_mapping({"subnet": 6, "name": "A"}).netuid == 6
    assert DirectoryEntry.from_mapping({"netuid": 1, "subnet_id": 9, "subnet": 99}).netuid == 1
    assert DirectoryEntry.from_mapping({"netuid": 0}).netuid == 0


@pytest.mark.parametrize("netuid", [True, False, -1, NETUID_MAX + 1, 1.0, "5", None])
def test_entry_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError, match="netuid"):
        DirectoryEntry(netuid)


@pytest.mark.parametrize("name", [5, ["A"], b"A"])
def test_entry_rejects_non_string_name(name):
    with pytest.raises(ValueError, match="name"):
        DirectoryEntry(1, name)


@pytest.mark.parametrize("summary", [5, ["A"], b"A"])
def test_entry_rejects_non_string_summary(summary):
    with pytest.raises(ValueError, match="summary"):
        DirectoryEntry(1, "A", (), summary)


@pytest.mark.parametrize(
    "data",
    [
        "not-a-mapping",
        [],
        {"name": "missing id"},
        {"netuid": None, "name": "X"},
        {"netuid": 1, "name": "N", "extra": True},
        {"netuid": True, "name": "N"},
        {"netuid": 1, "name": "N", "capabilities": "llm"},
        {"netuid": 1, "name": "N", "gaps": "storage"},
        {"netuid": 1, "name": 5},
        {"netuid": 1, "name": "N", "summary": 5},
        {"netuid": 1, "name": "N", "capabilities": [1]},
        {"netuid": 1, "name": "N", "gaps": [None]},
        {"netuid": 1, "name": "N", "capabilities": ["  "]},
    ],
)
def test_entry_rejects_malformed_mappings(data):
    with pytest.raises(ValueError):
        DirectoryEntry.from_mapping(data)


# --- readiness ---------------------------------------------------------------


def test_readiness_rule_table():
    assert DirectoryEntry(0, "", ()).readiness == READINESS_EMPTY
    assert DirectoryEntry(0, "", (), gaps=("compute",)).readiness == READINESS_EMPTY
    assert DirectoryEntry(0, "", ("compute",)).readiness == READINESS_READY
    assert DirectoryEntry(0, "", ("compute",), gaps=("storage",)).readiness == READINESS_READY
    assert DirectoryEntry(0, "", ("compute",), gaps=("compute",)).readiness == READINESS_BLOCKED
    assert DirectoryEntry(0, "", ("compute", "storage"), gaps=("storage",)).readiness == READINESS_BLOCKED
    assert readiness(DirectoryEntry(0, "", ("compute",))) == READINESS_READY


def test_blocked_capabilities_lists_only_blocked_ones_in_order():
    entry = DirectoryEntry(3, "X", ["b", "a", "c"], gaps=["c", "a", "unrelated"])
    assert entry.blocked_capabilities == ("a", "c")
    assert DirectoryEntry(3, "X").blocked_capabilities == ()


def test_format_readiness():
    assert format_readiness(READINESS_READY) == "Ready"
    assert format_readiness(READINESS_BLOCKED) == "Blocked"
    assert format_readiness(READINESS_EMPTY) == "No capabilities"
    for bad in ("great", "", None, 5):
        with pytest.raises(ValueError, match="readiness"):
            format_readiness(bad)
    with pytest.raises(ValueError, match="entry"):
        readiness("SN1")  # type: ignore[arg-type]


# --- slugs and paths -----------------------------------------------------------


def test_capability_slug_lowercases_collapses_punctuation_and_drops_layer():
    assert capability_slug("inference") == "inference"
    assert capability_slug("Inference: Text-Gen") == "text-gen"
    assert capability_slug("  agents :  coding  ") == "coding"
    assert capability_slug("a/b..c") == "a-b-c"
    assert capability_slug("a_b") == "a-b"
    assert capability_slug("a:b") == "b"
    assert capability_slug("a:b:v2") == "b-v2"


def test_capability_slug_fallback_for_labels_without_ascii_alphanumerics():
    slug = capability_slug("日本語")
    assert slug.startswith(f"{FALLBACK_SLUG_PREFIX}-")
    assert len(slug) == len(FALLBACK_SLUG_PREFIX) + 1 + HASH_LENGTH
    assert slug == capability_slug("日本語") == capability_slug("  日本語 ")
    assert slug != capability_slug("中文")
    punctuated = capability_slug("!!!")
    assert punctuated.startswith(f"{FALLBACK_SLUG_PREFIX}-") and punctuated != slug
    # The fallback hash is taken over the normalised id, so distinct ids differ.
    assert capability_slug("!!!") == punctuated
    assert capability_slug("???") != punctuated
    assert capability_slug("!!!") != capability_slug("--")
    with pytest.raises(ValueError):
        capability_slug("   ")


def test_capability_slug_of_long_ids_keeps_a_hash_suffix_and_stays_distinct():
    first = "a" * (MAX_CAPABILITY_LENGTH + 1)
    second = "a" * (MAX_CAPABILITY_LENGTH + 2)
    slug_first, slug_second = capability_slug(first), capability_slug(second)
    assert slug_first != slug_second
    assert SLUG_HASH_SEPARATOR in slug_first and SLUG_HASH_SEPARATOR in slug_second
    assert slug_first.split(SLUG_HASH_SEPARATOR)[0] == "a" * MAX_SLUG_LENGTH
    assert len(slug_first) == MAX_SLUG_LENGTH + 1 + HASH_LENGTH
    # Deterministic and independent of the slug, which only depends on the id.
    assert capability_slug(first) == capability_slug(f"  {first.upper()}  ")
    # A short id is never hashed, even if it is long enough to be capped.
    short = "b" * MAX_CAPABILITY_LENGTH
    assert capability_slug(short) == "b" * MAX_CAPABILITY_LENGTH
    assert SLUG_HASH_SEPARATOR not in capability_slug(short)


def test_capability_slug_of_punctuation_only_long_ids_is_stable():
    slug = capability_slug("-" * 100)
    assert slug.startswith(f"{FALLBACK_SLUG_PREFIX}-")
    assert capability_slug("-" * 100) == slug
    assert slug != capability_slug("/" * 100)  # distinct long ids keep distinct slugs


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_capability_slug_rejects_blank(value):
    with pytest.raises(ValueError, match="capability"):
        capability_slug(value)


@pytest.mark.parametrize("value", [None, 5, ["a"], b"a"])
def test_capability_slug_rejects_non_strings(value):
    with pytest.raises(ValueError, match="capability"):
        capability_slug(value)


def test_capability_slug_is_always_ascii_and_url_safe():
    for label in ("İstanbul", "Straße", "e\u0301", "日本:語", "🚀 rocket", "a~b", "a%20b", "A" * 80):
        slug = capability_slug(label)
        assert slug.isascii()
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*(?:~[0-9a-f]{4})?", slug), (label, slug)
        assert "--" not in slug and not slug.startswith("-") and not slug.endswith("-")


def test_capability_page_path_uses_layer_directory_or_default_layer():
    assert capability_page_path("inference:streaming") == "capabilities/inference/streaming.md"
    assert capability_page_path("Inference: Text-Gen") == "capabilities/inference/text-gen.md"
    assert capability_page_path("inference") == "capabilities/capability/inference.md"
    assert capability_page_path(":streaming") == f"capabilities/capability/{capability_slug(':streaming')}.md"
    assert capability_page_path("日本語") == f"capabilities/capability/{capability_slug('日本語')}.md"
    layer = "Layer_Name"
    slug = capability_slug(f"{layer}:x")
    assert capability_page_path(f"{layer}:x") == f"capabilities/layer-name/{slug}.md"


def test_capability_page_path_rejects_blank_and_non_strings():
    for bad in ("", "  ", None, 5):
        with pytest.raises(ValueError, match="capability"):
            capability_page_path(bad)


def test_subnet_link_and_label():
    entry = make_entry()
    assert subnet_label(entry) == "SN18 Text generation"
    assert subnet_label(DirectoryEntry(7)) == "SN7 Subnet 7"
    assert subnet_link(entry) == "[SN18 Text generation](subnets/sn18.md)"
    assert subnet_link(18) == "[SN18 Subnet 18](subnets/sn18.md)"
    assert subnet_link(7) == "[SN7 Subnet 7](subnets/sn7.md)"
    assert subnet_link(0) == "[SN0 Subnet 0](subnets/sn0.md)"
    assert subnet_link(DirectoryEntry(3, "a|b")) == "[`SN3 a'b`](subnets/sn3.md)"
    assert subnet_link(DirectoryEntry(3, "a [b]")) == "[`SN3 a 'b'`](subnets/sn3.md)"
    assert subnet_link(DirectoryEntry(3, "x (y)")) == "[SN3 x \\(y\\)](subnets/sn3.md)"
    assert subnet_link(DirectoryEntry(3, "x (y) `z`")) == "[`SN3 x 'y' 'z'`](subnets/sn3.md)"
    assert subnet_link(DirectoryEntry(3, "x (y) [z]")) == "[`SN3 x 'y' 'z'`](subnets/sn3.md)"
    with pytest.raises(ValueError, match="netuid"):
        subnet_link(NETUID_MAX + 1)
    with pytest.raises(ValueError, match="netuid"):
        subnet_link(True)
    with pytest.raises(ValueError, match="entry"):
        subnet_link("SN1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="entry"):
        subnet_label(18)  # type: ignore[arg-type]


# --- generated files: happy paths ---------------------------------------------


def test_generate_returns_sorted_mapping_of_markdown_files(directory):
    files = generateStaticMarkdownDirectory(directory)
    assert list(files) == sorted(files)
    assert files["index.md"] == generate_static_markdown_directory(directory)["index.md"]
    expected_paths = {
        INDEX_PATH,
        "subnets/sn0.md",
        "subnets/sn7.md",
        "subnets/sn9.md",
        "subnets/sn18.md",
        "subnets/sn21.md",
        "subnets/sn53.md",
        "capabilities/capability/inference.md",
        "capabilities/capability/training.md",
        "capabilities/capability/storage.md",
        "capabilities/inference/streaming.md",
        "capabilities/storage/retrieval.md",
        "capabilities/agents/coding.md",
    }
    assert set(files) == expected_paths
    for path, content in files.items():
        assert path.endswith(".md") and path == path.lower()
        assert content.startswith("# ") and content.endswith("\n") and not content.endswith("\n\n")
        assert "\r" not in content and "\n\n\n" not in content
    assert_links_resolve(files)


def test_generate_is_independent_of_input_order(directory):
    forward = generateStaticMarkdownDirectory(directory)
    backward = generateStaticMarkdownDirectory(list(reversed(directory)))
    assert forward == backward
    rng = random.Random(20261220)
    for _ in range(10):
        shuffled = list(directory)
        rng.shuffle(shuffled)
        assert generateStaticMarkdownDirectory(shuffled) == forward


def test_generate_is_independent_of_capability_spelling_and_duplicates():
    a = generateStaticMarkdownDirectory(
        [{"netuid": 18, "capabilities": ["Inference", "AGENTS", "agents"]}]
    )
    b = generateStaticMarkdownDirectory(
        [{"netuid": 18, "capabilities": (" agents ", "inference")}]
    )
    assert a == b
    assert "capabilities/capability/agents.md" in a  # "agents" is a bare id
    assert "capabilities/capability/inference.md" in a


def test_empty_input_renders_an_empty_directory():
    files = generateStaticMarkdownDirectory([])
    assert files == {"index.md": generateStaticMarkdownDirectory(iter([]))["index.md"]}
    index = files["index.md"]
    assert index.startswith(f"# {DEFAULT_DOCUMENT_TITLE}\n")
    assert "0 subnets and 0 capabilities." in index
    assert "No subnets recorded." in index and "No capabilities recorded." in index
    assert "| Subnet |" not in index
    assert link_targets(index) == []


def test_single_subnet_wording():
    files = generateStaticMarkdownDirectory([make_mapping()])
    index = files["index.md"]
    assert "1 subnet and 2 capabilities." in index
    assert "1 ready, 0 blocked, 0 no capabilities." in index
    assert "- [agents](capabilities/capability/agents.md) (1 subnet)" in index
    assert set(files) == {
        "index.md",
        "subnets/sn76.md",
        "capabilities/capability/agents.md",
        "capabilities/agents/coding.md",
    }
    assert_links_resolve(files)


def test_index_document_exact():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(18, "Text generation", ("inference", "inference:streaming")),
            DirectoryEntry(9, "Pretraining", ("training",), gaps=("training",)),
        ]
    )
    assert files["index.md"] == (
        "# Bittensor Subnet Directory\n"
        "\n"
        "2 subnets and 3 capabilities.\n"
        "\n"
        "1 ready, 1 blocked, 0 no capabilities.\n"
        "\n"
        "## Subnets\n"
        "\n"
        "| Subnet | Name | Readiness | Gaps | Capabilities |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| [SN9](subnets/sn9.md) | Pretraining | Blocked | training "
        "| [training](capabilities/capability/training.md) |\n"
        "| [SN18](subnets/sn18.md) | Text generation | Ready | - "
        "| [inference](capabilities/capability/inference.md), "
        "[inference:streaming](capabilities/inference/streaming.md) |\n"
        "\n"
        "## Capabilities\n"
        "\n"
        "- [inference](capabilities/capability/inference.md) (1 subnet)\n"
        "- [training](capabilities/capability/training.md) (1 subnet)\n"
        "- [inference:streaming](capabilities/inference/streaming.md) (1 subnet)\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )


def test_subnet_page_exact():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(
                18,
                "Text generation",
                ("inference", "inference:streaming"),
                summary="Serves completions.",
                gaps=("training",),
            )
        ]
    )
    assert files["subnets/sn18.md"] == (
        "# SN18 Text generation\n"
        "\n"
        "- Netuid: 18\n"
        "- Name: Text generation\n"
        "- Readiness: Ready\n"
        "- Summary: Serves completions.\n"
        "\n"
        "## Capabilities\n"
        "\n"
        "- [inference](../capabilities/capability/inference.md)\n"
        "- [inference:streaming](../capabilities/inference/streaming.md)\n"
        "\n"
        "## Gaps\n"
        "\n"
        "- training\n"
        "\n"
        "Back to [the directory](../index.md).\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )


def test_subnet_page_without_capabilities_or_gaps_uses_fallback_name():
    files = generateStaticMarkdownDirectory([DirectoryEntry(0)])
    assert files["subnets/sn0.md"] == (
        "# SN0 Subnet 0\n"
        "\n"
        "- Netuid: 0\n"
        "- Name: Subnet 0\n"
        "- Readiness: No capabilities\n"
        "\n"
        "## Capabilities\n"
        "\n"
        "No capabilities recorded.\n"
        "\n"
        "## Gaps\n"
        "\n"
        "No open gaps.\n"
        "\n"
        "Back to [the directory](../index.md).\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )


def test_capability_page_exact_for_layer_and_bare_ids():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(18, "Text generation", ("inference:streaming",)),
            DirectoryEntry(7, "Tiny", ("inference:streaming",), gaps=("inference:streaming",)),
            DirectoryEntry(9, "Pretraining", ("inference",)),
        ]
    )
    assert files["capabilities/inference/streaming.md"] == (
        "# inference: streaming\n"
        "\n"
        "- Layer: inference\n"
        "- Capability: streaming\n"
        "\n"
        "## Subnets\n"
        "\n"
        "- [SN7 Tiny](../../subnets/sn7.md) (blocked)\n"
        "- [SN18 Text generation](../../subnets/sn18.md)\n"
        "\n"
        "Back to [the directory](../../index.md).\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )
    assert files["capabilities/capability/inference.md"] == (
        "# inference\n"
        "\n"
        "- Layer: capability\n"
        "\n"
        "## Subnets\n"
        "\n"
        "- [SN9 Pretraining](../../subnets/sn9.md)\n"
        "\n"
        "Back to [the directory](../../index.md).\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )


def test_blocked_capabilities_are_marked_on_both_pages():
    entry = DirectoryEntry(3, "Mixed", ("compute", "storage"), gaps=("compute", "orphan"))
    files = generateStaticMarkdownDirectory([entry])
    subnet_page = files["subnets/sn3.md"]
    assert "- Readiness: Blocked" in subnet_page
    assert "- [compute](../capabilities/capability/compute.md) (blocked)" in subnet_page
    assert "- [storage](../capabilities/capability/storage.md)\n" in subnet_page
    assert "Blocked by gaps: compute\n" in subnet_page
    assert "- [SN3 Mixed](../../subnets/sn3.md) (blocked)" in files["capabilities/capability/compute.md"]
    assert "- [SN3 Mixed](../../subnets/sn3.md)\n" in files["capabilities/capability/storage.md"]
    assert "Blocked" in table_rows(files["index.md"])[0][2]


def test_orphan_gaps_are_recorded_but_do_not_block():
    entry = DirectoryEntry(5, "Clean", ("compute",), gaps=("storage",))
    files = generateStaticMarkdownDirectory([entry])
    assert entry.readiness == READINESS_READY
    assert "- Readiness: Ready" in files["subnets/sn5.md"]
    assert "- storage\n" in files["subnets/sn5.md"]
    assert "Blocked by gaps" not in files["subnets/sn5.md"]
    assert "| Clean | Ready | storage |" in files["index.md"]


def test_capability_page_counts_shared_subnets():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(18, "A", ("inference",)),
            DirectoryEntry(9, "B", ("inference", "training")),
            DirectoryEntry(21, "C", ("inference", "training")),
        ]
    )
    assert "3 subnets and 2 capabilities." in files["index.md"]
    assert "- [inference](capabilities/capability/inference.md) (3 subnets)" in files["index.md"]
    assert "- [training](capabilities/capability/training.md) (2 subnets)" in files["index.md"]
    page = files["capabilities/capability/inference.md"]
    assert page.index("SN9") < page.index("SN18") < page.index("SN21")


def test_capability_pages_are_ordered_by_layer_then_id():
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(1, "All", ("zeta", "alpha:beta", "alpha:alpha", "beta:x"))]
    )
    listing = [line for line in files["index.md"].splitlines() if line.startswith("- [")]
    assert listing == [
        "- [alpha:alpha](capabilities/alpha/alpha.md) (1 subnet)",
        "- [alpha:beta](capabilities/alpha/beta.md) (1 subnet)",
        "- [beta:x](capabilities/beta/x.md) (1 subnet)",
        "- [zeta](capabilities/capability/zeta.md) (1 subnet)",
    ]
    assert list(files) == sorted(files)


def test_subnet_without_capabilities_has_no_capability_pages():
    files = generateStaticMarkdownDirectory([DirectoryEntry(4, "Blank"), DirectoryEntry(2, "Also")])
    assert set(files) == {"index.md", "subnets/sn2.md", "subnets/sn4.md"}
    assert "2 subnets and 0 capabilities." in files["index.md"]
    assert "2 no capabilities." in files["index.md"]
    assert table_rows(files["index.md"])[0][4] == "-"
    assert_links_resolve(files)


def test_document_title_argument_shows_on_every_page():
    files = generateStaticMarkdownDirectory([make_mapping()], document_title="  Ormas\nRadar  ")
    for content in files.values():
        assert content.endswith("\n\nOrmas Radar\n")
        assert "Bittensor Subnet Directory" not in content
        assert "Ormas\nRadar" not in content
    assert files["index.md"].startswith("# Ormas Radar\n")
    plain = generateStaticMarkdownDirectory([make_mapping()], document_title="Ormas")
    assert all(content.endswith("\n\nOrmas\n") for content in plain.values())


@pytest.mark.parametrize("title", ["", "   ", "\n\t", None, 5])
def test_document_title_must_be_a_non_blank_string(title):
    with pytest.raises(ValueError, match="document_title"):
        generateStaticMarkdownDirectory([], document_title=title)


def test_document_title_markdown_is_escaped():
    files = generateStaticMarkdownDirectory(
        [make_mapping()], document_title="#Title *x* [y] <z>"
    )
    assert files["index.md"].startswith("# \\#Title \\*x\\* \\[y\\] \\<z\\>\n")
    assert files["index.md"].endswith("\n\\#Title \\*x\\* \\[y\\] \\<z\\>\n")


# --- record coercion ----------------------------------------------------------


def test_generate_accepts_mappings_entries_and_attribute_objects_together():
    expected = generateStaticMarkdownDirectory([make_mapping()])
    entry = make_entry(
        netuid=76, name="Ormas", capabilities=("agents", "agents:coding"), summary="", gaps=()
    )
    assert generateStaticMarkdownDirectory([entry]) == expected
    assert generateStaticMarkdownDirectory([make_mapping()]) == expected
    assert generateStaticMarkdownDirectory(
        [{"subnet_id": 76, "name": " Ormas ", "capabilities": ("agents", "agents:coding"), "summary": None}]
    ) == expected
    alias = make_mapping()
    alias["subnet"] = alias.pop("netuid")
    assert generateStaticMarkdownDirectory([alias]) == expected
    obj = SimpleNamespace(
        netuid=76, name="Ormas", capabilities=["agents", "agents:coding"], summary="", gaps=()
    )
    assert generateStaticMarkdownDirectory([obj]) == expected
    obj = SimpleNamespace(subnet_id=76, name="Ormas", capabilities=("agents", "agents:coding"))
    assert generateStaticMarkdownDirectory([obj]) == expected
    assert generateStaticMarkdownDirectory(iter([make_mapping()])) == expected


def test_generate_does_not_mutate_mapping_inputs():
    capabilities = ["AGENTS", "agents"]
    gaps = ["storage"]
    mapping = {"netuid": 1, "name": "X", "capabilities": capabilities, "gaps": gaps}
    generateStaticMarkdownDirectory([mapping])
    assert capabilities == ["AGENTS", "agents"]
    assert gaps == ["storage"]
    assert mapping == {"netuid": 1, "name": "X", "capabilities": ["AGENTS", "agents"], "gaps": ["storage"]}


def test_generate_consumes_generators_once():
    entries = (DirectoryEntry(i, f"S{i}", ("inference",)) for i in range(3))
    files = generateStaticMarkdownDirectory(entries)
    assert set(files) == {
        "index.md",
        "subnets/sn0.md",
        "subnets/sn1.md",
        "subnets/sn2.md",
        "capabilities/capability/inference.md",
    }


@pytest.mark.parametrize("subnets", [None, 5, "not-a-list", {"netuid": 1}, b"bytes", True])
def test_generate_rejects_non_iterable_input(subnets):
    with pytest.raises(ValueError, match="subnets"):
        generateStaticMarkdownDirectory(subnets)


@pytest.mark.parametrize("record", [None, 5, "record", [1], b"record", object()])
def test_generate_rejects_records_of_unsupported_type(record):
    with pytest.raises(ValueError, match="subnet"):
        generateStaticMarkdownDirectory([record])


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"name": "no id"},
        {"netuid": None, "name": "X"},
        {"netuid": 1, "name": "X", "typo": 1},
        {"netuid": -1, "name": "X"},
        {"netuid": NETUID_MAX + 1, "name": "X"},
        {"netuid": True, "name": "X"},
        {"netuid": 1, "capabilities": "inference"},
        {"netuid": 1, "capabilities": [1]},
        {"netuid": 1, "gaps": "storage"},
        {"netuid": 1, "name": 5},
        {"netuid": 1, "summary": 5},
    ],
)
def test_generate_rejects_malformed_records(record):
    with pytest.raises(ValueError):
        generateStaticMarkdownDirectory([record])


def test_generate_rejects_attribute_objects_with_unknown_or_missing_fields():
    with pytest.raises(ValueError, match="unknown"):
        generateStaticMarkdownDirectory(
            [SimpleNamespace(netuid=1, name="X", capabilities=(), gaps=(), typo=1)]
        )
    with pytest.raises(ValueError, match="netuid"):
        generateStaticMarkdownDirectory([SimpleNamespace(name="X")])
    with pytest.raises(ValueError, match="netuid"):
        generateStaticMarkdownDirectory([SimpleNamespace()])


def test_generate_rejects_duplicate_netuids_across_record_kinds():
    with pytest.raises(ValueError, match="duplicate.*18"):
        generateStaticMarkdownDirectory(
            [make_entry(netuid=18), make_mapping(netuid=18, name="Dup")]
        )
    with pytest.raises(ValueError, match="duplicate.*5"):
        generateStaticMarkdownDirectory(
            [DirectoryEntry(5), {"subnet_id": 5, "name": "Alias"}, SimpleNamespace(netuid=5)]
        )


def test_generate_rejects_capabilities_that_collide_on_one_page():
    with pytest.raises(ValueError, match="both map to page capabilities/capability/a-b.md"):
        generateStaticMarkdownDirectory(
            [DirectoryEntry(1, "A", ("a|b",)), DirectoryEntry(2, "B", ("a_b",))]
        )
    with pytest.raises(ValueError, match="both map to page capabilities/inference/streaming.md"):
        generateStaticMarkdownDirectory(
            [
                DirectoryEntry(1, "A", ("inference:streaming",)),
                DirectoryEntry(2, "B", ("Inference: Streaming",)),
            ]
        )
    # Distinct layer prefixes keep distinct pages, so these do not collide.
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(1, "A", ("a|b", "x:a_b"))]
    )
    assert "capabilities/capability/a-b.md" in files and "capabilities/x/a-b.md" in files


# --- escaping and links -------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_cell"),
    [
        ("Ormas Agents", "Ormas Agents"),
        ("a | b", "a \\| b"),
        ("a\\b", "a\\\\b"),
        ("<script>alert(1)</script>", "&lt;script&gt;alert(1)&lt;/script&gt;"),
        ("`tick`", "\\`tick\\`"),
        ("[x]", "\\[x\\]"),
        ("*star*", "\\*star\\*"),
        ("_emph_", "\\_emph\\_"),
        ("agent_dev", "agent_dev"),
        ("gpt_4", "gpt_4"),
        ("a~b", "a\\~b"),
        ("line1\nline2\t x", "line1 line2 x"),
        ("  padded  ", "padded"),
    ],
)
def test_names_are_sanitised_in_table_cells(name, expected_cell):
    files = generateStaticMarkdownDirectory([DirectoryEntry(1, name, ("compute",))])
    cells = table_rows(files["index.md"])[0]
    assert cells[1] == expected_cell
    assert len(cells) == 5
    assert all(len(row) == 5 for row in table_rows(files["index.md"]))


def test_names_are_escaped_in_subnet_headings_and_bullets():
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(1, "a #b| c", ("compute",))], document_title="T"
    )
    page = files["subnets/sn1.md"]
    first = page.splitlines()[0]
    assert first == "# SN1 a #b\\| c"
    assert "- Name: a #b\\| c\n" in page


def test_table_cells_never_contain_unescaped_pipes_or_raw_html():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(
                1,
                "<img src=x onerror=1> | *bold*",
                ("compute",),
                summary="</p><script>",
                gaps=("<b>", "a|b"),
            ),
            DirectoryEntry(2, "plain", ("compute",)),
        ]
    )
    index = files["index.md"]
    assert len(table_rows(index)) == 2
    for row in table_rows(index):
        assert len(row) == 5
    for content in files.values():
        unescaped = content.replace("\\<", "").replace("\\>", "")
        assert "<img" not in unescaped and "<script" not in unescaped and "<b>" not in unescaped
    assert "&lt;img src=x onerror=1&gt;" in index  # in the table cell
    assert "&lt;img src=x onerror=1&gt; \\| \\*bold\\*" in index
    assert "a\\|b" in index


def test_link_labels_are_plain_or_code_spans_and_never_break_the_link():
    names = ["Ormas | Agents", "a [b] (c) <d> `e`", "x](y", "plain_name", "*star*"]
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(i, name, ("compute",), summary=name) for i, name in enumerate(names)]
    )
    index = files["index.md"]
    for line in index.splitlines():
        if "](" not in line:
            continue
        plain = re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), line)
        for match in re.finditer(r"\[([^\[\]]*)\]\(([^)\s]*)\)", plain):
            label = match.group(1)
            assert not any(character in label for character in "[]<>`|"), label
    # Inside the overview table the name is a cell, never a link, so read as-is.
    first = table_rows(index)[0]
    assert first[0] == "[SN0](subnets/sn0.md)"
    assert first[1] == "Ormas \\| Agents"
    assert table_rows(index)[1][1] == "a \\[b\\] (c) &lt;d&gt; \\`e\\`"
    # Link labels are formed by subnet_link: names with link delimiters become
    # code spans with those delimiters neutralised.
    assert subnet_link(DirectoryEntry(1, names[1])) == "[`SN1 a 'b' 'c' 'd' 'e'`](subnets/sn1.md)"
    assert subnet_link(DirectoryEntry(2, names[2])) == "[`SN2 x''y`](subnets/sn2.md)"
    assert subnet_link(DirectoryEntry(0, names[0])) == "[`SN0 Ormas ' Agents`](subnets/sn0.md)"
    # Plain names keep their punctuation inside a link label: it is harmless there.
    assert subnet_link(DirectoryEntry(4, names[4])) == "[SN4 *star*](subnets/sn4.md)"
    assert subnet_link(DirectoryEntry(3, names[3])) == "[SN3 plain_name](subnets/sn3.md)"
    # A link label that came out of a name appears only where the name was
    # written as a link (never in a table cell), and every link resolves.
    assert_links_resolve(files)


def test_headings_contain_no_links_and_escape_trailing_hashes():
    files = generateStaticMarkdownDirectory(
        [
            DirectoryEntry(1, "trail #", ("cap#tag", "a:b#c")),
            DirectoryEntry(2, "a [link](x)", ("compute",)),
        ],
        document_title="Title ##",
    )
    for content in files.values():
        for line in content.splitlines():
            if line.startswith("#"):
                masked = re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), line)
                assert not re.search(r"(?<!\\)\]\(", masked), line
                if line.rstrip().endswith("#"):
                    assert line.endswith("\\#"), line
    assert files["index.md"].splitlines()[0] == "# Title #\\#"
    assert files["subnets/sn1.md"].splitlines()[0] == "# SN1 trail \\#"
    assert files["subnets/sn2.md"].splitlines()[0] == "# SN2 a \\[link\\](x)"


def test_capability_links_with_markdown_characters_still_resolve():
    entry = DirectoryEntry(1, "N", ("a [b]", "x`y", "p|q", "inference:stream.serve"))
    files = generateStaticMarkdownDirectory([entry])
    assert_links_resolve(files)
    assert set(files) == {
        "index.md",
        "subnets/sn1.md",
        "capabilities/capability/a-b.md",
        "capabilities/capability/x-y.md",
        "capabilities/capability/p-q.md",
        "capabilities/inference/stream-serve.md",
    }
    index = files["index.md"]
    assert "`a [b]`" not in index  # brackets are apostrophes inside a code span
    assert "[`a 'b'`](capabilities/capability/a-b.md)" in index
    assert "[`x'y`](capabilities/capability/x-y.md)" in index
    assert "[`p'q`](capabilities/capability/p-q.md)" in index
    assert "[inference:stream.serve](capabilities/inference/stream-serve.md)" in index


def test_capability_ids_without_ascii_alphanumerics_get_hash_pages_that_link():
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(1, "日本語", ("日本語", "日本語:語"))]
    )
    assert_links_resolve(files)
    cap_paths = [path for path in files if path.startswith("capabilities/")]
    assert len(cap_paths) == 2
    for path in cap_paths:
        assert path.isascii() and path.endswith(".md")


def test_percent_and_parentheses_in_ids_survive_in_paths():
    files = generateStaticMarkdownDirectory(
        [DirectoryEntry(1, "A", ("apps:100%",)), DirectoryEntry(2, "B", ("apps:100%",))]
    )
    assert "capabilities/apps/100.md" in files
    assert "[apps:100%](capabilities/apps/100.md)" in files["index.md"]
    assert_links_resolve(files)


def test_links_from_every_page_resolve_within_the_generated_tree(directory):
    files = generateStaticMarkdownDirectory(directory)
    for path, content in files.items():
        for target in link_targets(content):
            assert not target.startswith("/") and "://" not in target
            assert target.endswith(".md")
    assert_links_resolve(files)
    # Each subnet page links back to the index and each capability it lists.
    page = files["subnets/sn18.md"]
    assert "../index.md" in link_targets(page)
    assert "../capabilities/capability/inference.md" in link_targets(page)
    assert "../capabilities/inference/streaming.md" in link_targets(page)
    # Each capability page links to the subnets that advertise it.
    assert "../../subnets/sn7.md" in link_targets(files["capabilities/inference/streaming.md"])
    assert "../../index.md" in link_targets(files["capabilities/inference/streaming.md"])


# --- determinism ---------------------------------------------------------------


def test_generation_is_deterministic_across_runs_and_input_permutations():
    base = [
        {"netuid": netuid, "name": f"Subnet {netuid}", "capabilities": caps, "gaps": gaps}
        for netuid, caps, gaps in (
            (18, ["inference", "inference:streaming"], []),
            (9, ["training", "inference"], ["training"]),
            (21, ["storage:retrieval", "storage"], []),
            (53, ["agents:coding"], ["agents:coding"]),
            (0, [], ["compute"]),
        )
    ]
    reference = generateStaticMarkdownDirectory(base)
    rng = random.Random(20261219)
    for _ in range(15):
        shuffled = [dict(record) for record in base]
        rng.shuffle(shuffled)
        for record in shuffled:
            rng.shuffle(record["capabilities"])
            record["capabilities"] = [value.swapcase() for value in record["capabilities"]]
        assert generateStaticMarkdownDirectory(shuffled) == reference
        assert generateStaticMarkdownDirectory(list(reversed(shuffled))) == reference


def test_generation_never_reads_the_clock_environment_or_filesystem(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBNET_UPGRADE_RADAR_DIRECTORY_OUT", "from-env")
    monkeypatch.chdir(tmp_path)
    files = generateStaticMarkdownDirectory([make_mapping()])
    assert list(tmp_path.iterdir()) == []
    assert "from-env" not in "".join(files.values())
    assert files == generateStaticMarkdownDirectory([make_mapping()])


def test_generateStaticMarkdownDirectory_alias_matches_snake_case(directory):
    assert generateStaticMarkdownDirectory(directory) == generate_static_markdown_directory(directory)
    assert generateStaticMarkdownDirectory(directory, document_title="X") == (
        generate_static_markdown_directory(directory, document_title="X")
    )
    with pytest.raises(ValueError):
        generateStaticMarkdownDirectory([], document_title="")


# --- render_latest_markdown ----------------------------------------------------


def test_render_latest_markdown_lists_records_in_given_order_with_working_links():
    records = [
        make_mapping(netuid=53, name="Ormas Agents", capabilities=["agents:coding"]),
        make_entry(netuid=18),
        {"netuid": 9, "name": "Pretraining", "capabilities": ["training"], "gaps": ["training"]},
    ]
    text = render_latest_markdown(records)
    assert text.startswith(f"# {DEFAULT_DOCUMENT_TITLE}\n")
    assert text.endswith("\n")
    rows = table_rows(text)
    assert [row[0] for row in rows] == [
        "[SN9](subnets/sn9.md)",
        "[SN18](subnets/sn18.md)",
        "[SN53](subnets/sn53.md)",
    ]
    assert "[training](capabilities/capability/training.md)" in text
    assert text.endswith("Back to [the directory](index.md).\n\n--\n\nBittensor Subnet Directory\n")
    # Every link is relative to latest.md at the site root, so it resolves there.
    for target in link_targets(text):
        assert ".." not in target and resolve_link(LIST_PAGE_PATH, target)


def test_render_latest_markdown_empty_and_errors():
    assert render_latest_markdown([]) == (
        "# Bittensor Subnet Directory\n"
        "\n"
        "No subnets recorded.\n"
        "\n"
        "Back to [the directory](index.md).\n"
        "\n"
        "--\n"
        "\n"
        "Bittensor Subnet Directory\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        render_latest_markdown([make_mapping(netuid=1), {"subnet_id": 1}])
    with pytest.raises(ValueError, match="document_title"):
        render_latest_markdown([], document_title=" ")
    assert render_latest_markdown([make_mapping()], document_title="Newest").startswith("# Newest\n")


def test_render_latest_markdown_is_deterministic():
    records = [make_mapping(), make_entry()]
    assert render_latest_markdown(records) == render_latest_markdown(records)
    assert render_latest_markdown(iter(records)) == render_latest_markdown(records)


# --- generated pages stay well formed for arbitrary input ---------------------


def test_all_generated_markdown_is_well_formed_for_awkward_records():
    names = [
        "", "  ", "Plain", "a | b", "a\\b", "`tick`", "[br]", "a]b", "<script>", "x_y", "a*b",
        "Café", "日本語", "line1\nline2\t tab", "# hash", "trail #", "a~b", "a%20b", "(paren)",
        "!!!!", "x](y", "a`b]", "back\\`", "a  b   c",
    ]
    capabilities = [
        "inference", "inference:streaming", "Text-Gen", "json:rpc:v2", "日本語", "日本語:語",
        "A_B", "a b", "UPPER:Case", "a" * 60, "b" * 60, "x:y:z", "a|b",
    ]
    for trial in range(6):
        entries = [
            {
                "netuid": netuid,
                "name": names[(trial * 3 + netuid) % len(names)],
                "capabilities": capabilities[trial::2],
                "summary": names[(trial + netuid) % len(names)],
                "gaps": capabilities[netuid::3],
            }
            for netuid in range(1, 5)
        ]
        try:
            files = generateStaticMarkdownDirectory(entries)
        except ValueError as error:  # colliding capability pages are reported, not rendered
            assert "both map to page" in str(error)
            continue
        assert_links_resolve(files)
        for path, content in files.items():
            assert content.endswith("\n") and not content.endswith("\n\n")
            assert content.encode("utf-8").decode("utf-8") == content
            for line in content.splitlines():
                if not line.startswith("|"):
                    continue
                depth, position = 0, 1
                while position < len(line) - 1:
                    if line[position] == "\\":
                        position += 2
                        continue
                    if line[position] == "|":
                        depth += 1
                    position += 1
                assert depth == 4, (path, line)  # five cells have four inner pipes
                header_or_body = table_rows(line)
                assert header_or_body == [] or (len(header_or_body) == 1 and len(header_or_body[0]) == 5)
            for match in re.finditer(r"\]\(([^)\n]*)\)", content):
                assert match.group(1) and " " not in match.group(1)
