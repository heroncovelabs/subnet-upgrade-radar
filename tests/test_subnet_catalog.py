import pytest

from subnet_upgrade_radar.subnet_catalog import (
    SubnetEntry,
    filter_by_capability,
    merge_catalog_entries,
    render_catalog_markdown,
)

CATALOG = [
    {"netuid": 18, "name": "Cortex", "capabilities": ["Inference", "text"]},
    SubnetEntry(1, "Apex", ("text", "inference")),
    {"netuid": 9, "name": "Pretrain", "capabilities": ["training"]},
    {"netuid": 18, "name": "Cortex", "capabilities": ["vision"]},
]


def test_subnet_entry_normalizes_name_and_capabilities():
    entry = SubnetEntry(3, "  Templar ", [" Training", "training", "Compute"])
    assert entry == SubnetEntry(3, "Templar", ("compute", "training"))
    assert entry.capabilities == ("compute", "training")


def test_subnet_entry_is_immutable():
    entry = SubnetEntry(1, "Apex")
    with pytest.raises(AttributeError):
        entry.netuid = 2  # type: ignore[misc]


@pytest.mark.parametrize("netuid", [-1, 65536, True, 1.0, "1", None])
def test_subnet_entry_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError, match="netuid"):
        SubnetEntry(netuid, "Apex")


@pytest.mark.parametrize("netuid", [0, 65535])
def test_subnet_entry_accepts_netuid_boundaries(netuid):
    assert SubnetEntry(netuid, "Root").netuid == netuid


@pytest.mark.parametrize("name", ["", "   ", None, 7, "bad\nname"])
def test_subnet_entry_rejects_invalid_name(name):
    with pytest.raises(ValueError, match="name"):
        SubnetEntry(1, name)


@pytest.mark.parametrize("capabilities", ["text", b"text", 5, ["ok", ""], ["ok", 3], ["a\tb"]])
def test_subnet_entry_rejects_invalid_capabilities(capabilities):
    with pytest.raises(ValueError, match="capabilit"):
        SubnetEntry(1, "Apex", capabilities)


def test_merge_sorts_by_netuid_and_unions_duplicate_capabilities():
    merged = merge_catalog_entries(CATALOG)
    assert merged == [
        SubnetEntry(1, "Apex", ("inference", "text")),
        SubnetEntry(9, "Pretrain", ("training",)),
        SubnetEntry(18, "Cortex", ("inference", "text", "vision")),
    ]


def test_merge_is_deterministic_regardless_of_input_order():
    expected = merge_catalog_entries(CATALOG)
    assert merge_catalog_entries(reversed(CATALOG)) == expected
    assert merge_catalog_entries(iter(CATALOG[1:] + CATALOG[:1])) == expected


def test_merge_empty_input_returns_empty_list():
    assert merge_catalog_entries([]) == []


def test_merge_rejects_conflicting_names_without_echoing_values():
    with pytest.raises(ValueError, match="conflicting names for netuid 4") as excinfo:
        merge_catalog_entries(
            [{"netuid": 4, "name": "Alpha"}, {"netuid": 4, "name": "secret-token"}]
        )
    assert "secret-token" not in str(excinfo.value)


@pytest.mark.parametrize(
    "entries",
    [None, "abc", {"netuid": 1, "name": "Apex"}, 42, [42], [{"name": "Apex"}], [{"netuid": 1}]],
)
def test_merge_rejects_malformed_entries(entries):
    with pytest.raises(ValueError):
        merge_catalog_entries(entries)


def test_filter_by_capability_is_case_insensitive_and_sorted():
    result = filter_by_capability(CATALOG, " INFERENCE ")
    assert [entry.netuid for entry in result] == [1, 18]
    assert filter_by_capability(CATALOG, "audio") == []
    assert filter_by_capability([], "text") == []


@pytest.mark.parametrize("capability", ["", "  ", None, 3])
def test_filter_by_capability_rejects_invalid_capability(capability):
    with pytest.raises(ValueError, match="capability"):
        filter_by_capability(CATALOG, capability)


def test_render_catalog_markdown_table():
    assert render_catalog_markdown(CATALOG) == (
        "# Subnet catalog\n"
        "\n"
        "| netuid | name | capabilities |\n"
        "| ---: | --- | --- |\n"
        "| 1 | Apex | inference, text |\n"
        "| 9 | Pretrain | training |\n"
        "| 18 | Cortex | inference, text, vision |\n"
    )


def test_render_catalog_markdown_is_deterministic():
    assert render_catalog_markdown(CATALOG) == render_catalog_markdown(list(reversed(CATALOG)))


def test_render_catalog_markdown_empty_and_escaping():
    assert render_catalog_markdown([]) == "# Subnet catalog\n\n_No subnets._\n"
    rendered = render_catalog_markdown([SubnetEntry(2, "A|B\\C")])
    assert "| 2 | A\\|B\\\\C | - |" in rendered
