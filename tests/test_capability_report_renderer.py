from __future__ import annotations

import pytest

from subnet_upgrade_radar.capability_report_renderer import (
    CAPABILITY_ORDER,
    DEFAULT_TITLE,
    MAX_NETUID,
    CapabilityRow,
    render_capability_report,
    sanitize_cell,
)


def _rows():
    return [
        CapabilityRow(
            netuid=76,
            name="Ormas",
            capabilities=("agents", "applications"),
            maturity="beta",
            gaps=("benchmarks pending", "public references"),
        ),
        CapabilityRow(
            netuid=53,
            name="Engy",
            capabilities=("applications",),
            maturity="live",
            gaps=(),
        ),
        CapabilityRow(
            netuid=4,
            name="",
            capabilities=("compute",),
            maturity="live",
            gaps=("audit trail",),
        ),
    ]


# --- CapabilityRow normalisation -------------------------------------------------


def test_row_normalises_lists_to_sorted_unique_tuples():
    row = CapabilityRow(
        netuid=7,
        name="  Some   Name ",
        capabilities=["inference", "compute", "inference"],
        maturity=" beta ",
        gaps=["z gap", "a gap", "a gap"],
    )
    assert row.name == "Some Name"
    assert row.capabilities == ("compute", "inference")
    assert row.maturity == "beta"
    assert row.gaps == ("a gap", "z gap")


def test_row_accepts_any_iterable_of_strings():
    row = CapabilityRow(netuid=1, capabilities=(c for c in ["data", "storage"]), gaps={"gap-b", "gap-a"})
    assert row.capabilities == ("data", "storage")
    assert row.gaps == ("gap-a", "gap-b")


def test_row_defaults():
    row = CapabilityRow(netuid=0)
    assert row.name == ""
    assert row.capabilities == ()
    assert row.maturity == "unknown"
    assert row.gaps == ()
    assert row.subnet_label == "SN0"


def test_row_subnet_label_includes_name_when_present():
    assert CapabilityRow(netuid=12, name="Alpha").subnet_label == "SN12 Alpha"
    assert CapabilityRow(netuid=12, name="   ").subnet_label == "SN12"


@pytest.mark.parametrize("netuid", [-1, MAX_NETUID + 1, 1.5, "12", None, True, False])
def test_row_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError):
        CapabilityRow(netuid=netuid)


def test_row_accepts_boundary_netuids():
    assert CapabilityRow(netuid=0).netuid == 0
    assert CapabilityRow(netuid=MAX_NETUID).netuid == MAX_NETUID


def test_row_rejects_blank_maturity():
    with pytest.raises(ValueError):
        CapabilityRow(netuid=1, maturity="   ")


def test_row_rejects_string_capabilities():
    with pytest.raises(ValueError):
        CapabilityRow(netuid=1, capabilities="agents")


def test_row_rejects_blank_capability_entries():
    with pytest.raises(ValueError):
        CapabilityRow(netuid=1, capabilities=["agents", "  "])


def test_row_rejects_non_string_name():
    with pytest.raises(ValueError):
        CapabilityRow(netuid=1, name=123)


# --- sanitize_cell ---------------------------------------------------------------


def test_sanitize_cell_collapses_whitespace_and_controls():
    assert sanitize_cell("a\n\tb   c\r\n") == "a b c"
    assert sanitize_cell("\x00\x07value\x1b") == "value"


def test_sanitize_cell_escapes_pipes_and_backslashes():
    assert sanitize_cell("a|b") == "a\\|b"
    assert sanitize_cell("a\\b") == "a\\\\b"
    # A pre-escaped pipe must not collapse into an unescaped one.
    assert sanitize_cell("a\\|b") == "a\\\\\\|b"


def test_sanitize_cell_escapes_angle_brackets():
    assert sanitize_cell("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"


def test_sanitize_cell_blank_values_become_dash():
    assert sanitize_cell(None) == "-"
    assert sanitize_cell("") == "-"
    assert sanitize_cell("   \n ") == "-"


def test_sanitize_cell_is_idempotent_for_plain_text():
    raw = "  hello   world\n\tagain  "
    once = sanitize_cell(raw)
    assert once == "hello world again"
    assert sanitize_cell(once) == once


def test_sanitize_cell_re_escapes_escaped_output():
    # Re-sanitising doubles the escape backslashes; that is expected, and it
    # keeps the value table-safe because every pipe stays preceded by a
    # backslash run.
    once = sanitize_cell("a|b")
    twice = sanitize_cell(once)
    assert once == "a\\|b"
    assert twice == "a\\\\\\|b"


def test_sanitize_cell_strips_surrounding_spaces():
    assert sanitize_cell("  hello  ") == "hello"


# --- render_capability_report: structure & determinism --------------------------


def test_report_has_single_trailing_newline():
    out = render_capability_report(_rows())
    assert out.endswith("\n")
    assert not out.endswith("\n\n")


def test_report_is_deterministic_and_input_order_independent():
    rows = _rows()
    forward = render_capability_report(rows)
    backward = render_capability_report(list(reversed(rows)))
    assert forward == backward
    assert render_capability_report(rows) == forward


def test_report_title_heading_and_default():
    out = render_capability_report(_rows())
    assert out.startswith(f"# {DEFAULT_TITLE}\n")
    custom = render_capability_report(_rows(), title="My Report")
    assert custom.startswith("# My Report\n")


def test_report_rejects_blank_title():
    with pytest.raises(ValueError):
        render_capability_report([], title="   ")


def test_report_rejects_non_string_title():
    with pytest.raises(ValueError):
        render_capability_report([], title=None)


def test_report_sections_follow_canonical_stack_order():
    rows = [
        CapabilityRow(netuid=1, capabilities=("distribution", "unknown-z", "compute")),
        CapabilityRow(netuid=2, capabilities=("agents", "unknown-a")),
    ]
    out = render_capability_report(rows)
    headings = [line for line in out.splitlines() if line.startswith("## Capability: ")]
    assert headings == [
        "## Capability: compute",
        "## Capability: agents",
        "## Capability: distribution",
        "## Capability: unknown-a",
        "## Capability: unknown-z",
    ]
    assert CAPABILITY_ORDER[0] == "compute"
    assert CAPABILITY_ORDER[-1] == "distribution"


def test_report_rows_within_section_are_sorted_by_netuid():
    rows = [
        CapabilityRow(netuid=30, capabilities=("agents",)),
        CapabilityRow(netuid=2, capabilities=("agents",)),
        CapabilityRow(netuid=11, capabilities=("agents",)),
    ]
    section = render_capability_report(rows).split("## Capability: agents\n", 1)[1]
    assert section.index("| SN2 |") < section.index("| SN11 |") < section.index("| SN30 |")


def test_report_contains_expected_table_rows_for_happy_path():
    out = render_capability_report(_rows())
    assert "## Summary" in out
    assert "| SN76 | Ormas | beta | benchmarks pending, public references |" in out
    assert "| SN4 | - | live | audit trail |" in out
    assert "| SN53 | Engy | live | - |" in out


def test_report_empty_rows_renders_placeholder():
    out = render_capability_report([])
    assert out.startswith(f"# {DEFAULT_TITLE}\n")
    assert "_No subnets indexed._" in out
    assert "## Capability:" not in out
    assert out.endswith("\n") and not out.endswith("\n\n")


def test_report_uncategorised_rows_get_own_section():
    rows = [
        CapabilityRow(netuid=5, name="NoCaps", capabilities=(), maturity="idea", gaps=("spec",)),
        CapabilityRow(netuid=6, name="HasCaps", capabilities=("data",)),
    ]
    out = render_capability_report(rows)
    assert "## Uncategorised subnets" in out
    tail = out.split("## Uncategorised subnets", 1)[1]
    assert "| SN5 | NoCaps | idea | spec |" in tail
    assert "SN6" not in tail


def test_report_omits_uncategorised_section_when_all_rows_have_capabilities():
    out = render_capability_report([CapabilityRow(netuid=1, capabilities=("data",))])
    assert "Uncategorised" not in out


def test_report_summary_counts():
    out = render_capability_report(_rows())
    summary = out.split("## Capability: compute", 1)[0]
    assert "- 3 subnets indexed" in summary
    assert "- 2 with open gaps" in summary
    assert "| beta | 1 |" in summary
    assert "| live | 2 |" in summary


def test_report_singular_summary_wording():
    out = render_capability_report([CapabilityRow(netuid=1, capabilities=("data",))])
    assert "- 1 subnet indexed" in out
    assert "1 subnet offers this capability" in out
    assert "1 subnets" not in out


def test_report_section_lists_duplicate_capability_once():
    row = CapabilityRow(netuid=1, capabilities=("agents", "agents"))
    out = render_capability_report([row])
    assert out.count("## Capability: agents") == 1
    assert out.count("| SN1 |") == 1


def test_report_rejects_duplicate_netuids():
    rows = [
        CapabilityRow(netuid=9, name="A", capabilities=("agents",)),
        CapabilityRow(netuid=9, name="B", capabilities=("data",)),
    ]
    with pytest.raises(ValueError):
        render_capability_report(rows)


def test_report_rejects_non_row_items():
    with pytest.raises(ValueError):
        render_capability_report([{"netuid": 1}])
    with pytest.raises(ValueError):
        render_capability_report("not-a-list")


# --- sanitisation in rendered output ---------------------------------------------


def test_report_sanitises_cells_in_title_name_maturity_and_gaps():
    title = "Report <b>one</b> | v1"
    rows = [
        CapabilityRow(
            netuid=1,
            name="Bad | Name",
            capabilities=("agents",),
            maturity="beta <x>",
            gaps=("pipe | gap", "nested <tag>"),
        )
    ]
    out = render_capability_report(rows, title=title)
    assert "# Report &lt;b&gt;one&lt;/b&gt; \\| v1" in out
    assert "| SN1 | Bad \\| Name | beta &lt;x&gt; | nested &lt;tag&gt;, pipe \\| gap |" in out


def test_report_capability_heading_cannot_break_markdown():
    rows = [CapabilityRow(netuid=1, capabilities=("evil | <>",))]
    out = render_capability_report(rows)
    assert "## Capability: evil \\| &lt;&gt;" in out
    # The heading must stay a single line.
    assert "## Capability: evil \\| &lt;&gt;\n" in out


def test_report_every_table_row_has_consistent_column_count():
    out = render_capability_report(_rows())
    in_table = False
    expected_columns = None
    seen_tables = 0
    for line in out.splitlines():
        if not line.startswith("|"):
            in_table = False
            expected_columns = None
            continue
        # Count pipes not escaped by an odd-length backslash run.
        columns = len(line.replace("\\|", "\x00").split("|")) - 2
        if not in_table:
            in_table = True
            expected_columns = columns
            seen_tables += 1
        assert columns == expected_columns, line
    assert seen_tables >= 4  # summary plus one table per capability


def test_report_no_raw_control_characters_survive():
    rows = [
        CapabilityRow(
            netuid=1,
            name="line1\nline2\ttab",
            capabilities=("agents",),
            maturity="beta\x07",
            gaps=("gap\r\nhere",),
        )
    ]
    out = render_capability_report(rows)
    assert "line1 line2 tab" in out
    assert "beta" in out
    assert "gap here" in out
    assert "\x07" not in out
    assert "\r" not in out


def test_report_escaped_backslash_does_not_unescape_pipe():
    rows = [CapabilityRow(netuid=1, name="trail\\|", capabilities=("agents",))]
    out = render_capability_report(rows)
    assert "| SN1 | trail\\\\\\| |" in out
