"""Deterministic tests for :mod:`subnet_upgrade_radar.subnet_readiness_matrix`."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from subnet_upgrade_radar.subnet_readiness_matrix import (
    CELLS,
    CELL_BLOCKED,
    CELL_EMPTY,
    CELL_PROVISIONAL,
    CELL_READY,
    CLASSIFICATIONS,
    DEFAULT_TITLE,
    MAX_NETUID,
    READY_MATURITIES,
    ReadinessRow,
    build_subnet_readiness_matrix,
    readiness_cell,
    render_readiness_matrix_markdown,
    sanitize_cell,
)


def _rows():
    return [
        ReadinessRow(
            netuid=53,
            name="Engy",
            capabilities=("applications",),
            maturity="live",
            gaps=(),
        ),
        ReadinessRow(
            netuid=76,
            name="Ormas",
            capabilities=("agents", "applications"),
            maturity="beta",
            gaps=("benchmarks pending", "public references"),
        ),
        ReadinessRow(
            netuid=4,
            name="",
            capabilities=("compute",),
            maturity="live",
            gaps=("audit trail",),
        ),
    ]


def _summary_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("- ")]


def _table_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("|")]


def _split_cells(line: str) -> list[str]:
    """Split a Markdown table row into cells, honouring escaped pipes."""
    return line.replace("\\|", "\x00").strip("|").split("|")


# --- public constants ------------------------------------------------------------


def test_public_constants():
    assert CELL_READY == "ready"
    assert CELL_PROVISIONAL == "provisional"
    assert CELL_BLOCKED == "blocked"
    assert CELL_EMPTY == ""
    assert CLASSIFICATIONS == ("ready", "provisional", "blocked")
    assert CELLS == ("ready", "provisional", "blocked", "")
    assert READY_MATURITIES == ("production", "live", "stable")
    assert MAX_NETUID == 65535
    assert DEFAULT_TITLE == "Bittensor Subnet Upgrade Readiness Matrix"


# --- ReadinessRow normalisation --------------------------------------------------


def test_row_normalises_lists_to_sorted_unique_tuples():
    row = ReadinessRow(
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
    row = ReadinessRow(
        netuid=1,
        capabilities=(c for c in ["data", "storage"]),
        gaps={"gap-b", "gap-a"},
    )
    assert row.capabilities == ("data", "storage")
    assert row.gaps == ("gap-a", "gap-b")


def test_row_defaults():
    row = ReadinessRow(netuid=0)
    assert row.name == ""
    assert row.capabilities == ()
    assert row.maturity == "unknown"
    assert row.gaps == ()
    assert row.subnet_label == "SN0"


def test_row_blank_maturity_is_recorded_as_unknown():
    assert ReadinessRow(netuid=1, maturity="   ").maturity == "unknown"
    assert ReadinessRow(netuid=1, maturity="").maturity == "unknown"
    assert ReadinessRow(netuid=1, maturity="\n\t").maturity == "unknown"


def test_row_subnet_label_includes_name_when_present():
    assert ReadinessRow(netuid=12, name="Alpha").subnet_label == "SN12 Alpha"
    assert ReadinessRow(netuid=12, name="   ").subnet_label == "SN12"


@pytest.mark.parametrize("netuid", [-1, MAX_NETUID + 1, 1.5, "12", None, True, False])
def test_row_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError):
        ReadinessRow(netuid=netuid)


def test_row_accepts_boundary_netuids():
    assert ReadinessRow(netuid=0).netuid == 0
    assert ReadinessRow(netuid=MAX_NETUID).netuid == MAX_NETUID


def test_row_rejects_non_string_name():
    with pytest.raises(ValueError):
        ReadinessRow(netuid=1, name=123)


def test_row_rejects_string_capabilities():
    with pytest.raises(ValueError):
        ReadinessRow(netuid=1, capabilities="agents")


def test_row_rejects_string_gaps():
    with pytest.raises(ValueError):
        ReadinessRow(netuid=1, gaps="benchmarks pending")


def test_row_rejects_blank_capability_entries():
    with pytest.raises(ValueError):
        ReadinessRow(netuid=1, capabilities=["agents", "  "])


def test_row_rejects_blank_gap_entries():
    with pytest.raises(ValueError):
        ReadinessRow(netuid=1, gaps=["spec", ""])


def test_row_cell_method_matches_readiness_cell():
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity="live")
    assert row.cell("agents") == readiness_cell(row, "agents") == CELL_READY
    assert row.cell("data") == readiness_cell(row, "data") == CELL_EMPTY


# --- classification rule ---------------------------------------------------------


@pytest.mark.parametrize("maturity", READY_MATURITIES)
def test_capability_without_gap_and_ready_maturity_is_ready(maturity):
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity=maturity)
    assert readiness_cell(row, "agents") == CELL_READY


def test_ready_maturity_match_is_case_insensitive():
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity="LIVE")
    assert readiness_cell(row, "agents") == CELL_READY


@pytest.mark.parametrize("maturity", ["beta", "alpha", "idea", "unknown", "experimental", "pilot", "rc"])
def test_capability_without_gap_and_other_maturity_is_provisional(maturity):
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity=maturity)
    assert readiness_cell(row, "agents") == CELL_PROVISIONAL


def test_any_open_gap_blocks_even_a_ready_maturity():
    row = ReadinessRow(
        netuid=1,
        capabilities=("agents", "applications"),
        maturity="production",
        gaps=("benchmarks pending",),
    )
    assert readiness_cell(row, "agents") == CELL_BLOCKED
    assert readiness_cell(row, "applications") == CELL_BLOCKED


def test_open_gap_blocks_a_provisional_maturity_too():
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity="beta", gaps=("spec",))
    assert readiness_cell(row, "agents") == CELL_BLOCKED


def test_gap_does_not_affect_a_capability_the_subnet_does_not_offer():
    row = ReadinessRow(
        netuid=1,
        capabilities=("agents",),
        maturity="live",
        gaps=("benchmarks pending",),
    )
    assert readiness_cell(row, "agents") == CELL_BLOCKED
    assert readiness_cell(row, "compute") == CELL_EMPTY


def test_row_without_capabilities_has_no_non_empty_cells():
    row = ReadinessRow(netuid=1, maturity="live", gaps=())
    assert readiness_cell(row, "agents") == CELL_EMPTY
    assert all(readiness_cell(row, capability) == CELL_EMPTY for capability in ("compute", "data"))


def test_capability_matching_is_exact():
    row = ReadinessRow(netuid=1, capabilities=("agents",), maturity="live")
    assert readiness_cell(row, "agents") == CELL_READY
    assert readiness_cell(row, "  agents  ") == CELL_READY
    assert readiness_cell(row, "Agents") == CELL_EMPTY
    assert readiness_cell(row, "agent") == CELL_EMPTY
    assert readiness_cell(row, "agents-extra") == CELL_EMPTY


def test_readiness_cell_rejects_non_row():
    with pytest.raises(ValueError):
        readiness_cell({"netuid": 1}, "agents")


@pytest.mark.parametrize("capability", ["", "   ", None, 5])
def test_readiness_cell_rejects_invalid_capability(capability):
    row = ReadinessRow(netuid=1, capabilities=("agents",))
    with pytest.raises(ValueError):
        readiness_cell(row, capability)


def test_classification_covers_every_non_empty_cell():
    seen = {
        readiness_cell(ReadinessRow(netuid=1, capabilities=("a",), maturity="live"), "a"),
        readiness_cell(ReadinessRow(netuid=1, capabilities=("a",), maturity="beta"), "a"),
        readiness_cell(ReadinessRow(netuid=1, capabilities=("a",), maturity="live", gaps=("g",)), "a"),
        readiness_cell(ReadinessRow(netuid=1), "a"),
    }
    assert seen == set(CLASSIFICATIONS) | {CELL_EMPTY} == set(CELLS)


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


# --- build_subnet_readiness_matrix: structure & content --------------------------


def test_matrix_has_single_trailing_newline():
    out = build_subnet_readiness_matrix(_rows())
    assert out.endswith("\n")
    assert not out.endswith("\n\n")


def test_matrix_is_deterministic_and_input_order_independent():
    rows = _rows()
    forward = build_subnet_readiness_matrix(rows)
    backward = build_subnet_readiness_matrix(list(reversed(rows)))
    assert forward == backward
    assert build_subnet_readiness_matrix(rows) == forward


def test_matrix_title_heading_and_default():
    out = build_subnet_readiness_matrix(_rows())
    assert out.startswith(f"# {DEFAULT_TITLE}\n")
    custom = build_subnet_readiness_matrix(_rows(), title="Upgrade Readiness")
    assert custom.startswith("# Upgrade Readiness\n")


def test_matrix_rejects_blank_or_non_string_title():
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(_rows(), title="   ")
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(_rows(), title=None)


def test_matrix_columns_are_all_capabilities_sorted_lexically():
    out = build_subnet_readiness_matrix(_rows())
    header = _table_lines(out)[0]
    assert header == "| Subnet | Name | Maturity | Gaps | agents | applications | compute | Overall |"


def test_matrix_cells_follow_the_classification_rule_for_each_row():
    out = build_subnet_readiness_matrix(_rows())
    lines = _table_lines(out)
    assert len(lines) == 2 + len(_rows())  # header, separator, one line per row
    rows_by_label = {line.split("|")[1].strip(): line for line in lines[2:]}
    # Engy: live + applications only -> ready on applications, empty elsewhere.
    assert rows_by_label["SN53"] == (
        "| SN53 | Engy | live | - | - | ready | - | ready |"
    )
    # Ormas: beta + two open gaps -> blocked wherever it offers a capability.
    assert rows_by_label["SN76"] == (
        "| SN76 | Ormas | beta | benchmarks pending, public references "
        "| blocked | blocked | - | blocked |"
    )
    # SN4: live maturity but an open gap -> blocked on compute, no name shown as "-".
    assert rows_by_label["SN4"] == (
        "| SN4 | - | live | audit trail | - | - | blocked | blocked |"
    )


def test_matrix_rows_are_sorted_by_netuid_regardless_of_input_order():
    rows = [
        ReadinessRow(netuid=30, capabilities=("agents",), maturity="live"),
        ReadinessRow(netuid=2, capabilities=("agents",), maturity="live"),
        ReadinessRow(netuid=11, capabilities=("agents",), maturity="live"),
    ]
    body = _table_lines(build_subnet_readiness_matrix(rows))[2:]
    assert [line.split("|")[1].strip() for line in body] == ["SN2", "SN11", "SN30"]


def test_matrix_summary_counts_cells_by_classification():
    out = build_subnet_readiness_matrix(_rows())
    summary = _summary_lines(out)
    # 3 subnets x 3 capability columns = 9 cells: 1 ready (Engy applications),
    # 0 provisional, 3 blocked (Ormas agents, Ormas applications, SN4 compute)
    # and 5 empty.
    assert summary[0] == "- 3 subnets across 3 capabilities (4 cells)"
    assert "- 1 ready" in summary
    assert "- 0 provisional" in summary
    assert "- 3 blocked" in summary
    assert "- 5 empty" in summary
    assert "- Overall: blocked" in summary
    assert "- Ready share: 25.0%" in summary


def test_matrix_overall_is_the_worst_row_verdict():
    ready_only = [
        ReadinessRow(netuid=1, capabilities=("agents",), maturity="live"),
        ReadinessRow(netuid=2, capabilities=("agents",), maturity="production"),
    ]
    assert "- Overall: ready" in _summary_lines(build_subnet_readiness_matrix(ready_only))

    with_provisional = ready_only + [
        ReadinessRow(netuid=3, capabilities=("agents",), maturity="beta"),
    ]
    assert "- Overall: provisional" in _summary_lines(build_subnet_readiness_matrix(with_provisional))

    with_blocked = with_provisional + [
        ReadinessRow(netuid=4, capabilities=("agents",), maturity="live", gaps=("spec",)),
    ]
    assert "- Overall: blocked" in _summary_lines(build_subnet_readiness_matrix(with_blocked))


def test_matrix_row_without_capabilities_still_appears_with_dash_overall():
    rows = [
        ReadinessRow(netuid=9, name="Bare", capabilities=(), maturity="live"),
        ReadinessRow(netuid=1, name="Engy", capabilities=("agents",), maturity="live"),
    ]
    out = build_subnet_readiness_matrix(rows)
    rows_by_label = {line.split("|")[1].strip(): line for line in _table_lines(out)[2:]}
    assert rows_by_label["SN9"] == "| SN9 | Bare | live | - | - | - |"
    # The empty row does not count toward the overall verdict or cell totals.
    assert "- Overall: ready" in _summary_lines(out)
    assert "- 1 ready" in _summary_lines(out)


def test_matrix_explicit_capabilities_fix_column_order_and_add_empty_columns():
    out = build_subnet_readiness_matrix(
        _rows(), capabilities=["compute", "agents", "unused", "compute"]
    )
    lines = _table_lines(out)
    assert lines[0] == (
        "| Subnet | Name | Maturity | Gaps | compute | agents | unused | Overall |"
    )
    rows_by_label = {line.split("|")[1].strip(): line for line in lines[2:]}
    # "unused" is a real column filled with empty cells, never dropped or invented.
    assert rows_by_label["SN53"] == "| SN53 | Engy | live | - | - | - | - | - |"
    assert rows_by_label["SN4"] == "| SN4 | - | live | audit trail | blocked | - | - | blocked |"


def test_matrix_accepts_any_iterable_of_capabilities():
    rows = [ReadinessRow(netuid=1, capabilities=("agents",), maturity="live")]
    out = build_subnet_readiness_matrix(rows, capabilities=(c for c in ["agents"]))
    assert _table_lines(out)[0] == "| Subnet | Name | Maturity | Gaps | agents | Overall |"


def test_matrix_with_capabilities_but_no_rows_renders_empty_body():
    out = build_subnet_readiness_matrix([], capabilities=["agents", "compute"])
    assert out.startswith(f"# {DEFAULT_TITLE}\n")
    assert "- 0 subnets across 2 capabilities (0 cells)" in _summary_lines(out)
    assert "- Overall: -" in _summary_lines(out)
    assert "- Ready share: n/a" in _summary_lines(out)
    assert _table_lines(out)[0] == (
        "| Subnet | Name | Maturity | Gaps | agents | compute | Overall |"
    )
    assert len(_table_lines(out)) == 2  # header and separator only
    assert out.endswith("\n") and not out.endswith("\n\n")


def test_matrix_singular_wording_for_one_subnet_and_one_capability():
    out = build_subnet_readiness_matrix(
        [ReadinessRow(netuid=1, capabilities=("agents",), maturity="live")]
    )
    summary = _summary_lines(out)
    assert summary[0] == "- 1 subnet across 1 capability (1 cell)"
    assert "1 subnets" not in out
    assert "1 capabilities" not in out


def test_matrix_ready_share_rounds_to_one_decimal_place():
    rows = [
        ReadinessRow(netuid=n, capabilities=("agents",), maturity="live" if n != 2 else "beta")
        for n in (1, 2, 3)
    ]
    # 2 ready out of 3 populated cells = 66.7%.
    assert "- Ready share: 66.7%" in _summary_lines(build_subnet_readiness_matrix(rows))


def test_matrix_every_table_row_has_consistent_column_count():
    out = build_subnet_readiness_matrix(_rows())
    tables = 0
    expected_columns = None
    in_table = False
    for line in out.splitlines():
        if not line.startswith("|"):
            in_table = False
            expected_columns = None
            continue
        columns = len(line.replace("\\|", "\x00").split("|")) - 2
        if not in_table:
            in_table = True
            expected_columns = columns
            tables += 1
        assert columns == expected_columns, line
    assert tables == 1
    assert expected_columns == 8


def test_matrix_separator_row_matches_header_width():
    out = build_subnet_readiness_matrix(_rows())
    header, separator, *_ = _table_lines(out)
    assert len(_split_cells(header)) == len(_split_cells(separator))
    assert all(cell.strip() == "---" for cell in _split_cells(separator))


# --- build_subnet_readiness_matrix: validation -----------------------------------


def test_matrix_rejects_duplicate_netuids():
    rows = [
        ReadinessRow(netuid=9, name="A", capabilities=("agents",)),
        ReadinessRow(netuid=9, name="B", capabilities=("data",)),
    ]
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(rows)


def test_matrix_rejects_non_row_items():
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix([{"netuid": 1}])
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix("not-a-list")
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(None)


def test_matrix_rejects_string_capabilities_argument():
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(_rows(), capabilities="agents")


def test_matrix_rejects_blank_capability_argument_entries():
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(_rows(), capabilities=["agents", "  "])


def test_matrix_rejects_no_capability_columns():
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix([])
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix([ReadinessRow(netuid=1)])
    with pytest.raises(ValueError):
        build_subnet_readiness_matrix(_rows(), capabilities=[])


# --- sanitisation in rendered output ---------------------------------------------


def test_matrix_sanitises_title_name_maturity_gaps_and_capability_headers():
    title = "Readiness <b>matrix</b> | v1"
    rows = [
        ReadinessRow(
            netuid=1,
            name="Bad | Name",
            capabilities=("agents", "evil | cap"),
            maturity="beta <x>",
            gaps=("pipe | gap", "nested <tag>"),
        )
    ]
    out = build_subnet_readiness_matrix(rows, title=title)
    assert "# Readiness &lt;b&gt;matrix&lt;/b&gt; \\| v1\n" in out
    header = _table_lines(out)[0]
    assert "| agents | evil \\| cap | Overall |" in header
    # The open gaps block every capability the subnet offers, even at beta.
    assert (
        "| SN1 | Bad \\| Name | beta &lt;x&gt; | nested &lt;tag&gt;, pipe \\| gap "
        "| blocked | blocked | blocked |"
    ) in out


def test_matrix_no_raw_control_characters_survive():
    rows = [
        ReadinessRow(
            netuid=1,
            name="line1\nline2\ttab",
            capabilities=("agents",),
            maturity="beta\x07",
            gaps=("gap\r\nhere",),
        )
    ]
    out = build_subnet_readiness_matrix(rows)
    assert "line1 line2 tab" in out
    assert "beta" in out
    assert "gap here" in out
    assert "\x07" not in out
    assert "\r" not in out


def test_matrix_escaped_backslash_does_not_unescape_pipe():
    rows = [ReadinessRow(netuid=1, name="trail\\|", capabilities=("agents",), maturity="live")]
    out = build_subnet_readiness_matrix(rows)
    assert "| SN1 | trail\\\\\\| | live |" in out


# --- render_readiness_matrix_markdown alias --------------------------------------


def test_render_alias_matches_builder():
    rows = _rows()
    assert render_readiness_matrix_markdown(rows) == build_subnet_readiness_matrix(rows)
    assert render_readiness_matrix_markdown(
        rows, capabilities=["agents"], title="Alias"
    ) == build_subnet_readiness_matrix(rows, capabilities=["agents"], title="Alias")


# --- hygiene ---------------------------------------------------------------------


def test_module_uses_only_the_standard_library():
    source = Path(sys.modules[ReadinessRow.__module__].__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names
    assert "from __future__ import annotations" in source
