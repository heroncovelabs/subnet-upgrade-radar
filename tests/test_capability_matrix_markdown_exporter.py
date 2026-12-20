"""Deterministic unit tests for the capability matrix Markdown exporter."""

import ast
import copy
import inspect
import math
import random
from pathlib import Path

import pytest

from subnet_upgrade_radar import capability_matrix_markdown_exporter as mod
from subnet_upgrade_radar.capability_matrix_markdown_exporter import (
    DELIMITER_CELL,
    EMPTY_CELL,
    SUBNET_HEADER,
    TITLE,
    escape_markdown_cell,
    exportCapabilityMatrixMarkdown,
    export_capability_matrix_markdown,
    format_cell_value,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "subnet_upgrade_radar"
    / "capability_matrix_markdown_exporter.py"
)


def make_matrix():
    """A small mixed matrix with blank values and an unmentioned capability."""
    return {
        "title": "Capability matrix",
        "columns": ["compute", "inference"],
        "rows": [
            {"name": "Beta", "netuid": 2, "compute": "no", "inference": None},
            {
                "name": "Apex",
                "netuid": 1,
                "compute": "yes",
                "inference": "partial",
                "storage": "s3",
            },
        ],
    }


def make_rows():
    return [
        {"name": "Apex", "compute": "yes", "inference": "partial"},
        {"name": "Beta", "compute": "no"},
    ]


# --- public surface -----------------------------------------------------------------


def test_public_names_exist_and_are_exported():
    for name in mod.__all__:
        assert hasattr(mod, name), name
    assert "exportCapabilityMatrixMarkdown" in mod.__all__
    assert "export_capability_matrix_markdown" in mod.__all__
    assert (TITLE, EMPTY_CELL, SUBNET_HEADER, DELIMITER_CELL) == (
        "Capability matrix",
        "-",
        "Subnet",
        "---",
    )


def test_camel_case_export_is_the_snake_case_function():
    assert exportCapabilityMatrixMarkdown(make_matrix()) == export_capability_matrix_markdown(
        make_matrix()
    )
    assert exportCapabilityMatrixMarkdown({"rows": []}) == export_capability_matrix_markdown(
        {"rows": []}
    )


def test_signature_accepts_the_matrix_as_its_only_argument():
    for function in (exportCapabilityMatrixMarkdown, export_capability_matrix_markdown):
        parameters = list(inspect.signature(function).parameters.values())
        assert [parameter.name for parameter in parameters] == ["matrix"]
        assert parameters[0].default is inspect.Parameter.empty


# --- happy paths --------------------------------------------------------------------


def test_explicit_matrix_exact_output():
    expected = (
        "# Capability matrix\n"
        "\n"
        "| Subnet | compute | inference | storage |\n"
        "| --- | --- | --- | --- |\n"
        "| Apex | yes | partial | s3 |\n"
        "| Beta | no | - | - |\n"
    )
    assert exportCapabilityMatrixMarkdown(make_matrix()) == expected
    assert export_capability_matrix_markdown(make_matrix()) == expected


def test_title_defaults_and_custom_titles_are_escaped():
    assert exportCapabilityMatrixMarkdown(make_rows()).startswith("# Capability matrix\n\n")
    custom = exportCapabilityMatrixMarkdown({"title": "  Grid v2  ", "rows": make_rows()})
    assert custom.startswith("# Grid v2\n\n")
    escaped = exportCapabilityMatrixMarkdown({"title": "<b>x</b> | y", "rows": []})
    assert escaped.startswith("# &lt;b&gt;x&lt;/b&gt; \\| y\n\n")


def test_empty_matrix_renders_only_the_header_and_delimiter():
    assert exportCapabilityMatrixMarkdown({"rows": []}) == (
        "# Capability matrix\n\n| Subnet |\n| --- |\n"
    )
    assert exportCapabilityMatrixMarkdown([]) == "# Capability matrix\n\n| Subnet |\n| --- |\n"
    # Declared capabilities still produce their columns for an empty row list.
    assert exportCapabilityMatrixMarkdown({"columns": ["b", "a"], "rows": []}) == (
        "# Capability matrix\n\n| Subnet | b | a |\n| --- | --- | --- |\n"
    )


def test_declared_columns_keep_order_and_extra_capabilities_follow_sorted():
    matrix = {
        "columns": ["inference", "compute"],
        "rows": [
            {"name": "A", "compute": 1, "zeta": 2, "alpha": 3, "inference": 4},
        ],
    }
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | inference | compute | alpha | zeta |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| A | 4 | 1 | 3 | 2 |\n"
    )


def test_declared_capability_without_values_keeps_its_column():
    matrix = {"columns": ["compute", "quantum"], "rows": [{"name": "A", "compute": "yes"}]}
    assert "| Subnet | compute | quantum |\n" in exportCapabilityMatrixMarkdown(matrix)
    assert "| A | yes | - |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_capabilities_declared_under_the_capabilities_key():
    matrix = {
        "capabilities": ["b", "a"],
        "rows": [{"name": "A", "a": 1, "b": 2, "c": 3}],
    }
    assert "| Subnet | b | a | c |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_rows_list_and_plain_list_of_rows_are_equivalent():
    rows = make_rows()
    assert exportCapabilityMatrixMarkdown(rows) == exportCapabilityMatrixMarkdown({"rows": rows})
    assert exportCapabilityMatrixMarkdown(tuple(rows)) == exportCapabilityMatrixMarkdown(rows)


def test_rows_as_mapping_of_label_to_cells():
    matrix = {"rows": {"Beta": {"compute": "no"}, "Apex": {"compute": "yes", "inference": "partial"}}}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute | inference |\n"
        "| --- | --- | --- |\n"
        "| Apex | yes | partial |\n"
        "| Beta | no | - |\n"
    )


def test_values_list_with_labels():
    matrix = {"values": [{"compute": "yes"}, {"compute": "no"}], "labels": ["B", "A"]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute |\n"
        "| --- | --- |\n"
        "| A | no |\n"
        "| B | yes |\n"
    )


def test_values_without_labels_are_blank_rows():
    matrix = {"values": [{"x": 1}, {"x": 2}]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x |\n"
        "| --- | --- |\n"
        "| - | 1 |\n"
        "| - | 2 |\n"
    )


def test_column_major_mapping_with_labels():
    matrix = {"compute": ["yes", "no"], "inference": ["partial", None], "labels": ["B", "A"]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute | inference |\n"
        "| --- | --- | --- |\n"
        "| A | no | - |\n"
        "| B | yes | partial |\n"
    )


def test_column_major_without_labels_renders_blank_labels():
    assert exportCapabilityMatrixMarkdown({"x": [1, 2], "y": [3, 4]}) == (
        "# Capability matrix\n\n"
        "| Subnet | x | y |\n"
        "| --- | --- | --- |\n"
        "| - | 1 | 3 |\n"
        "| - | 2 | 4 |\n"
    )


def test_column_major_labels_accept_none_for_blank_labels():
    matrix = {"x": [1, 2], "labels": [None, "B"]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x |\n"
        "| --- | --- |\n"
        "| - | 1 |\n"
        "| B | 2 |\n"
    )


def test_column_major_declared_columns_order_and_add_empty_columns():
    matrix = {"columns": ["y", "z"], "x": [1, 2], "y": [3, 4]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | y | z | x |\n"
        "| --- | --- | --- | --- |\n"
        "| - | 3 | - | 1 |\n"
        "| - | 4 | - | 2 |\n"
    )


def test_row_may_be_a_label_and_cells_pair():
    matrix = {"rows": [["B", {"x": 2}], ("A", {"x": 1})]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x |\n"
        "| --- | --- |\n"
        "| A | 1 |\n"
        "| B | 2 |\n"
    )


def test_cells_may_be_a_list_of_pairs():
    matrix = {"rows": [{"name": "A", "cells": [["y", 2], ["x", 1]]}]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x | y |\n"
        "| --- | --- | --- |\n"
        "| A | 1 | 2 |\n"
    )


def test_capabilities_list_marks_capabilities_without_a_value():
    matrix = {"rows": [{"name": "A", "capabilities": ["x", "y"]}]}
    assert "| A | - | - |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_direct_row_values_beat_cells_and_cells_beat_capability_lists():
    matrix = {
        "rows": [
            {
                "name": "A",
                "x": "direct",
                "cells": {"x": "nested", "y": "nested"},
                "capabilities": ["y", "z"],
            }
        ]
    }
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x | y | z |\n"
        "| --- | --- | --- | --- |\n"
        "| A | direct | nested | - |\n"
    )


# --- labels -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "label"),
    [
        ({"name": "Apex", "x": 1}, "Apex"),
        ({"subnet": "SN5", "x": 1}, "SN5"),
        ({"title": "Title label", "x": 1}, "Title label"),
        ({"label": "Label value", "x": 1}, "Label value"),
        ({"netuid": 7, "x": 1}, "SN7"),
        ({"netuid": " 7 ", "x": 1}, "SN7"),
        ({"netuid": "SN9", "x": 1}, "SN9"),
        ({"netuid": "sn9", "x": 1}, "SN9"),
        ({"netuid": 0, "x": 1}, "SN0"),
        ({"netuid": 65535, "x": 1}, "SN65535"),
        ({"name": "Name", "subnet": "Subnet", "title": "Title", "x": 1}, "Name"),
        ({"subnet": "Subnet", "title": "Title", "x": 1}, "Subnet"),
        ({"title": "Title", "label": "Label", "x": 1}, "Title"),
        ({"name": 3.0, "x": 1}, "3"),
        ({"x": 1}, "-"),
    ],
)
def test_row_labels(row, label):
    lines = exportCapabilityMatrixMarkdown({"rows": [row]}).splitlines()
    assert lines[-1] == f"| {label} | 1 |"


def test_rows_sort_by_label_in_code_point_order_and_keep_duplicates():
    rows = [
        {"name": "b", "x": 1},
        {"name": "B", "x": 2},
        {"name": "10", "x": 3},
        {"name": "2", "x": 4},
        {"name": "a", "x": 5},
        {"name": "A", "x": 6},
        {"name": "A", "x": 7},
        {"name": "AA", "x": 8},
    ]
    body = exportCapabilityMatrixMarkdown(rows).splitlines()[4:]
    assert body == [
        "| 10 | 3 |",
        "| 2 | 4 |",
        "| A | 6 |",
        "| A | 7 |",
        "| AA | 8 |",
        "| B | 2 |",
        "| a | 5 |",
        "| b | 1 |",
    ]


def test_a_row_without_any_capability_still_appears():
    matrix = {"rows": [{"name": "Empty"}, {"name": "Full", "x": 1}]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | x |\n"
        "| --- | --- |\n"
        "| Empty | - |\n"
        "| Full | 1 |\n"
    )


# --- escaping and values --------------------------------------------------------------


def test_cell_content_is_escaped_for_markdown_tables():
    matrix = {"rows": [{"name": "a|b", "cells": {"c<d>": "e\\f|g<h>i"}}]}
    out = exportCapabilityMatrixMarkdown(matrix)
    assert "| a\\|b | e\\\\f\\|g&lt;h&gt;i |\n" in out
    assert "| Subnet | c&lt;d&gt; |\n" in out
    assert "<d>" not in out and "<h>" not in out


def test_whitespace_and_control_characters_collapse_to_single_spaces():
    matrix = {"rows": [{"name": "A\tB\nC", "x": " 1\r\n2\x00\x7f "}]}
    out = exportCapabilityMatrixMarkdown(matrix)
    assert "| A B C | 1 2 |\n" in out
    assert "\t" not in out and "\r" not in out and "\x00" not in out and "\x7f" not in out


def test_blank_and_none_cells_render_as_dash():
    matrix = {"rows": [{"name": "A", "x": None, "y": "", "z": "   "}]}
    assert "| A | - | - | - |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_booleans_numbers_lists_and_mappings_are_rendered_as_text():
    matrix = {
        "rows": [
            {
                "name": "R",
                "flag": True,
                "off": False,
                "whole": 3.0,
                "frac": 3.5,
                "tiny": 1e-7,
                "big": 1e20,
                "negzero": -0.0,
                "nan": math.nan,
                "inf": float("inf"),
                "values_list": [1, 2, 3],
                "meta": {"z": 1, "a": 2},
            }
        ]
    }
    out = exportCapabilityMatrixMarkdown(matrix)
    assert (
        "| R | 100000000000000000000 | yes | 3.5 | inf | a: 2; z: 1 | nan | 0 | no "
        "| 0.0000001 | 1, 2, 3 | 3 |\n"
    ) in out
    assert "e+" not in out and "e-" not in out


def test_large_integers_are_rendered_exactly():
    assert format_cell_value(123456789012345678901234567890) == "123456789012345678901234567890"
    assert format_cell_value(10**20) == "1" + "0" * 20


def test_nested_list_and_mapping_values_are_flattened():
    matrix = {"rows": [{"name": "A", "x": {"k": [1, None, 2.0]}, "y": [[1], [2, 3]]}]}
    assert "| A | k: 1, 2 | 1, 2, 3 |\n" in exportCapabilityMatrixMarkdown(matrix)


# --- statement columns -----------------------------------------------------------------


def test_statement_column_maps_the_rows_own_value():
    matrix = {
        "rows": [
            {"name": "A", "compute": "yes", "tier": "raw"},
            {"name": "B", "compute": "no"},
            {"name": "C", "compute": "YES"},
        ],
        "columns": ["compute", {"tier": {"yes": "fast", "no": "slow"}, "of": "compute"}],
    }
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute | tier |\n"
        "| --- | --- | --- |\n"
        "| A | yes | fast |\n"
        "| B | no | slow |\n"
        "| C | YES | fast |\n"
    )


def test_statement_without_lookup_key_uses_the_rows_value_directly():
    matrix = {
        "rows": [{"name": "A", "compute": "yes"}, {"name": "B", "compute": "partial"}],
        "columns": [{"compute": {"yes": "supported", "partial": "partial"}}],
    }
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute |\n"
        "| --- | --- |\n"
        "| A | supported |\n"
        "| B | partial |\n"
    )


def test_threshold_statement_picks_the_first_reached_threshold():
    matrix = {
        "rows": [
            {"name": "A", "score": 95},
            {"name": "B", "score": 50},
            {"name": "C", "score": 49.9},
            {"name": "D", "score": "many"},
        ],
        "columns": [{"score": [[90, "high"], [50, "medium"], [40, "low"]]}],
    }
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | score |\n"
        "| --- | --- |\n"
        "| A | high |\n"
        "| B | medium |\n"
        "| C | low |\n"
        "| D | - |\n"
    )


def test_threshold_statement_without_reached_threshold_renders_blank():
    matrix = {"rows": [{"name": "A", "score": 10}], "columns": [{"score": [[90, "high"]]}]}
    assert "| A | - |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_statement_values_render_numbers_and_none():
    matrix = {
        "rows": [{"name": "A", "x": "one"}, {"name": "B", "x": "two"}],
        "columns": [{"x": {"one": 1.0, "two": None}}],
    }
    assert "| A | 1 |\n| B | - |\n" in exportCapabilityMatrixMarkdown(matrix)


def test_statement_columns_replace_the_plain_column():
    matrix = {"rows": [{"name": "A", "compute": "yes", "extra": "x"}], "columns": [{"compute": {"yes": "OK"}}]}
    assert exportCapabilityMatrixMarkdown(matrix) == (
        "# Capability matrix\n\n"
        "| Subnet | compute | extra |\n"
        "| --- | --- | --- |\n"
        "| A | OK | x |\n"
    )


# --- determinism and immutability --------------------------------------------------------


def test_output_is_independent_of_row_order_and_key_insertion_order():
    matrix = make_matrix()
    reordered = copy.deepcopy(matrix)
    reordered["rows"].reverse()
    reversed_keys = {"rows": [], "columns": ["compute", "inference"], "title": matrix["title"]}
    for row in reordered["rows"]:
        reversed_keys["rows"].append(dict(reversed(list(row.items()))))
    first = exportCapabilityMatrixMarkdown(matrix)
    assert first == exportCapabilityMatrixMarkdown(reordered)
    assert first == exportCapabilityMatrixMarkdown(reversed_keys)


def test_output_is_independent_of_matrix_shuffles():
    rows = [{"name": f"S{i}", "compute": i % 2 == 0, "inference": "partial" if i % 3 else None}
            for i in range(30)]
    outputs = set()
    for seed in range(10):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        outputs.add(exportCapabilityMatrixMarkdown({"rows": shuffled, "columns": ["inference", "compute"]}))
    assert len(outputs) == 1


def test_column_major_key_order_does_not_change_the_output():
    one = {"x": [1, 2], "y": ["a", "b"], "labels": ["B", "A"]}
    two = {"labels": ["B", "A"], "y": ["a", "b"], "x": [1, 2]}
    assert exportCapabilityMatrixMarkdown(one) == exportCapabilityMatrixMarkdown(two)


def test_export_never_mutates_the_input():
    matrix = make_matrix()
    before = copy.deepcopy(matrix)
    exportCapabilityMatrixMarkdown(matrix)
    exportCapabilityMatrixMarkdown(matrix["rows"])
    assert matrix == before


def test_repeated_exports_are_identical():
    matrix = make_matrix()
    assert [exportCapabilityMatrixMarkdown(matrix) for _ in range(5)] == [
        exportCapabilityMatrixMarkdown(matrix)
    ] * 5


def test_output_structure_invariants():
    out = exportCapabilityMatrixMarkdown(make_matrix())
    assert out.endswith("\n") and not out.endswith("\n\n")
    assert out.count("\n\n") == 1
    lines = out.splitlines()
    assert lines[0] == "# Capability matrix"
    assert lines[1] == ""
    assert lines[2] == "| Subnet | compute | inference | storage |"
    assert lines[3] == "| --- | --- | --- | --- |"
    for line in lines[2:]:
        assert line.startswith("| ") and line.endswith(" |")
        assert line.replace("\\|", "").count("|") == 5


# --- helper functions ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "-"),
        ("", "-"),
        ("   ", "-"),
        ("a", "a"),
        (" a | b ", "a \\| b"),
        ("<x>\\y", "&lt;x&gt;\\\\y"),
        (5, "5"),
        ("line\nbreak", "line break"),
    ],
)
def test_escape_markdown_cell(value, expected):
    assert escape_markdown_cell(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("", ""),
        ("  a\n b ", "a b"),
        (True, "yes"),
        (False, "no"),
        (3.0, "3"),
        (3.25, "3.25"),
        (-0.0, "0"),
        ([1, None, 2], "1, 2"),
        ({"b": 1, "a": 2}, "a: 2; b: 1"),
    ],
)
def test_format_cell_value(value, expected):
    assert format_cell_value(value) == expected


# --- invalid input ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "matrix",
    [None, 1, 3.5, "matrix", b"matrix", object(), {"foo": 1}, {"title": "only"}, {"rows": 3},
     {"rows": "abc"}, {"rows": {"A": 1}}, {"rows": [1]}, {"rows": [object()]},
     {"rows": ["A", {"x": 1}]}, {"values": "abc"}, {"values": [1]},
     {"x": [1, 2], "y": [1]},
     {"rows": [{"name": "a", "x": 1}], "values": [{"x": 2}]},
     {"rows": [{"name": "a", "x": 1}], "columns": "x"},
     {"rows": [{"name": "a", "x": 1}], "columns": 5},
     {"rows": [{"name": "a", "x": 1}], "columns": ["x", "x"]},
     {"rows": [{"name": "a", "x": 1}], "columns": ["x", {"x": {"a": "b"}}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": "notamap"}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": {"a": "b"}, "y": {"c": "d"}}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": {"a": object()}}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": {True: "t"}}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": []}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": [["t", "text"]]}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": [[True, "t"]]}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": [[1]]}]},
     {"rows": [{"name": "a", "x": 1}], "columns": [{"x": True}]},
     {"rows": [{"name": "a", "cells": {"x": object()}}]},
     {"rows": [{"name": "a", "cells": {1: "x"}}]},
     {"rows": [{"name": "a", "cells": {"": "x"}}]},
     {"rows": [{"name": "a", "cells": {"  ": "x"}}]},
     {"rows": [{"name": "a", "cells": 5}]},
     {"rows": [{"name": "a", "cells": [["x"]]}]},
     {"rows": [{"name": "a", "cells": [["x", 1, 2]]}]},
     {"rows": [{"name": "a", "capabilities": "x"}]},
     {"rows": [{"name": "a", "capabilities": [1]}]},
     {"rows": [{"name": "a", 5: 1}]},
     {"rows": [{"name": "a", "x": {"1": object()}}]},
     {"rows": [{"name": "a", "x": {1: "v"}}]},
     {"rows": [{"name": "a", "x": {None: "v"}}]},
     {"rows": [{"name": "a", "netuid": True}]},
     {"rows": [{"name": "a", "netuid": -1}]},
     {"rows": [{"name": "a", "netuid": 65536}]},
     {"rows": [{"netuid": 1.5}]},
     {"rows": [{"netuid": "seven"}]},
     {"rows": [{"netuid": "SNx"}]},
     {"rows": [{"name": True}]},
     {"rows": [{"subnet": True}]},
     {"rows": [{"name": "a", "embed": [object()]}]},
     {"rows": [{"name": "a", "embed": {"k": [object()]}}]},
     {"rows": [{"name": "a", "embed": [1, [2, object()]]}]},
     {"values": [{"x": 1}], "labels": ["a", "b"]},
     {"values": [{"x": 1}], "labels": "a"},
     {"values": [{"x": 1}], "labels": 5},
     {"x": [1], "labels": ["a", "b"]},
     {"x": [1], "labels": "a"},
     {"x": [1], "labels": 5},
     {"rows": [], "title": ""},
     {"rows": [], "title": "   "},
     {"rows": [], "title": 3},
     {"rows": [], "title": None}],
)
def test_invalid_matrices_raise_value_error(matrix):
    with pytest.raises(ValueError):
        exportCapabilityMatrixMarkdown(matrix)


def test_invalid_statement_mapping_key_and_row_label_are_reported():
    with pytest.raises(ValueError, match="keys must be strings or numbers"):
        export_capability_matrix_markdown(
            {"rows": [{"name": "a", "x": 1}], "columns": [{"x": {None: "t"}}]}
        )
    with pytest.raises(ValueError, match="must be a string or number"):
        export_capability_matrix_markdown({"rows": [{"name": True}]})


def test_labels_must_match_values_and_have_one_entry_per_row():
    with pytest.raises(ValueError, match="one label per row"):
        export_capability_matrix_markdown({"x": [1, 2], "labels": [None] * 3})
    with pytest.raises(ValueError, match="one label per row"):
        export_capability_matrix_markdown({"x": [1, 2], "labels": "abcd"})


def test_column_major_value_lists_must_have_equal_lengths():
    with pytest.raises(ValueError, match="same number of values"):
        export_capability_matrix_markdown({"x": [1, 2], "y": [1]})


def test_values_items_must_be_capability_mappings():
    with pytest.raises(ValueError, match="must be a mapping of capabilities"):
        export_capability_matrix_markdown({"values": [1], "labels": ["A"]})


# --- stdlib only -----------------------------------------------------------------------------


def test_module_imports_only_stdlib():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pytest.fail("module must not import sibling package modules")
            if node.module:
                modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "math", "collections", "decimal", "typing"}, modules
