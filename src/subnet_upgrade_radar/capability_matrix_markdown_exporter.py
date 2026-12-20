"""Deterministic Markdown export of a capability matrix (pure Python stdlib).

A *capability matrix* says which capabilities each subnet offers.  The export
is pure and reproducible: only the standard library is used, the clock is
never read, and equal matrices always give byte-identical Markdown whatever
order their rows, columns or values were supplied in.

Accepted input
--------------
The explicit shape is a mapping with ``columns`` and ``rows``::

    {
        "title": "Capability matrix",              # rendered as "# <title>"
        "columns": ["compute", "inference"],       # capability order, or statements
        "rows": [
            {
                "name": "Apex",                    # label: name, subnet, title, label,
                "score": 80,                       # capability values directly on the row,
                "cells": {"compute": "yes"},       # or under "cells" (mapping or pairs),
                "capabilities": ["inference"],     # or listed without a value,
            },
            ["Beta", {"compute": "no"}],           # or a [label, {capability: value}] pair
        ],
    }

A row without a label is called after its ``netuid`` (``"SN<netuid>"``) or
is blank (an unlabelled row renders as ``"-"``).  Besides the explicit
mapping above, these shapes are accepted::

    {"rows": [{"netuid": 1, "compute": "yes"}, ...]}        # a list of rows
    {"rows": {"Apex": {"compute": "yes"}, ...}}             # rows keyed by label
    {"values": [{"compute": "yes"}, ...], "labels": [...]}  # rows by value
    [{"name": "Apex", "compute": "yes"}, ...]               # the matrix itself

Compact column-major input is accepted too: a mapping of
``{capability: [values...], "labels": [...]}``, one value per row (equal
lengths required; ``labels`` optional and may hold ``None`` for a blank
label).  A declared ``columns`` / ``capabilities`` list fixes the column
order and names the leading columns; capabilities a row mentions but the
list does not declare follow in sorted order.  A declared capability that no
row mentions still gets its column, filled with ``"-"``.

Statement columns
-----------------
A column may instead be a statement mapping a capability's value to text::

    {"columns": ["compute", {"tier": {"yes": "fast", "no": "slow"}}], ...}
    {"columns": [{"tier": {"yes": "fast", "no": "slow"}, "of": "compute"}], ...}
    {"columns": [{"score": [[90, "high"], [50, "medium"], [0, "low"]]}], ...}

* ``{column: {value: text}}`` reads the row's own value for ``column`` (or
  the capability named by an extra ``"of": "<capability>"`` key) and renders
  the mapped text; matching is case-insensitive and an unmentioned value
  renders as ``"-"``.
* ``{column: [[threshold, text], ...]}`` compares a numeric value with the
  thresholds in order and renders the text of the first threshold the value
  reaches; a non-numeric value renders as ``"-"``.  For example
  ``[[90, "high"], [50, "medium"]]`` turns 95 into ``"high"`` and 40 into
  ``"-"``.
* A statement column is rendered instead of a plain column of the same name,
  so the lookup value is only shown through the mapped text.

The table
---------
* The first column is the row label.  The header is
  ``| Subnet | <capability> | ... |`` and the delimiter row is
  ``| --- | --- | ... |``; a ``title`` renders as ``# <title>`` above the
  table (default :data:`TITLE`).
* Rows are sorted by label in plain code-point order (``"1"``, ``"10"``,
  ``"2"``; upper case before lower case; shorter first).  Rows with equal
  labels are both kept, in input order.  Rows are never padded beyond the
  header width.
* Labels, headers and values are flattened to a single line (control
  characters and whitespace runs become one space); backslashes are doubled,
  pipes become ``\\|`` and angle brackets become ``&lt;``/``&gt;``.  Booleans
  render as ``yes``/``no``; numbers as plain decimals, never in scientific
  notation and without a trailing ``.0``; lists are joined with ``", "``;
  mappings as ``"key: value; ..."`` sorted by key.  ``None`` and blank
  strings render as ``"-"``.  The heading is escaped the same way.
* The text ends with a single trailing newline.  The input is never mutated.

Malformed input raises ``ValueError``: a ``netuid`` that is not an integer
in ``0..65535``, a non-string or blank capability name, a cell that is not a
scalar, list or mapping, a column-major mapping whose value lists differ in
length, a statement that is not a mapping or threshold list, a non-string
``title``, duplicate declared columns, and a mapping that fits none of the
shapes above.

:func:`export_capability_matrix_markdown` is the snake_case name and
:func:`exportCapabilityMatrixMarkdown` the camelCase alias.  Both take
the same argument and return the same text.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any

__all__ = [
    "DELIMITER_CELL",
    "EMPTY_CELL",
    "SUBNET_HEADER",
    "TITLE",
    "escape_markdown_cell",
    "exportCapabilityMatrixMarkdown",
    "export_capability_matrix_markdown",
    "format_cell_value",
]

TITLE = "Capability matrix"
EMPTY_CELL = "-"
SUBNET_HEADER = "Subnet"
DELIMITER_CELL = "---"

_ROW_KEYS = frozenset({"netuid", "subnet", "name", "label", "title", "cells"})
_ROW_LIST_KEYS = ("capabilities", "features", "items")
_MAPPING_KEYS = frozenset({"title", "columns", "labels", "values", "rows"})


def _flatten(text: str) -> str:
    """Collapse every run of whitespace (including controls) into one space."""
    cleaned = "".join(" " if not char.isprintable() else char for char in text)
    return " ".join(cleaned.split())


def _escape(text: str) -> str:
    """Escape flattened text for a Markdown table cell."""
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("<", "&lt;").replace(">", "&gt;")


def escape_markdown_cell(value: object) -> str:
    """Return ``value`` as a single-line, table-safe Markdown cell.

    ``None`` and blank text become ``"-"``.  Whitespace runs and control
    characters become single spaces, backslashes are doubled before pipes are
    escaped as ``\\|``, and angle brackets become ``&lt;``/``&gt;`` so a value
    can never break the table or inject raw HTML.
    """
    if value is None:
        return EMPTY_CELL
    text = _flatten(str(value))
    return _escape(text) if text else EMPTY_CELL


def _plain_number(value: int | float) -> str:
    """Exact plain-decimal text of ``value``: no exponent and no trailing ``.0``."""
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    if value == 0:
        return "0"
    text = format(Decimal(repr(value)), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def format_cell_value(value: object, where: str = "cell") -> str:
    """Return the unescaped single-line text of a validated cell value.

    ``None`` and blank text give ``""``; booleans give ``yes``/``no``; numbers
    give plain decimal text; lists are joined with ``", "`` and mappings as
    ``"key: value; ..."`` sorted by key.  Anything else raises ``ValueError``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return _flatten(value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return _plain_number(value)
    if isinstance(value, Mapping):
        pairs = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where}: mapping keys must be strings")
            pairs.append((_flatten(key), format_cell_value(item, where) or EMPTY_CELL))
        return "; ".join(f"{name}: {text}" for name, text in sorted(pairs))
    if isinstance(value, (list, tuple)):
        parts = [format_cell_value(item, where) for item in value]
        return ", ".join(part for part in parts if part)
    raise ValueError(f"{where}: cell must be a string, number, boolean, list, mapping or None")


def _label_text(value: object, where: str) -> str:
    """Flatten a validated row label."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _plain_number(value)
    if isinstance(value, str):
        return _flatten(value)
    raise ValueError(f"{where} must be a string or number, got {type(value).__name__}")


def _netuid(value: object, where: str) -> int:
    """Validate a subnet id: an integer (or integer string) in ``0..65535``."""
    if isinstance(value, bool):
        raise ValueError(f"{where}: netuid must be an integer in 0..65535")
    if isinstance(value, str):
        text = _flatten(value)
        if text.upper().startswith("SN"):
            text = text[2:]
        if not (text.isascii() and text.isdigit()):
            raise ValueError(f"{where}: netuid must be an integer in 0..65535")
        value = int(text)
    if not isinstance(value, int) or not 0 <= value <= 65535:
        raise ValueError(f"{where}: netuid must be an integer in 0..65535")
    return value


def _capability_name(value: object, where: str = "capability") -> str:
    """Flatten a validated capability name."""
    if not isinstance(value, str):
        raise ValueError(f"{where} names must be strings, got {type(value).__name__}")
    name = _flatten(value)
    if not name:
        raise ValueError(f"{where} names must be non-empty strings")
    return name


def _row_label(row: Mapping[str, Any], where: str) -> str:
    """Label of a row mapping: ``name``, ``subnet``, ``title``, ``label`` or ``SN<netuid>``.

    A ``netuid`` that is present is validated even when another field supplies
    the label, so a malformed subnet id can never pass silently.
    """
    netuid = None if row.get("netuid") is None else _netuid(row["netuid"], where)
    for key in ("name", "subnet", "title", "label"):
        if row.get(key) is not None:
            if isinstance(row[key], bool):
                raise ValueError(f"{where}: {key} must be a string or number")
            return _label_text(row[key], f"{where} {key}")
    if netuid is not None:
        return f"SN{netuid}"
    return ""


def _row_cells(row: Mapping[str, Any], where: str) -> dict[str, str]:
    """Capability values carried by a row mapping.

    A value written directly on the row wins over ``"cells"``, which wins
    over a capability that ``"capabilities"`` only lists (no value).
    """
    direct: dict[str, str] = {}
    for key, value in row.items():
        if not isinstance(key, str):
            raise ValueError(f"{where}: row keys must be strings, got {type(key).__name__}")
        if key in _ROW_KEYS or key in _ROW_LIST_KEYS:
            continue
        name = _capability_name(key, f"{where} capability")
        direct[name] = format_cell_value(value, f"{where} {name}")

    nested: dict[str, str] = {}
    raw = row.get("cells")
    if raw is not None:
        if isinstance(raw, Mapping):
            pairs: Iterable[Any] = list(raw.items())
        elif isinstance(raw, (list, tuple)):
            pairs = []
            for pair in raw:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"{where}: cells entries must be [capability, value] pairs")
                pairs.append((pair[0], pair[1]))
        else:
            raise ValueError(
                f"{where}: cells must be a mapping or a list of [capability, value] pairs"
            )
        for name, value in pairs:
            key = _capability_name(name, f"{where} capability")
            nested[key] = format_cell_value(value, f"{where} {key}")

    listed: dict[str, str] = {}
    for list_key in _ROW_LIST_KEYS:
        listed_value = row.get(list_key)
        if listed_value is None:
            continue
        if isinstance(listed_value, (str, bytes, Mapping)) or not isinstance(listed_value, Iterable):
            raise ValueError(f"{where}: {list_key} must be a list of capability names")
        for item in listed_value:
            listed.setdefault(_capability_name(item, f"{where} {list_key}"), "")

    cells = {**listed, **nested, **direct}
    return dict(sorted(cells.items()))


def _parse_row(row: object, where: str) -> tuple[str, dict[str, str]]:
    """Normalise a row given as a mapping or a ``[label, {capability: value}]`` pair."""
    if isinstance(row, Mapping):
        return _row_label(row, where), _row_cells(row, where)
    if isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[1], Mapping):
        label = _label_text(row[0], f"{where} label")
        cells = {
            _capability_name(name, f"{where} capability"): format_cell_value(value, f"{where} {name}")
            for name, value in row[1].items()
        }
        return label, cells
    raise ValueError(f"{where}: each row must be a mapping or a [label, {{capability: value}}] pair")


def _is_value_column(value: object) -> bool:
    """Whether a mapping value can be a column of per-row values."""
    return isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes))


def _labels_list(value: object, count: int, where: str) -> list[str]:
    if value is None:
        return [""] * count
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{where} must be a list with one label per row")
    labels = list(value)
    if len(labels) != count:
        raise ValueError(f"{where} must have one label per row")
    return [_label_text(label, where) for label in labels]


def _statement_rule(value: object, name: str) -> dict[str, Any]:
    """Normalise a statement: a ``{value: text}`` mapping or a threshold list.

    * mapping: the row's value (as lower-cased text) is looked up; a value
      the mapping does not mention renders as an empty cell;
    * list of ``[threshold, text]`` pairs, tried in the order given: the
      first pair with ``value >= threshold`` gives the text; a value that is
      not numeric or reaches no threshold renders as an empty cell.
    """
    if isinstance(value, Mapping):
        mapping: dict[str, str] = {}
        for key, text in value.items():
            if isinstance(key, bool) or not isinstance(key, (str, int, float)):
                raise ValueError(f"column statement {name!r} keys must be strings or numbers")
            rendered = _statement_text(text, name)
            mapping[_label_text(key, name).lower()] = rendered
        return {"kind": "map", "map": mapping}
    if isinstance(value, (list, tuple)):
        thresholds = []
        for pair in value:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"column statement {name!r} thresholds must be [number, text] pairs")
            threshold, text = pair
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"column statement {name!r} thresholds must be numbers")
            thresholds.append((float(threshold), _statement_text(text, name)))
        if not thresholds:
            raise ValueError(f"column statement {name!r} must have at least one threshold")
        return {"kind": "thresholds", "thresholds": thresholds}
    raise ValueError(f"column statement {name!r} must map values to text or list thresholds")


def _statement_text(text: object, name: str) -> str:
    if text is None:
        return ""
    if isinstance(text, bool):
        raise ValueError(f"column statement {name!r} values must be strings or None")
    if isinstance(text, (int, float)):
        return _plain_number(text)
    if isinstance(text, str):
        return _flatten(text)
    raise ValueError(f"column statement {name!r} values must be strings or None")


def _declared_columns(
    value: object,
) -> tuple[list[str], dict[str, tuple[str | None, dict[str, Any]]]]:
    """Parse declared columns: plain capability names plus statement columns.

    A column is a capability name, or a statement ``{column: rule}`` optionally
    with a lookup capability named by an ``"of": "<capability>"`` key.
    """
    if value is None:
        return [], {}
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError("'columns' must be a list of capability names or statements")
    names: list[str] = []
    statements: dict[str, tuple[str | None, dict[str, Any]]] = {}
    for entry in value:
        if entry is None:
            continue
        if isinstance(entry, Mapping):
            target: object = None
            pairs: list[tuple[object, object]] = []
            for key, rule in entry.items():
                if isinstance(key, str) and _flatten(key).lower() == "of":
                    target = rule
                else:
                    pairs.append((key, rule))
            if len(pairs) != 1:
                raise ValueError("a column statement must name exactly one column")
            raw_name, rule = pairs[0]
            name = _capability_name(raw_name, "column")
            if name in names:
                raise ValueError(f"duplicate column: {name}")
            lookup = None if target is None else _capability_name(target, "column")
            statements[name] = (lookup, _statement_rule(rule, name))
            names.append(name)
            continue
        name = _capability_name(entry, "column")
        if name in names:
            raise ValueError(f"duplicate column: {name}")
        names.append(name)
    return names, statements


def _title_of(matrix: object) -> str:
    if isinstance(matrix, Mapping):
        title = matrix.get("title", TITLE)
    else:
        title = TITLE
    if not isinstance(title, str):
        raise ValueError("title must be a string")
    heading = _flatten(title)
    if not heading:
        raise ValueError("title must not be blank")
    return heading


def _render(
    heading: str,
    columns: list[str],
    rows: list[tuple[str, dict[str, str]]],
) -> str:
    """Render the header, delimiter and sorted rows as Markdown text."""
    header = [SUBNET_HEADER, *(_escape(name) for name in columns)]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join([DELIMITER_CELL] * len(header)) + " |")
    for label, cells in sorted(rows, key=lambda row: row[0].encode("utf-8")):
        rendered = [_escape(label) if label else EMPTY_CELL]
        for name in columns:
            text = cells.get(name, "")
            rendered.append(_escape(text) if text else EMPTY_CELL)
        lines.append("| " + " | ".join(rendered) + " |")
    return f"# {_escape(heading)}\n\n" + "\n".join(lines) + "\n"


def _column_major(matrix: Mapping[str, Any], keys: list[str]) -> list[tuple[str, dict[str, str]]]:
    """Rows of a ``{capability: [values...], "labels": [...]}`` mapping."""
    columns: dict[str, list[Any]] = {}
    for key in keys:
        value = matrix[key]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"column {key!r} must be a list with one value per row")
        columns[_capability_name(key, "column")] = list(value)
    lengths = {len(values) for values in columns.values()}
    if len(lengths) > 1:
        raise ValueError("every capability column must list the same number of values")
    count = lengths.pop() if lengths else 0
    labels = _labels_list(matrix.get("labels"), count, "'labels'")
    rows: list[tuple[str, dict[str, str]]] = []
    for position in range(count):
        cells = {
            name: format_cell_value(values[position], f"column {name!r} row {position}")
            for name, values in columns.items()
        }
        rows.append((labels[position], cells))
    return rows


def _row_mapping(matrix: Mapping[str, Any], value: Mapping[Any, Any]) -> list[tuple[str, dict[str, str]]]:
    """Rows of a ``{label: {capability: value}}`` mapping."""
    rows: list[tuple[str, dict[str, str]]] = []
    for key, cells in value.items():
        if not isinstance(cells, Mapping):
            raise ValueError(f"row {key!r} must be a mapping of capabilities")
        label = _label_text(key, "row label")
        rendered = {
            _capability_name(name, f"row {label!r}"): format_cell_value(item, f"row {label!r}")
            for name, item in cells.items()
        }
        rows.append((label, rendered))
    return rows


def export_capability_matrix_markdown(matrix: object) -> str:
    """Return the capability matrix ``matrix`` as deterministic Markdown text.

    ``matrix`` is a mapping or a list of row mappings/pairs (see the module
    docstring); malformed input raises ``ValueError``.  The result is
    ``# <title>``, a blank line, one pipe table -- the ``| Subnet | ... |``
    header, the ``| --- | ... |`` delimiter and the rows -- and a single
    trailing newline.  The input is never mutated.
    """
    heading = _title_of(matrix)
    declared: list[str] = []
    statements: dict[str, tuple[str | None, dict[str, str]]] = {}
    rows: list[tuple[str, dict[str, str]]] = []

    if isinstance(matrix, Mapping):
        if matrix.get("columns") is not None and matrix.get("capabilities") is not None:
            first, first_rules = _declared_columns(matrix.get("columns"))
            extra, extra_rules = _declared_columns(matrix.get("capabilities"))
            declared = first + [name for name in extra if name not in first]
            statements = {**extra_rules, **first_rules}
        else:
            declared, statements = _declared_columns(
                matrix.get("columns", matrix.get("capabilities"))
            )
        declared = [name for name in declared if name not in statements]

        value_keys = sorted(
            key
            for key in matrix
            if isinstance(key, str)
            and key not in _MAPPING_KEYS
            and _is_value_column(matrix[key])
        )
        row_source = False
        if "rows" in matrix:
            raw_rows = matrix["rows"]
            if isinstance(raw_rows, Mapping):
                rows = _row_mapping(matrix, raw_rows)
            elif isinstance(raw_rows, (list, tuple)) and not isinstance(raw_rows, (str, bytes)):
                rows = [_parse_row(row, f"row {index}") for index, row in enumerate(raw_rows)]
            else:
                raise ValueError("'rows' must be a list of rows or a {label: cells} mapping")
            row_source = True
        if "values" in matrix:
            if row_source:
                raise ValueError("give rows either as 'rows' or as 'values', not both")
            rows = _values_mapping(matrix)
            row_source = True
        if not row_source:
            if not value_keys:
                raise ValueError(
                    "matrix mapping must hold 'rows' or capability columns of equal-length value lists"
                )
            rows = _column_major(matrix, value_keys)
    elif isinstance(matrix, (list, tuple)):
        rows = [_parse_row(row, f"row {index}") for index, row in enumerate(matrix)]
    else:
        raise ValueError("matrix must be a mapping or a list of rows")

    mentioned: set[str] = set()
    for _label, cells in rows:
        mentioned.update(cells)
    columns = _resolve_columns(declared, mentioned)
    for name in sorted(statements):
        if name not in columns:
            columns.append(name)
    rows = _apply_statements(rows, statements)
    return _render(heading, columns, rows)


def _values_mapping(matrix: Mapping[str, Any]) -> list[tuple[str, dict[str, str]]]:
    values = matrix["values"]
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("'values' must be a list of {capability: value} mappings")
    values = list(values)
    labels = matrix.get("labels")
    if labels is not None:
        if isinstance(labels, (str, bytes, Mapping)) or not isinstance(labels, Iterable):
            raise ValueError("'labels' must be a list")
        labels = list(labels)
        if len(labels) != len(values):
            raise ValueError("'labels' must have one entry per row of 'values'")
    rows = []
    for position, value in enumerate(values):
        if not isinstance(value, Mapping):
            raise ValueError(f"values[{position}] must be a mapping of capabilities")
        label = "" if labels is None else _label_text(labels[position], "label")
        cells = {
            _capability_name(name, f"values[{position}]"): format_cell_value(item, f"values[{position}] {name}")
            for name, item in value.items()
        }
        rows.append((label, cells))
    return rows


def _resolve_columns(declared: list[str], mentioned: set[str]) -> list[str]:
    """Declared columns in order, then every other capability in stable order."""
    columns: list[str] = []
    for name in declared:
        if name not in columns:
            columns.append(name)
    for name in sorted(mentioned - set(columns)):
        columns.append(name)
    return columns


def _apply_statements(
    rows: list[tuple[str, dict[str, str]]],
    statements: dict[str, tuple[str | None, dict[str, Any]]],
) -> list[tuple[str, dict[str, str]]]:
    """Render each statement column from the row's value of its lookup capability.

    The lookup capability is named by the statement's ``"of"`` key, or is the
    column's own capability.  A value with no mapping or threshold renders as
    an empty cell (``"-"`` in the table).  The raw cell text is matched first
    (case-insensitively for mappings); numeric comparisons use the parsed
    number when the cell text is numeric.
    """
    if not statements:
        return list(rows)
    rendered = []
    for label, cells in rows:
        row = dict(cells)
        for name, (target, rule) in statements.items():
            own = cells.get(target or name, "")
            if rule["kind"] == "map":
                row[name] = rule["map"].get(own.lower(), "")
                continue
            try:
                number = float(_plain_number(float(own))) if own.strip() else None
            except ValueError:
                number = None
            text = ""
            if number is not None:
                for threshold, candidate in rule["thresholds"]:
                    if number >= threshold:
                        text = candidate
                        break
            row[name] = text
        rendered.append((label, row))
    return rendered


def exportCapabilityMatrixMarkdown(matrix: object) -> str:
    """:func:`export_capability_matrix_markdown`, under the camelCase name."""
    return export_capability_matrix_markdown(matrix)
