"""Deterministic unified-diff migration patches for breaking Bittensor SDK patterns.

Rewrites are only applied where the replacement is unambiguous:

- SDK001: ``sudo_set_subnet_emission_weights`` calls and string literals become
  ``sudo_set_subnet_emission_weights_v2``.
- SDK003: ``65535`` divisors/multipliers next to emission expressions become the u64 maximum.

Everything else the scanner would flag (SDK002 owner-cut queries, the bare ``65535 * 2``
scaling form) gets a ``# TODO(<rule>)`` comment above the enclosing statement instead.
"""
from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass
from typing import Iterable, Mapping

from .sdk_scan import (
    LEGACY_EMISSION_CALL,
    LEGACY_OWNER_CUT_ITEMS,
    U16_MAX,
    _callee_name,
    _is_int,
    _mentions_emission,
)

V2_SUFFIX = "_v2"
U64_MAX = 2**64 - 1

_TODO_TEXT = {
    "SDK002": "Query the current subnet owner-cut storage via the updated runtime metadata.",
    "SDK003": "Scale emission weights to u64 as required by SubnetEmissionWeights: Vec<u64>.",
}
_NO_NEWLINE_MARKER = "\\ No newline at end of file\n"


@dataclass(frozen=True)
class PatchSuggestion:
    relpath: str
    rule_ids: tuple[str, ...]
    diff: str


@dataclass(frozen=True)
class _Edit:
    line: int  # 1-based
    start: int  # character offsets within the line
    end: int
    text: str
    rule_id: str


def _char_offset(line: str, byte_offset: int) -> int:
    """Convert an AST UTF-8 byte column into a str index."""
    return len(line.encode("utf-8")[:byte_offset].decode("utf-8", errors="ignore"))


def _enclosing_statements(tree: ast.AST) -> dict[int, ast.stmt]:
    """Map id(node) -> innermost statement containing it (BFS visits outer statements first)."""
    owners: dict[int, ast.stmt] = {}
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.stmt):
            for sub in ast.walk(stmt):
                owners[id(sub)] = stmt
    return owners


def _is_legacy_string(node: ast.AST, lines: list[str]) -> bool:
    if not (
        isinstance(node, ast.Constant)
        and node.value == LEGACY_EMISSION_CALL
        and node.lineno == node.end_lineno
    ):
        return False
    line = lines[node.lineno - 1]
    segment = line[_char_offset(line, node.col_offset):_char_offset(line, node.end_col_offset)]
    return segment in (f"'{LEGACY_EMISSION_CALL}'", f'"{LEGACY_EMISSION_CALL}"')


def _u16_operand(node: ast.BinOp) -> ast.expr | None:
    """Return the 65535 literal of an emission-scaling BinOp, mirroring sdk_scan's SDK003 rule."""
    left, right = node.left, node.right
    if _is_int(left, U16_MAX) and _mentions_emission(right):
        return left
    if _is_int(right, U16_MAX) and _mentions_emission(left):
        return right
    return None


def _is_u16_times_two(node: ast.BinOp) -> bool:
    left, right = node.left, node.right
    return isinstance(node.op, ast.Mult) and (
        (_is_int(left, U16_MAX) and _is_int(right, 2))
        or (_is_int(left, 2) and _is_int(right, U16_MAX))
    )


def _collect(tree: ast.AST, lines: list[str]) -> tuple[list[_Edit], dict[int, set[str]]]:
    """Return in-line rewrites and per-line TODO annotations (line -> rule_ids)."""
    edits: set[_Edit] = set()
    todos: dict[int, set[str]] = {}
    owners = _enclosing_statements(tree)

    def todo(node: ast.AST, rule_id: str) -> None:
        anchor = owners.get(id(node))
        if anchor is not None:
            todos.setdefault(anchor.lineno, set()).add(rule_id)

    def insert_suffix(line_no: int, byte_offset: int) -> None:
        line = lines[line_no - 1]
        at = _char_offset(line, byte_offset)
        edits.add(_Edit(line_no, at, at, V2_SUFFIX, "SDK001"))

    for node in ast.walk(tree):
        if _is_legacy_string(node, lines):
            insert_suffix(node.end_lineno, node.end_col_offset - 1)
        elif isinstance(node, ast.Constant) and node.value in LEGACY_OWNER_CUT_ITEMS:
            todo(node, "SDK002")
        elif isinstance(node, ast.Attribute) and node.attr in LEGACY_OWNER_CUT_ITEMS:
            todo(node, "SDK002")
        elif isinstance(node, ast.Call) and _callee_name(node.func) == LEGACY_EMISSION_CALL:
            insert_suffix(node.func.end_lineno, node.func.end_col_offset)
        elif isinstance(node, ast.BinOp):
            literal = _u16_operand(node)
            if _is_u16_times_two(node):
                todo(node, "SDK003")
            elif literal is not None:
                line = lines[literal.lineno - 1]
                edits.add(_Edit(
                    literal.lineno,
                    _char_offset(line, literal.col_offset),
                    _char_offset(line, literal.end_col_offset),
                    str(U64_MAX),
                    "SDK003",
                ))
    return sorted(edits, key=lambda e: (e.line, e.start, e.end)), todos


def _line_ending(line: str) -> str:
    stripped = line.rstrip("\r\n")
    return line[len(stripped):] or "\n"


def _todo_comment(rule_id: str) -> str:
    return f"# TODO({rule_id}): {_TODO_TEXT[rule_id]}"


def _already_annotated(lines: list[str], line_no: int, rule_id: str) -> bool:
    """True if the rule's TODO is among the comment lines directly above `line_no`."""
    comment = _todo_comment(rule_id)
    index = line_no - 2
    while index >= 0 and lines[index].lstrip().startswith("#"):
        if lines[index].strip() == comment:
            return True
        index -= 1
    return False


def _apply(lines: list[str], edits: list[_Edit], todos: dict[int, set[str]]) -> list[str]:
    patched = list(lines)
    for edit in reversed(edits):
        line = patched[edit.line - 1]
        patched[edit.line - 1] = line[:edit.start] + edit.text + line[edit.end:]
    for line_no in sorted(todos, reverse=True):
        target = lines[line_no - 1]
        indent = target[:len(target) - len(target.lstrip())]
        patched[line_no - 1:line_no - 1] = [
            f"{indent}{_todo_comment(rule_id)}{_line_ending(target)}"
            for rule_id in sorted(todos[line_no])
        ]
    return patched


def _unified_diff(before: list[str], after: list[str], relpath: str) -> str:
    out: list[str] = []
    for line in difflib.unified_diff(before, after, f"a/{relpath}", f"b/{relpath}"):
        if line.endswith("\n"):
            out.append(line)
        else:
            out.append(line + "\n" + _NO_NEWLINE_MARKER)
    return "".join(out)


def suggest_patch(source: str, relpath: str) -> PatchSuggestion | None:
    """Suggest a unified-diff migration patch for one Python source file.

    Returns None when the source does not parse or contains nothing to migrate.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    lines = source.splitlines(keepends=True)
    edits, found = _collect(tree, lines)
    todos = {
        line_no: pending
        for line_no, rules in found.items()
        if (pending := {r for r in rules if not _already_annotated(lines, line_no, r)})
    }
    if not edits and not todos:
        return None
    rule_ids = {edit.rule_id for edit in edits}
    for pending in todos.values():
        rule_ids |= pending
    patched = _apply(lines, edits, todos)
    return PatchSuggestion(
        relpath=relpath,
        rule_ids=tuple(sorted(rule_ids)),
        diff=_unified_diff(lines, patched, relpath),
    )


def suggest_patches(sources: Mapping[str, str]) -> list[PatchSuggestion]:
    """Suggest patches for a relpath -> source mapping, ordered by relpath."""
    suggestions = (suggest_patch(sources[relpath], relpath) for relpath in sorted(sources))
    return [suggestion for suggestion in suggestions if suggestion is not None]


def render_patch(suggestions: Iterable[PatchSuggestion]) -> str:
    """Concatenate suggestions into a single patch applicable with `git apply` / `patch -p1`."""
    return "".join(suggestion.diff for suggestion in suggestions)
