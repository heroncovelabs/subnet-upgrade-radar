"""Static AST scanner for legacy Bittensor SDK & Finney runtime usage."""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = frozenset({".git", ".venv", "__pycache__"})

LEGACY_EMISSION_CALL = "sudo_set_subnet_emission_weights"
LEGACY_OWNER_CUT_ITEMS = frozenset({"OwnerCutEnabled", "SubnetOwnerCut"})
U16_MAX = 65535


@dataclass(frozen=True)
class SdkFinding:
    rule_id: str
    severity: str  # "breaking" | "warning"
    relpath: str
    line: int
    message: str
    migration_hint: str


# rule_id -> (severity, message, migration_hint)
_RULES: dict[str, tuple[str, str, str]] = {
    "SDK001": (
        "breaking",
        "Legacy extrinsic sudo_set_subnet_emission_weights is no longer available.",
        "Use sudo_set_subnet_emission_weights_v2 with u64-scaled weights.",
    ),
    "SDK002": (
        "breaking",
        "Legacy OwnerCutEnabled/SubnetOwnerCut storage query.",
        "Query the current subnet owner-cut storage via the updated runtime metadata.",
    ),
    "SDK003": (
        "warning",
        "Legacy u16 emission weight scaling (65535-based denominator).",
        "Scale emission weights to u64 as required by SubnetEmissionWeights: Vec<u64>.",
    ),
    "SDK004": (
        "warning",
        "Deprecated positional subtensor.set_weights call.",
        "Call subtensor.set_weights with keyword arguments (wallet=, netuid=, uids=, weights=).",
    ),
}


def _callee_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_int(node: ast.expr, value: int) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == value
    )


def _mentions_emission(node: ast.expr) -> bool:
    for sub in ast.walk(node):
        name = _callee_name(sub) if isinstance(sub, ast.expr) else None
        if name and "emission" in name.lower():
            return True
    return False


def _is_subtensor_receiver(node: ast.expr) -> bool:
    name = _callee_name(node)
    return name is not None and "subtensor" in name.lower()


def _match_rules(node: ast.AST) -> list[str]:
    rules: list[str] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value == LEGACY_EMISSION_CALL:
            rules.append("SDK001")
        if node.value in LEGACY_OWNER_CUT_ITEMS:
            rules.append("SDK002")
    elif isinstance(node, ast.Attribute) and node.attr in LEGACY_OWNER_CUT_ITEMS:
        rules.append("SDK002")
    elif isinstance(node, ast.Call):
        func = node.func
        if _callee_name(func) == LEGACY_EMISSION_CALL:
            rules.append("SDK001")
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "set_weights"
            and _is_subtensor_receiver(func.value)
            and node.args
        ):
            rules.append("SDK004")
    elif isinstance(node, ast.BinOp):
        left, right = node.left, node.right
        if isinstance(node.op, ast.Mult) and (
            (_is_int(left, U16_MAX) and _is_int(right, 2))
            or (_is_int(left, 2) and _is_int(right, U16_MAX))
        ):
            rules.append("SDK003")
        elif (_is_int(left, U16_MAX) and _mentions_emission(right)) or (
            _is_int(right, U16_MAX) and _mentions_emission(left)
        ):
            rules.append("SDK003")
    return rules


def _scan_source(tree: ast.AST, relpath: str) -> set[SdkFinding]:
    findings: set[SdkFinding] = set()
    for node in ast.walk(tree):
        for rule_id in _match_rules(node):
            severity, message, hint = _RULES[rule_id]
            findings.add(SdkFinding(
                rule_id=rule_id, severity=severity, relpath=relpath,
                line=node.lineno, message=message, migration_hint=hint,
            ))
    return findings


def _iter_python_files(root: Path):
    real_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            path = Path(dirpath) / name
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if resolved.is_file() and resolved.is_relative_to(real_root):
                yield path


def scan_python_tree(root: Path) -> list[SdkFinding]:
    """Scan .py files under root for legacy Bittensor SDK/runtime patterns."""
    root = Path(root)
    findings: set[SdkFinding] = set()
    for path in _iter_python_files(root):
        try:
            source = path.read_bytes().decode("utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            continue
        relpath = path.relative_to(root).as_posix()
        findings |= _scan_source(tree, relpath)
    return sorted(findings, key=lambda f: (f.relpath, f.line, f.rule_id))
