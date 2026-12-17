"""Static AST audit of Bittensor Synapse, Axon and Dendrite usage.

Rules:

* ``SYN001`` -- a ``Synapse`` subclass with a missing or empty
  ``required_hash_fields``, which makes ``body_hash`` a silent no-op
  (bittensor#3407).
* ``SYN002`` -- a plaintext ``http://`` endpoint configured for an Axon or
  Dendrite (bittensor#3406).
* ``SYN003`` -- ``axon.attach(...)`` registering a handler without a
  ``verify_fn``.
* ``SYN004`` -- a function that consumes Dendrite responses without ever
  checking ``is_success`` / ``status_code`` (or similar) on them.

Findings never echo source literals, so credentials embedded in URLs are not
leaked into reports.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .sdk_scan import _iter_python_files

SYNAPSE_BASE = "Synapse"
HASH_FIELDS_ATTR = "required_hash_fields"
ENDPOINT_KEYWORDS = ("axon", "dendrite")
EMPTY_FACTORIES = frozenset({"list", "tuple", "set", "frozenset", "dict"})
DENDRITE_METHODS = frozenset({"query", "forward", "call", "call_stream", "aquery"})
RESPONSE_CHECK_ATTRS = frozenset({
    "is_success", "is_failure", "is_timeout", "is_blacklist", "status_code",
})
# Positional order of axon.attach: forward_fn, blacklist_fn, priority_fn, verify_fn.
ATTACH_VERIFY_POSITION = 3


@dataclass(frozen=True)
class SynapseFinding:
    """A single audit finding located in a scanned Python file."""

    rule_id: str
    severity: str  # "breaking" | "warning"
    relpath: str
    line: int
    symbol: str
    message: str
    remediation: str


# rule_id -> (severity, message, remediation)
_RULES: dict[str, tuple[str, str, str]] = {
    "SYN001": (
        "breaking",
        "Synapse subclass has missing or empty required_hash_fields; "
        "body_hash silently covers no fields (bittensor#3407).",
        "Declare required_hash_fields listing every field that must be integrity-protected.",
    ),
    "SYN002": (
        "breaking",
        "Plaintext http:// endpoint configured for Axon/Dendrite (bittensor#3406).",
        "Use an https:// endpoint or terminate TLS in front of the Axon.",
    ),
    "SYN003": (
        "warning",
        "Axon handler attached without a verify_fn; requests are not verified.",
        "Pass verify_fn= to axon.attach to authenticate incoming requests.",
    ),
    "SYN004": (
        "warning",
        "Dendrite responses are consumed without checking is_success/status_code.",
        "Check response.is_success (or dendrite.status_code) before trusting response data.",
    ),
}


def _name_of(node: ast.expr) -> str | None:
    """Return the trailing identifier of a Name/Attribute expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _mentions_endpoint_owner(node: ast.expr) -> bool:
    """True if the expression's trailing name refers to an Axon or Dendrite."""
    name = _name_of(node)
    return name is not None and any(k in name.lower() for k in ENDPOINT_KEYWORDS)


def _target_mentions_endpoint_owner(node: ast.expr) -> bool:
    """True if any part of a dotted target (e.g. ``config.axon.ip``) is Axon/Dendrite."""
    while isinstance(node, ast.Attribute):
        if _mentions_endpoint_owner(node):
            return True
        node = node.value
    return _mentions_endpoint_owner(node)


def _walk_local(node: ast.AST) -> Iterator[ast.AST]:
    """Walk ``node``'s body without descending into nested defs or classes."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(child))


def _is_empty_value(node: ast.expr | None) -> bool:
    """True if ``node`` evaluates to an empty/None collection literal."""
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return node.value is None or node.value in ("", b"")
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    if isinstance(node, ast.Call):
        callee = _name_of(node.func)
        if callee in EMPTY_FACTORIES:
            return not node.args and not node.keywords
        if callee == "Field":
            for kw in node.keywords:
                if kw.arg == "default":
                    return _is_empty_value(kw.value)
                if kw.arg == "default_factory":
                    return _name_of(kw.value) in EMPTY_FACTORIES
            return _is_empty_value(node.args[0]) if node.args else True
    return False


def _hash_fields_value(cls: ast.ClassDef) -> tuple[bool, ast.expr | None]:
    """Return (declared, value) for ``required_hash_fields`` in a class body."""
    declared, value = False, None
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            if any(_name_of(t) == HASH_FIELDS_ATTR for t in stmt.targets):
                declared, value = True, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and _name_of(stmt.target) == HASH_FIELDS_ATTR:
            if stmt.value is not None:
                declared, value = True, stmt.value
    return declared, value


def _check_synapses(tree: ast.Module) -> Iterator[tuple[str, int, str]]:
    """Yield SYN001 hits for Synapse subclasses (local inheritance aware).

    Direct subclasses of ``Synapse`` must declare non-empty hash fields; local
    subclasses of those inherit their parent's declaration unless they
    explicitly override it with an empty value.
    """
    secured: dict[str, bool] = {}  # local synapse class name -> has hash fields
    classes = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)),
        key=lambda n: (n.lineno, n.col_offset),
    )
    for cls in classes:
        base_names = [_name_of(b) for b in cls.bases]
        local_parents = [b for b in base_names if b in secured]
        if SYNAPSE_BASE not in base_names and not local_parents:
            continue
        declared, value = _hash_fields_value(cls)
        if declared:
            ok = not _is_empty_value(value)
        else:
            ok = any(secured[p] for p in local_parents)
        secured[cls.name] = ok
        if not ok:
            yield "SYN001", cls.lineno, cls.name


def _is_plain_http(node: ast.expr) -> bool:
    """True for str constants or f-strings beginning with ``http://``."""
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip().lower().startswith("http://")
    )


def _check_endpoints(tree: ast.Module) -> Iterator[tuple[str, int, str]]:
    """Yield SYN002 hits for http:// URLs passed to or assigned to Axon/Dendrite."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _mentions_endpoint_owner(node.func):
            values = [*node.args, *(kw.value for kw in node.keywords)]
            symbol = _name_of(node.func) or ""
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            owners = [t for t in targets if _target_mentions_endpoint_owner(t)]
            if node.value is None or not owners:
                continue
            values = [node.value]
            symbol = _name_of(owners[0]) or ""
        else:
            continue
        for value in values:
            if _is_plain_http(value):
                yield "SYN002", value.lineno, symbol


def _check_attach(tree: ast.Module) -> Iterator[tuple[str, int, str]]:
    """Yield SYN003 hits for ``axon.attach`` calls lacking a usable verify_fn."""
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "attach"
            and _mentions_endpoint_owner(node.func.value)
        ):
            continue
        verify: ast.expr | None = None
        if len(node.args) > ATTACH_VERIFY_POSITION:
            verify = node.args[ATTACH_VERIFY_POSITION]
        for kw in node.keywords:
            if kw.arg == "verify_fn":
                verify = kw.value
            elif kw.arg is None:  # **kwargs may carry verify_fn; give benefit of doubt
                verify = kw.value
        if verify is None or (isinstance(verify, ast.Constant) and verify.value is None):
            yield "SYN003", node.lineno, "attach"


def _is_dendrite_call(node: ast.AST) -> bool:
    """True for ``dendrite(axons, synapse)`` or ``dendrite.query(...)`` requests.

    Constructor-style calls such as ``bt.dendrite(wallet=w)`` are ignored by
    requiring the axons/synapse arguments of an actual request.
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    is_dendrite = "dendrite" in (_name_of(func) or "").lower() or (
        isinstance(func, ast.Attribute)
        and func.attr in DENDRITE_METHODS
        and "dendrite" in (_name_of(func.value) or "").lower()
    )
    sends_request = len(node.args) >= 2 or any(
        kw.arg in ("axons", "synapse") for kw in node.keywords
    )
    return is_dendrite and sends_request


def _check_response_handlers(tree: ast.Module) -> Iterator[tuple[str, int, str]]:
    """Yield SYN004 hits for functions using Dendrite responses unchecked."""
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = list(_walk_local(func))
        calls = [n for n in body if _is_dendrite_call(n)]
        if not calls:
            continue
        verified = any(
            isinstance(n, ast.Attribute) and n.attr in RESPONSE_CHECK_ATTRS for n in body
        )
        if not verified:
            first = min(calls, key=lambda n: (n.lineno, n.col_offset))
            yield "SYN004", first.lineno, func.name


_CHECKS = (_check_synapses, _check_endpoints, _check_attach, _check_response_handlers)


def _audit_source(tree: ast.Module, relpath: str) -> set[SynapseFinding]:
    """Run every rule against one parsed module."""
    findings: set[SynapseFinding] = set()
    for check in _CHECKS:
        for rule_id, line, symbol in check(tree):
            severity, message, remediation = _RULES[rule_id]
            findings.add(SynapseFinding(
                rule_id=rule_id, severity=severity, relpath=relpath, line=line,
                symbol=symbol, message=message, remediation=remediation,
            ))
    return findings


def audit_synapse_tree(root: Path) -> list[SynapseFinding]:
    """Audit ``.py`` files under ``root`` for insecure Synapse/Axon/Dendrite usage.

    Unreadable, non-UTF-8 or syntactically invalid files are skipped; a
    missing or non-directory ``root`` yields no findings. Results are sorted by
    (relpath, line, rule_id, symbol) so output is deterministic.
    """
    root = Path(root)
    findings: set[SynapseFinding] = set()
    for path in _iter_python_files(root):
        try:
            source = path.read_bytes().decode("utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
            continue
        findings |= _audit_source(tree, path.relative_to(root).as_posix())
    return sorted(findings, key=lambda f: (f.relpath, f.line, f.rule_id, f.symbol))
