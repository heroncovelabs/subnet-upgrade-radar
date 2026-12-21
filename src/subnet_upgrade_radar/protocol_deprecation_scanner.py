"""Scan user-facing docs for deprecated protocol modes and legacy endpoints.

The scanner is pure and stdlib-only: callers inject the repository contents as
a mapping of relative POSIX path to text (for example the public repo docs
tree) together with a list of deprecation rules. Nothing is read from disk.

Only user-facing documents are scanned, i.e. paths whose suffix is in
:data:`DOC_SUFFIXES`. Every rule term is matched line by line; a term that
starts or ends with a word character must not touch another word character on
that side, so ``commit_reveal_v1`` does not match inside ``commit_reveal_v10``.

Two kinds of mention are recorded but exempted rather than flagged:

* :data:`EXEMPT_WIRE_SCHEMA` -- wire-schema enums: any line inside a fenced
  code block whose info string is in :data:`SCHEMA_FENCE_LANGUAGES`, and any
  line declaring an enum inline (``"enum": [...]`` or ``enum Mode { ... }``).
  Old values must stay in the schema so the decoder keeps accepting them.
* :data:`EXEMPT_DATED_CITATION` -- historical dated citations: a line holding
  a valid ISO date (``YYYY-MM-DD``) on or before ``as_of`` (any valid date when
  ``as_of`` is ``None``). Future dates announce plans and are not exempt.

Findings are sorted by path, line, column and term, so identical input always
yields an identical :class:`ScanReport`. Malformed input raises ``TypeError``
or ``ValueError``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

__all__ = [
    "DOC_SUFFIXES",
    "DeprecationFinding",
    "DeprecationRule",
    "EXEMPT_DATED_CITATION",
    "EXEMPT_WIRE_SCHEMA",
    "KIND_ENDPOINT",
    "KIND_MODE",
    "SCHEMA_FENCE_LANGUAGES",
    "ScanReport",
    "scan_protocol_deprecations",
]

KIND_MODE = "mode"
KIND_ENDPOINT = "endpoint"
_KINDS = frozenset({KIND_MODE, KIND_ENDPOINT})

EXEMPT_WIRE_SCHEMA = "wire_schema_enum"
EXEMPT_DATED_CITATION = "dated_citation"

DOC_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc"})
SCHEMA_FENCE_LANGUAGES = frozenset(
    {"proto", "protobuf", "jsonschema", "json-schema", "schema", "wire-schema"}
)

_FENCE_RE = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})\s*(?P<info>[^\s`]*)")
_INLINE_ENUM_RE = re.compile(r"\"enum\"\s*:|^\s*enum\s+\w+\s*\{")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


@dataclass(frozen=True)
class DeprecationRule:
    """One deprecated protocol term to look for.

    Attributes:
        term: Exact deprecated string, e.g. a mode name or an endpoint URL.
        kind: :data:`KIND_MODE` or :data:`KIND_ENDPOINT`.
        replacement: Suggested successor term, or ``None``.
        case_sensitive: Whether ``term`` must match with exact casing.
    """

    term: str
    kind: str
    replacement: str | None = None
    case_sensitive: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.term, str):
            raise TypeError("rule term must be a string")
        if not self.term.strip() or self.term != self.term.strip():
            raise ValueError("rule term must be non-blank without surrounding whitespace")
        if "\n" in self.term or "\r" in self.term:
            raise ValueError("rule term must be a single line")
        if not isinstance(self.kind, str):
            raise TypeError("rule kind must be a string")
        if self.kind not in _KINDS:
            raise ValueError(f"rule kind must be one of {sorted(_KINDS)}")
        if self.replacement is not None and not isinstance(self.replacement, str):
            raise TypeError("rule replacement must be a string or None")
        if not isinstance(self.case_sensitive, bool):
            raise TypeError("rule case_sensitive must be a bool")

    def pattern(self) -> re.Pattern[str]:
        """Return the compiled, boundary-aware pattern for :attr:`term`."""
        head = r"(?<!\w)" if re.match(r"\w", self.term[0]) else ""
        tail = r"(?!\w)" if re.match(r"\w", self.term[-1]) else ""
        flags = 0 if self.case_sensitive else re.IGNORECASE
        return re.compile(head + re.escape(self.term) + tail, flags)


@dataclass(frozen=True)
class DeprecationFinding:
    """One mention of a deprecated term in a user-facing document.

    Attributes:
        path: Normalised relative POSIX path of the document.
        line: One-based line number.
        column: One-based column of the match start.
        term: The rule term that matched.
        kind: The rule kind.
        replacement: The rule replacement, or ``None``.
        excerpt: The matching line with surrounding whitespace stripped.
        exemption: Exemption reason, or ``None`` for an actionable finding.
    """

    path: str
    line: int
    column: int
    term: str
    kind: str
    replacement: str | None
    excerpt: str
    exemption: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of the finding."""
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "term": self.term,
            "kind": self.kind,
            "replacement": self.replacement,
            "excerpt": self.excerpt,
            "exemption": self.exemption,
        }


@dataclass(frozen=True)
class ScanReport:
    """Result of a scan.

    Attributes:
        findings: Actionable mentions, sorted deterministically.
        exempted: Exempted mentions, sorted deterministically.
        scanned_paths: Sorted paths of the user-facing documents scanned.
    """

    findings: tuple[DeprecationFinding, ...]
    exempted: tuple[DeprecationFinding, ...]
    scanned_paths: tuple[str, ...]

    @property
    def clean(self) -> bool:
        """``True`` when no actionable finding was produced."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of the report."""
        return {
            "clean": self.clean,
            "findings": [finding.to_dict() for finding in self.findings],
            "exempted": [finding.to_dict() for finding in self.exempted],
            "scanned_paths": list(self.scanned_paths),
        }


def _normalize_path(path: Any) -> str:
    if not isinstance(path, str):
        raise TypeError("document paths must be strings")
    normalized = path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized:
        raise ValueError("document paths must be non-blank")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:/", normalized):
        raise ValueError(f"document path must be relative: {path!r}")
    if ".." in normalized.split("/"):
        raise ValueError(f"document path must not contain '..': {path!r}")
    return normalized


def _is_user_facing(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return dot > 0 and name[dot:].lower() in DOC_SUFFIXES


def _coerce_rule(rule: Any) -> DeprecationRule:
    if isinstance(rule, DeprecationRule):
        return rule
    if not isinstance(rule, Mapping):
        raise TypeError("each rule must be a DeprecationRule or a mapping")
    unknown = set(rule) - {"term", "kind", "replacement", "case_sensitive"}
    if unknown:
        raise ValueError(f"unknown rule fields: {sorted(map(str, unknown))}")
    if "term" not in rule or "kind" not in rule:
        raise ValueError("rule mappings require 'term' and 'kind'")
    return DeprecationRule(
        term=rule["term"],
        kind=rule["kind"],
        replacement=rule.get("replacement"),
        case_sensitive=rule.get("case_sensitive", True),
    )


def _coerce_rules(rules: Any) -> list[DeprecationRule]:
    if isinstance(rules, (str, bytes, Mapping)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of deprecation rules")
    coerced = [_coerce_rule(rule) for rule in rules]
    if not coerced:
        raise ValueError("at least one deprecation rule is required")
    seen: set[str] = set()
    for rule in coerced:
        key = rule.term if rule.case_sensitive else rule.term.casefold()
        if key in seen:
            raise ValueError(f"duplicate deprecation rule term: {rule.term!r}")
        seen.add(key)
    return coerced


def _is_dated_citation(line: str, as_of: date | None) -> bool:
    for match in _ISO_DATE_RE.finditer(line):
        year, month, day = (int(group) for group in match.groups())
        try:
            cited = date(year, month, day)
        except ValueError:
            continue
        if as_of is None or cited <= as_of:
            return True
    return False


def _scan_document(
    path: str,
    text: str,
    compiled: list[tuple[DeprecationRule, re.Pattern[str]]],
    as_of: date | None,
) -> list[DeprecationFinding]:
    found: list[DeprecationFinding] = []
    open_fence: str | None = None
    schema_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group("fence")
            if open_fence is None:
                open_fence = marker
                schema_fence = fence.group("info").lower() in SCHEMA_FENCE_LANGUAGES
                continue
            if marker[0] == open_fence[0] and len(marker) >= len(open_fence):
                open_fence = None
                schema_fence = False
                continue
        if schema_fence or _INLINE_ENUM_RE.search(line):
            exemption: str | None = EXEMPT_WIRE_SCHEMA
        elif _is_dated_citation(line, as_of):
            exemption = EXEMPT_DATED_CITATION
        else:
            exemption = None
        for rule, pattern in compiled:
            for match in pattern.finditer(line):
                found.append(
                    DeprecationFinding(
                        path=path,
                        line=number,
                        column=match.start() + 1,
                        term=rule.term,
                        kind=rule.kind,
                        replacement=rule.replacement,
                        excerpt=line.strip(),
                        exemption=exemption,
                    )
                )
    return found


def scan_protocol_deprecations(
    documents: Mapping[str, str],
    rules: Iterable[DeprecationRule | Mapping[str, Any]],
    *,
    as_of: date | None = None,
) -> ScanReport:
    """Scan user-facing ``documents`` for mentions of deprecated ``rules``.

    ``documents`` maps relative paths to text; non-doc paths are ignored.
    ``rules`` holds :class:`DeprecationRule` objects or mappings with the same
    fields. ``as_of`` bounds which ISO dates count as historical citations.
    """
    if not isinstance(documents, Mapping):
        raise TypeError("documents must be a mapping of path to text")
    if as_of is not None and (isinstance(as_of, datetime) or not isinstance(as_of, date)):
        raise TypeError("as_of must be a datetime.date or None")
    compiled = [(rule, rule.pattern()) for rule in _coerce_rules(rules)]

    texts: dict[str, str] = {}
    for raw_path, text in documents.items():
        path = _normalize_path(raw_path)
        if not isinstance(text, str):
            raise TypeError(f"document text must be a string: {path!r}")
        if path in texts:
            raise ValueError(f"duplicate document path after normalisation: {path!r}")
        texts[path] = text

    scanned = sorted(path for path in texts if _is_user_facing(path))
    found: list[DeprecationFinding] = []
    for path in scanned:
        found.extend(_scan_document(path, texts[path], compiled, as_of))
    found.sort(key=lambda item: (item.path, item.line, item.column, item.term))
    return ScanReport(
        findings=tuple(item for item in found if item.exemption is None),
        exempted=tuple(item for item in found if item.exemption is not None),
        scanned_paths=tuple(scanned),
    )
