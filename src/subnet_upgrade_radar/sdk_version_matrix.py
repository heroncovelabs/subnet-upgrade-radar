"""Map ``bittensor`` SDK semver ranges to Finney runtime spec_versions (stdlib only).

A :class:`SdkVersionMatrix` is built from rules, each saying that SDK releases
matching a specifier (for example ``">=9.0.0,<9.5.0"``) work against runtime
``spec_version`` values in ``[min_spec_version, max_spec_version]``
(``max_spec_version=None`` means no upper bound). An SDK version may match
several rules; it supports a runtime if any matching rule covers it.

:func:`check_environments` evaluates validator/miner environments against the
runtime currently live on chain and flags those whose SDK does not support it,
is not covered by the matrix, or cannot be parsed.

Specifiers are comma-separated clauses ``OP VERSION`` with ``OP`` one of
``>=``, ``>``, ``<=``, ``<``, ``==`` or ``!=``; a bare version means ``==`` and
an empty specifier or ``*`` matches every version. Versions are
``MAJOR.MINOR[.PATCH]`` with an optional leading ``v``; a missing patch is 0.
"""
from __future__ import annotations

import operator
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

ROLES = ("validator", "miner")

STATUS_OK = "ok"
STATUS_UNSUPPORTED_RUNTIME = "unsupported_runtime"
STATUS_UNKNOWN_SDK = "unknown_sdk"
STATUS_INVALID_VERSION = "invalid_version"

_SEVERITIES = {
    STATUS_OK: "info",
    STATUS_UNSUPPORTED_RUNTIME: "breaking",
    STATUS_UNKNOWN_SDK: "warning",
    STATUS_INVALID_VERSION: "breaking",
}

Version = tuple[int, int, int]

_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?")
_CLAUSE_RE = re.compile(r"(>=|<=|==|!=|>|<)?\s*(\S+)")
_OPERATORS: dict[str, Callable[[Version, Version], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


def parse_version(text: str) -> Version:
    """Parse ``MAJOR.MINOR[.PATCH]`` (optional leading ``v``) into a tuple.

    Raises:
        ValueError: if ``text`` is not a string in that form.
    """
    match = _VERSION_RE.fullmatch(text.strip()) if isinstance(text, str) else None
    if match is None:
        raise ValueError(f"invalid SDK version: {text!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def _parse_specifier(spec: str) -> tuple[tuple[str, Version], ...]:
    """Parse a comma-separated specifier into ``(op, version)`` clauses."""
    if not isinstance(spec, str):
        raise ValueError("SDK specifier must be a string")
    stripped = spec.strip()
    if stripped in ("", "*"):
        return ()
    clauses = []
    for raw in stripped.split(","):
        match = _CLAUSE_RE.fullmatch(raw.strip())
        if match is None:
            raise ValueError(f"invalid SDK specifier clause: {raw.strip()!r}")
        op, version = match.groups()
        clauses.append((op or "==", parse_version(version)))
    return tuple(clauses)


def _spec_version(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class MatrixRule:
    """SDK releases matching ``sdk_spec`` support the given spec_version window."""

    sdk_spec: str
    min_spec_version: int
    max_spec_version: int | None = None

    def __post_init__(self) -> None:
        _parse_specifier(self.sdk_spec)
        low = _spec_version(self.min_spec_version, "min_spec_version")
        if self.max_spec_version is not None:
            high = _spec_version(self.max_spec_version, "max_spec_version")
            if high < low:
                raise ValueError("max_spec_version must be >= min_spec_version")

    def matches_sdk(self, version: Version) -> bool:
        """Return whether the parsed SDK ``version`` satisfies ``sdk_spec``."""
        return all(
            _OPERATORS[op](version, bound)
            for op, bound in _parse_specifier(self.sdk_spec)
        )

    def covers_spec(self, spec_version: int) -> bool:
        """Return whether ``spec_version`` lies within this rule's window."""
        if spec_version < self.min_spec_version:
            return False
        return self.max_spec_version is None or spec_version <= self.max_spec_version


@dataclass(frozen=True)
class EnvironmentFinding:
    """Compatibility verdict for one validator or miner environment."""

    name: str
    role: str  # "validator" | "miner"
    sdk_version: str
    spec_version: int
    status: str  # one of the STATUS_* constants
    severity: str  # "breaking" | "warning" | "info"
    message: str

    @property
    def is_mismatch(self) -> bool:
        return self.status != STATUS_OK


class SdkVersionMatrix:
    """Ordered collection of :class:`MatrixRule` entries."""

    def __init__(self, rules: Iterable[MatrixRule]) -> None:
        self.rules = tuple(rules)
        if not all(isinstance(rule, MatrixRule) for rule in self.rules):
            raise TypeError("rules must be MatrixRule instances")

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> SdkVersionMatrix:
        """Build a matrix from mappings with ``sdk``, ``min_spec_version`` and
        optional ``max_spec_version`` keys."""
        rules = []
        for row in rows:
            if not isinstance(row, Mapping) or "sdk" not in row:
                raise ValueError("each matrix row must be a mapping with an 'sdk' key")
            rules.append(MatrixRule(
                sdk_spec=row["sdk"],
                min_spec_version=row.get("min_spec_version"),
                max_spec_version=row.get("max_spec_version"),
            ))
        return cls(rules)

    def rules_for(self, sdk_version: str) -> list[MatrixRule]:
        """Return the rules whose specifier matches ``sdk_version``."""
        version = parse_version(sdk_version)
        return [rule for rule in self.rules if rule.matches_sdk(version)]

    def is_compatible(self, sdk_version: str, spec_version: int) -> bool:
        """Return whether ``sdk_version`` supports runtime ``spec_version``."""
        spec_version = _spec_version(spec_version, "spec_version")
        return any(rule.covers_spec(spec_version) for rule in self.rules_for(sdk_version))

    def check(self, name: str, role: str, sdk_version: str, spec_version: int) -> EnvironmentFinding:
        """Evaluate a single environment against runtime ``spec_version``."""
        spec_version = _spec_version(spec_version, "spec_version")
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        try:
            rules = self.rules_for(sdk_version)
        except ValueError:
            status = STATUS_INVALID_VERSION
            message = f"{role} {name}: SDK version {sdk_version!r} is not valid semver."
        else:
            if not rules:
                status = STATUS_UNKNOWN_SDK
                message = (
                    f"{role} {name}: bittensor {sdk_version} is not covered by the "
                    "SDK version matrix."
                )
            elif any(rule.covers_spec(spec_version) for rule in rules):
                status = STATUS_OK
                message = (
                    f"{role} {name}: bittensor {sdk_version} supports "
                    f"spec_version {spec_version}."
                )
            else:
                status = STATUS_UNSUPPORTED_RUNTIME
                message = (
                    f"{role} {name}: bittensor {sdk_version} does not support "
                    f"spec_version {spec_version}."
                )
        return EnvironmentFinding(
            name=name, role=role, sdk_version=str(sdk_version),
            spec_version=spec_version, status=status,
            severity=_SEVERITIES[status], message=message,
        )


def check_environments(
    matrix: SdkVersionMatrix,
    spec_version: int,
    environments: Iterable[Mapping[str, Any]],
) -> list[EnvironmentFinding]:
    """Check validator/miner environments against runtime ``spec_version``.

    Each environment is a mapping with ``name``, ``role`` (``"validator"`` or
    ``"miner"``) and ``sdk_version`` keys. Findings are returned for every
    environment, sorted by (role, name); use :attr:`EnvironmentFinding.is_mismatch`
    to select the flagged ones.

    Raises:
        ValueError: if an environment is not a mapping, lacks a non-empty
            ``name``, has an unknown role, or ``spec_version`` is invalid.
    """
    findings = []
    for env in environments:
        if not isinstance(env, Mapping):
            raise ValueError("each environment must be a mapping")
        name = env.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each environment needs a non-empty 'name'")
        findings.append(matrix.check(
            name.strip(), env.get("role"), env.get("sdk_version"), spec_version,
        ))
    return sorted(findings, key=lambda f: (f.role, f.name))
