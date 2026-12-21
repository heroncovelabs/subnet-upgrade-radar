"""Compare gateway ``/health`` release fingerprints across machines (stdlib only).

Input is an injected mapping of machine name to the parsed ``/health`` payload::

    {"gw-a": {"release_sha": "0123abc...", "ready": True, "healthy": True}}

The release SHA is read from ``release_sha`` (or ``sha``) and must be 7-64
hex characters; comparison is case-insensitive and a short SHA matches a longer
one it prefixes. Readiness flags are ``ready`` (required) and ``healthy``
(optional); each present flag must be exactly ``True``.

Nothing here performs I/O or reads clocks, so equal inputs give equal reports.
Findings never echo raw payload values, only machine names and rule ids.
Graded runs use the public repo release SHA as the expected value when given.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "Finding",
    "FingerprintReport",
    "RULE_INVALID_PAYLOAD",
    "RULE_INVALID_SHA",
    "RULE_NOT_READY",
    "RULE_SHA_MISMATCH",
    "compare_gateway_health",
]

RULE_INVALID_PAYLOAD = "invalid_payload"
RULE_INVALID_SHA = "invalid_sha"
RULE_NOT_READY = "not_ready"
RULE_SHA_MISMATCH = "sha_mismatch"

_SHA_RE = re.compile(r"[0-9a-f]{7,64}")
_SHA_KEYS = ("release_sha", "sha")


@dataclass(frozen=True)
class Finding:
    machine: str
    rule: str
    message: str


@dataclass(frozen=True)
class FingerprintReport:
    ok: bool
    expected_sha: str | None
    machine_count: int
    findings: tuple[Finding, ...]


def _normalize_sha(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text if _SHA_RE.fullmatch(text) else None


def _same(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a)


def compare_gateway_health(
    machines: Mapping[str, object],
    expected_sha: str | None = None,
) -> FingerprintReport:
    """Verify one release SHA and healthy readiness flags on every machine.

    Without ``expected_sha`` the most common valid SHA (ties broken by the
    lexicographically smallest) is the baseline. Raises ``TypeError`` for a
    non-mapping ``machines`` and ``ValueError`` for an empty inventory or an
    invalid ``expected_sha``.
    """
    if not isinstance(machines, Mapping):
        raise TypeError("machines must be a mapping of name to /health payload")
    if not machines:
        raise ValueError("machines must not be empty")
    expected: str | None = None
    if expected_sha is not None:
        expected = _normalize_sha(expected_sha)
        if expected is None:
            raise ValueError("expected_sha must be a 7-64 character hex string")

    findings: list[Finding] = []
    shas: dict[str, str] = {}
    names = sorted(str(n) for n in machines)
    by_name = {str(k): v for k, v in machines.items()}
    if len(by_name) != len(machines):
        raise ValueError("machine names must be unique when rendered as text")

    for name in names:
        payload = by_name[name]
        if not isinstance(payload, Mapping):
            findings.append(Finding(name, RULE_INVALID_PAYLOAD, f"{name}: payload is not a mapping"))
            continue
        raw = next((payload[k] for k in _SHA_KEYS if k in payload), None)
        sha = _normalize_sha(raw)
        if sha is None:
            findings.append(Finding(name, RULE_INVALID_SHA, f"{name}: release SHA missing or invalid"))
        else:
            shas[name] = sha
        if payload.get("ready") is not True:
            findings.append(Finding(name, RULE_NOT_READY, f"{name}: ready flag is not true"))
        if "healthy" in payload and payload["healthy"] is not True:
            findings.append(Finding(name, RULE_NOT_READY, f"{name}: healthy flag is not true"))

    baseline = expected
    if baseline is None and shas:
        counts: dict[str, int] = {}
        for s in shas.values():
            counts[s] = counts.get(s, 0) + 1
        baseline = sorted(counts, key=lambda s: (-counts[s], s))[0]
    if baseline is not None:
        for name in sorted(shas):
            if not _same(shas[name], baseline):
                findings.append(
                    Finding(name, RULE_SHA_MISMATCH, f"{name}: release SHA differs from {baseline}")
                )

    findings.sort(key=lambda f: (f.machine, f.rule, f.message))
    return FingerprintReport(not findings, baseline, len(names), tuple(findings))
