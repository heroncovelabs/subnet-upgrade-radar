"""Miner org-cap vs runner-token-cap consistency checker (stdlib only).

A miner org grants each miner a ``daily_claim_cap`` ceiling. Runners claim
work with tokens that carry their own ``daily_claim_cap``. The effective
ceiling for a miner is the smaller of its org cap and the sum of its runner
token caps, so a token ceiling set below the org cap silently throttles an
approved miner: the org says yes, the runner never asks.

Inputs are plain mappings:

* org caps: ``miner_id`` (non-blank string), ``approved`` (bool) and
  ``daily_claim_cap`` (non-negative int).
* runner tokens: ``token_id`` (non-blank string), ``miner_id`` and
  ``daily_claim_cap`` (non-negative int).

:func:`reconcile_caps` reports, ordered by ``(miner_id, kind)``:

* ``silent_throttle`` (error): approved miner whose token ceiling is below
  its org cap.
* ``missing_token`` (error): approved miner with a positive org cap and no
  runner token at all.
* ``token_exceeds_org`` (warning): token ceiling above the org cap; the org
  cap binds and the token is over-provisioned.
* ``unapproved_token`` (warning): runner tokens for a miner the org has not
  approved.
* ``orphan_token`` (warning): runner tokens for a miner unknown to the org.

Only the allow-listed fields above are read. Nothing reads the clock, so
repeated runs and renders are byte-identical.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SIGNATURE",
    "CapFinding",
    "OrgCap",
    "ReconcileReport",
    "RunnerTokenCap",
    "parse_org_caps",
    "parse_runner_tokens",
    "reconcile_caps",
    "render_reconcile_markdown",
]

SIGNATURE = "The Ormas team"
ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class OrgCap:
    miner_id: str
    approved: bool
    daily_claim_cap: int


@dataclass(frozen=True)
class RunnerTokenCap:
    token_id: str
    miner_id: str
    daily_claim_cap: int


@dataclass(frozen=True)
class CapFinding:
    miner_id: str
    kind: str
    severity: str
    org_cap: int | None
    token_cap: int
    token_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class ReconcileReport:
    findings: tuple[CapFinding, ...]
    miners_checked: int
    tokens_checked: int

    @property
    def ok(self) -> bool:
        return not any(f.severity == ERROR for f in self.findings)

    @property
    def throttled_miners(self) -> tuple[str, ...]:
        return tuple(
            f.miner_id for f in self.findings if f.kind in ("silent_throttle", "missing_token")
        )


def _require_id(record: Mapping[str, Any], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be a non-blank string")
    return value.strip()


def _require_cap(record: Mapping[str, Any], where: str) -> int:
    value = record.get("daily_claim_cap")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: daily_claim_cap must be an int")
    if value < 0:
        raise ValueError(f"{where}: daily_claim_cap must be >= 0, got {value}")
    return value


def _require_mapping(record: object, where: str) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(record).__name__}")
    return record


def parse_org_caps(records: Iterable[Mapping[str, Any]]) -> dict[str, OrgCap]:
    """Validate org cap records and index them by ``miner_id``."""
    caps: dict[str, OrgCap] = {}
    for index, raw in enumerate(records):
        where = f"org cap #{index}"
        record = _require_mapping(raw, where)
        miner_id = _require_id(record, "miner_id", where)
        approved = record.get("approved")
        if not isinstance(approved, bool):
            raise ValueError(f"{where}: approved must be a bool")
        if miner_id in caps:
            raise ValueError(f"{where}: duplicate miner_id {miner_id!r}")
        caps[miner_id] = OrgCap(miner_id, approved, _require_cap(record, where))
    return caps


def parse_runner_tokens(records: Iterable[Mapping[str, Any]]) -> list[RunnerTokenCap]:
    """Validate runner token records; token ids must be unique."""
    tokens: list[RunnerTokenCap] = []
    seen: set[str] = set()
    for index, raw in enumerate(records):
        where = f"runner token #{index}"
        record = _require_mapping(raw, where)
        token_id = _require_id(record, "token_id", where)
        miner_id = _require_id(record, "miner_id", where)
        if token_id in seen:
            raise ValueError(f"{where}: duplicate token_id {token_id!r}")
        seen.add(token_id)
        tokens.append(RunnerTokenCap(token_id, miner_id, _require_cap(record, where)))
    return tokens


def _check_miner(org: OrgCap, tokens: list[RunnerTokenCap]) -> CapFinding | None:
    token_ids = tuple(sorted(t.token_id for t in tokens))
    token_cap = sum(t.daily_claim_cap for t in tokens)
    miner_id, org_cap = org.miner_id, org.daily_claim_cap

    def finding(kind: str, severity: str, detail: str) -> CapFinding:
        return CapFinding(miner_id, kind, severity, org_cap, token_cap, token_ids, detail)

    if not org.approved:
        if not tokens:
            return None
        return finding(
            "unapproved_token",
            WARNING,
            f"Miner {miner_id} is not approved but holds {len(tokens)} runner token(s).",
        )
    if not tokens:
        if org_cap == 0:
            return None
        return finding(
            "missing_token",
            ERROR,
            f"Approved miner {miner_id} has org cap {org_cap} but no runner token; "
            f"all {org_cap} daily claims are blocked.",
        )
    if token_cap < org_cap:
        return finding(
            "silent_throttle",
            ERROR,
            f"Approved miner {miner_id} is throttled: runner token cap {token_cap} is below "
            f"org cap {org_cap} ({org_cap - token_cap} daily claims lost).",
        )
    if token_cap > org_cap:
        return finding(
            "token_exceeds_org",
            WARNING,
            f"Runner token cap {token_cap} for miner {miner_id} exceeds org cap {org_cap}; "
            f"the org cap binds.",
        )
    return None


def reconcile_caps(
    org_caps: Iterable[Mapping[str, Any]],
    runner_tokens: Iterable[Mapping[str, Any]],
) -> ReconcileReport:
    """Compare org caps with runner token caps and report every mismatch."""
    orgs = parse_org_caps(org_caps)
    tokens = parse_runner_tokens(runner_tokens)

    by_miner: dict[str, list[RunnerTokenCap]] = {}
    for token in tokens:
        by_miner.setdefault(token.miner_id, []).append(token)

    findings: list[CapFinding] = []
    for miner_id, org in orgs.items():
        result = _check_miner(org, by_miner.get(miner_id, []))
        if result is not None:
            findings.append(result)
    for miner_id, miner_tokens in by_miner.items():
        if miner_id in orgs:
            continue
        findings.append(
            CapFinding(
                miner_id=miner_id,
                kind="orphan_token",
                severity=WARNING,
                org_cap=None,
                token_cap=sum(t.daily_claim_cap for t in miner_tokens),
                token_ids=tuple(sorted(t.token_id for t in miner_tokens)),
                detail=f"Miner {miner_id} holds {len(miner_tokens)} runner token(s) "
                f"but has no org cap.",
            )
        )
    findings.sort(key=lambda f: (f.miner_id, f.kind))
    return ReconcileReport(tuple(findings), len(orgs), len(tokens))


def render_reconcile_markdown(report: ReconcileReport) -> str:
    """Render a deterministic Markdown summary signed by :data:`SIGNATURE`."""
    status = "PASS" if report.ok else "FAIL"
    lines = [
        "# Org cap vs runner token cap reconciliation",
        "",
        f"Status: **{status}** ({report.miners_checked} miners, "
        f"{report.tokens_checked} runner tokens, {len(report.findings)} findings)",
        "",
    ]
    if report.findings:
        lines += [
            "| Miner | Kind | Severity | Org cap | Token cap | Tokens |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for f in report.findings:
            org_cap = "-" if f.org_cap is None else str(f.org_cap)
            tokens = ", ".join(f.token_ids) or "-"
            lines.append(
                f"| {f.miner_id} | {f.kind} | {f.severity} | {org_cap} | {f.token_cap} | {tokens} |"
            )
    else:
        lines.append("No cap mismatches found.")
    lines += ["", f"-- {SIGNATURE}", ""]
    return "\n".join(lines)
