"""Audit hotkey bindings for UID uniqueness, verification and single-UID compliance.

Each record is a mapping::

    {"hotkey": "hk-a", "uid": 3, "netuid": 7, "verified": True, "worker": "w1"}

``hotkey`` (non-blank str), ``uid`` (non-negative int, not bool) and
``verified`` (bool) are required; ``netuid`` (non-negative int, default 0) and
``worker`` (non-blank str, optional) are optional. Inputs are injected; no I/O
or clock is used, so equal inputs give equal findings.

Rules, per (netuid):

* ``HBH000`` invalid record (reported as an error, other rules skip it).
* ``HBH001`` one UID is bound to more than one hotkey.
* ``HBH002`` a binding is not verified.
* ``HBH003`` one hotkey, including all its workers, is bound to more than one
  UID; multi-worker hotkeys must share a single UID.

Graded status: ``pass`` with no findings, ``fail`` otherwise. Public repo and
private repo labels are free-form text and never interpreted here.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BindingFinding",
    "HotkeyBindingAudit",
    "RULE_INVALID_RECORD",
    "RULE_MULTI_UID_HOTKEY",
    "RULE_UNVERIFIED",
    "RULE_UID_COLLISION",
    "audit_hotkey_bindings",
    "render_markdown",
]

RULE_INVALID_RECORD = "HBH000"
RULE_UID_COLLISION = "HBH001"
RULE_UNVERIFIED = "HBH002"
RULE_MULTI_UID_HOTKEY = "HBH003"


@dataclass(frozen=True)
class BindingFinding:
    rule: str
    netuid: int | None
    hotkey: str | None
    uid: int | None
    message: str


@dataclass(frozen=True)
class HotkeyBindingAudit:
    graded: str
    record_count: int
    findings: tuple[BindingFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _invalid(index: int, reason: str) -> BindingFinding:
    return BindingFinding(RULE_INVALID_RECORD, None, None, None, f"record {index}: {reason}")


def audit_hotkey_bindings(records: Iterable[Mapping[str, object]]) -> HotkeyBindingAudit:
    """Audit binding records; malformed records become findings.

    Raises ``TypeError`` if ``records`` is not an iterable of records
    (a str, bytes or mapping is rejected).
    """
    if isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    try:
        items = list(records)
    except TypeError as exc:
        raise TypeError("records must be an iterable of mappings") from exc

    findings: list[BindingFinding] = []
    valid: list[tuple[int, str, int, int, bool]] = []
    for i, rec in enumerate(items):
        if not isinstance(rec, Mapping):
            findings.append(_invalid(i, "not a mapping"))
            continue
        hotkey = rec.get("hotkey")
        uid = rec.get("uid")
        netuid = rec.get("netuid", 0)
        verified = rec.get("verified")
        worker = rec.get("worker")
        problems = []
        if not isinstance(hotkey, str) or not hotkey.strip():
            problems.append("hotkey must be a non-blank string")
        if not _is_int(uid) or uid < 0:
            problems.append("uid must be a non-negative integer")
        if not _is_int(netuid) or netuid < 0:
            problems.append("netuid must be a non-negative integer")
        if not isinstance(verified, bool):
            problems.append("verified must be a boolean")
        if worker is not None and (not isinstance(worker, str) or not worker.strip()):
            problems.append("worker must be a non-blank string when present")
        if problems:
            findings.extend(_invalid(i, p) for p in problems)
            continue
        valid.append((i, hotkey.strip(), uid, netuid, verified))  # type: ignore[union-attr,arg-type]

    uid_hotkeys: dict[tuple[int, int], list[str]] = {}
    hotkey_uids: dict[tuple[int, str], list[int]] = {}
    for _, hk, uid, netuid, verified in valid:
        hks = uid_hotkeys.setdefault((netuid, uid), [])
        if hk not in hks:
            hks.append(hk)
        uids = hotkey_uids.setdefault((netuid, hk), [])
        if uid not in uids:
            uids.append(uid)
        if not verified:
            findings.append(BindingFinding(
                RULE_UNVERIFIED, netuid, hk, uid,
                f"hotkey {hk} binding to uid {uid} on netuid {netuid} is not verified"))

    for (netuid, uid), hks in sorted(uid_hotkeys.items()):
        if len(hks) > 1:
            findings.append(BindingFinding(
                RULE_UID_COLLISION, netuid, None, uid,
                f"uid {uid} on netuid {netuid} is bound to {len(hks)} hotkeys: "
                + ", ".join(sorted(hks))))
    for (netuid, hk), uids in sorted(hotkey_uids.items()):
        if len(uids) > 1:
            findings.append(BindingFinding(
                RULE_MULTI_UID_HOTKEY, netuid, hk, None,
                f"hotkey {hk} on netuid {netuid} is bound to {len(uids)} uids: "
                + ", ".join(str(u) for u in sorted(uids))))

    findings.sort(key=lambda f: (f.rule, -1 if f.netuid is None else f.netuid,
                                 f.hotkey or "", -1 if f.uid is None else f.uid, f.message))
    return HotkeyBindingAudit("fail" if findings else "pass", len(items), tuple(findings))


def render_markdown(audit: HotkeyBindingAudit) -> str:
    """Render an audit as markdown signed by The Ormas team."""
    lines = [
        "# Hotkey binding health audit",
        "",
        f"Graded: {audit.graded}",
        f"Records: {audit.record_count}",
        f"Findings: {len(audit.findings)}",
        "",
    ]
    lines.extend(f"- [{f.rule}] {f.message}" for f in audit.findings)
    if audit.findings:
        lines.append("")
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"
