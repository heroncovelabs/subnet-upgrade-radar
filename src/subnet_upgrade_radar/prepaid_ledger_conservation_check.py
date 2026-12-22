"""Conservation audit of prepaid account balances against an append-only ledger.

``audit_prepaid_ledger`` checks that:

* every account balance equals the exact sum of its ledger entries,
* no account balance is negative,
* no account's running ledger balance ever dips below zero (prepaid accounts
  cannot be overdrawn at any point in history),
* ledger sequence numbers are strictly increasing (append-only order),
* every ledger entry references a known account.

Amounts are exact ``Decimal`` values. Floats are rejected because binary
floating point cannot represent most currency amounts exactly. Malformed input
raises ``ValueError``; conservation problems are reported as ``Finding``
objects in a deterministic order so the report is stable across runs.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any

__all__ = [
    "AuditReport",
    "Finding",
    "FindingKind",
    "LedgerEntry",
    "audit_prepaid_ledger",
]

_ZERO = Decimal(0)


def _to_amount(value: Any, name: str) -> Decimal:
    """Convert ``value`` to a finite ``Decimal`` or raise ``ValueError``."""
    if isinstance(value, (bool, float)) or not isinstance(value, (int, str, Decimal)):
        raise ValueError(f"{name} must be an int, str or Decimal, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    return amount


def _to_account_id(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


class FindingKind(str, Enum):
    """Machine-readable category of a conservation finding."""

    SEQUENCE_VIOLATION = "sequence_violation"
    UNKNOWN_ACCOUNT = "unknown_account"
    NEGATIVE_RUNNING_BALANCE = "negative_running_balance"
    BALANCE_MISMATCH = "balance_mismatch"
    NEGATIVE_BALANCE = "negative_balance"


@dataclass(frozen=True)
class LedgerEntry:
    """One append-only ledger entry; positive ``amount`` credits, negative debits."""

    sequence: int
    account_id: str
    amount: Decimal

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be an integer >= 0")
        object.__setattr__(self, "account_id", _to_account_id(self.account_id, "account_id"))
        object.__setattr__(self, "amount", _to_amount(self.amount, "amount"))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> LedgerEntry:
        """Build an entry from a mapping with ``sequence``, ``account_id`` and ``amount`` keys."""
        if not isinstance(data, Mapping):
            raise ValueError(f"ledger entry must be a mapping, got {type(data).__name__}")
        missing = [key for key in ("sequence", "account_id", "amount") if key not in data]
        if missing:
            raise ValueError(f"ledger entry missing keys: {', '.join(missing)}")
        return cls(data["sequence"], data["account_id"], data["amount"])


@dataclass(frozen=True)
class Finding:
    """A single conservation problem."""

    kind: FindingKind
    account_id: str
    detail: str
    sequence: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the finding."""
        return {
            "kind": self.kind.value,
            "account_id": self.account_id,
            "detail": self.detail,
            "sequence": self.sequence,
        }


@dataclass(frozen=True)
class AuditReport:
    """Result of a conservation audit; ``ok`` is true when there are no findings."""

    findings: tuple[Finding, ...]
    ledger_totals: Mapping[str, Decimal]
    accounts_checked: int
    entries_checked: int

    @property
    def ok(self) -> bool:
        """Return whether the audit found no conservation problems."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of the report."""
        return {
            "ok": self.ok,
            "accounts_checked": self.accounts_checked,
            "entries_checked": self.entries_checked,
            "ledger_totals": {key: str(total) for key, total in sorted(self.ledger_totals.items())},
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _normalise_accounts(accounts: Mapping[str, Any]) -> dict[str, Decimal]:
    """Validate ``accounts`` and return stripped ids mapped to ``Decimal`` balances."""
    if not isinstance(accounts, Mapping):
        raise ValueError(f"accounts must be a mapping, got {type(accounts).__name__}")
    balances: dict[str, Decimal] = {}
    for raw_id, raw_balance in accounts.items():
        account_id = _to_account_id(raw_id, "account id")
        if account_id in balances:
            raise ValueError(f"duplicate account id {account_id!r}")
        balances[account_id] = _to_amount(raw_balance, f"balance of {account_id}")
    return balances


def _normalise_entries(ledger: Iterable[LedgerEntry | Mapping[str, Any]]) -> list[LedgerEntry]:
    """Validate ``ledger`` and return its entries as ``LedgerEntry`` objects in input order."""
    if isinstance(ledger, (str, bytes, Mapping)) or not isinstance(ledger, Iterable):
        raise ValueError("ledger must be an iterable of entries")
    return [entry if isinstance(entry, LedgerEntry) else LedgerEntry.from_mapping(entry) for entry in ledger]


def audit_prepaid_ledger(
    accounts: Mapping[str, Any],
    ledger: Iterable[LedgerEntry | Mapping[str, Any]],
) -> AuditReport:
    """Audit prepaid ``accounts`` balances against the append-only ``ledger``.

    ``accounts`` maps account id to its recorded balance. ``ledger`` is the
    entries in append order, as ``LedgerEntry`` objects or mappings. Entries
    are replayed in the given order; findings are sorted by kind, account id
    and sequence. Raises ``ValueError`` for malformed input.
    """
    balances = _normalise_accounts(accounts)
    entries = _normalise_entries(ledger)

    findings: list[Finding] = []
    totals: dict[str, Decimal] = {account_id: _ZERO for account_id in balances}
    overdrawn: set[str] = set()
    previous_sequence: int | None = None

    for entry in entries:
        if previous_sequence is not None and entry.sequence <= previous_sequence:
            findings.append(Finding(
                FindingKind.SEQUENCE_VIOLATION,
                entry.account_id,
                f"sequence {entry.sequence} does not follow {previous_sequence}",
                entry.sequence,
            ))
        previous_sequence = entry.sequence if previous_sequence is None else max(previous_sequence, entry.sequence)

        if entry.account_id not in balances:
            findings.append(Finding(
                FindingKind.UNKNOWN_ACCOUNT,
                entry.account_id,
                f"ledger entry references unknown account {entry.account_id}",
                entry.sequence,
            ))
            continue

        totals[entry.account_id] += entry.amount
        running = totals[entry.account_id]
        if running < 0 and entry.account_id not in overdrawn:
            overdrawn.add(entry.account_id)
            findings.append(Finding(
                FindingKind.NEGATIVE_RUNNING_BALANCE,
                entry.account_id,
                f"running ledger balance fell to {running}",
                entry.sequence,
            ))

    for account_id, balance in balances.items():
        if balance != totals[account_id]:
            findings.append(Finding(
                FindingKind.BALANCE_MISMATCH,
                account_id,
                f"balance {balance} does not equal ledger sum {totals[account_id]}",
            ))
        if balance < 0:
            findings.append(Finding(
                FindingKind.NEGATIVE_BALANCE,
                account_id,
                f"balance {balance} is negative",
            ))

    kind_order = list(FindingKind)
    findings.sort(key=lambda f: (
        kind_order.index(f.kind),
        f.account_id,
        -1 if f.sequence is None else f.sequence,
    ))
    return AuditReport(
        findings=tuple(findings),
        ledger_totals=totals,
        accounts_checked=len(balances),
        entries_checked=len(entries),
    )
