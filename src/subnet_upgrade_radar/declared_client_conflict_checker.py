"""Anti-self-win checks against a declared-client registry (stdlib only).

Miners declare the client accounts they control. A competitive offer is posted
by a client account and awarded to one miner; a miner must never win an offer
posted by a client account it controls, otherwise it could pay itself through
the award flow.

:func:`build_declared_client_registry` validates the declarations and returns
a :class:`DeclaredClientRegistry` that answers "which miners control this
client account?". :func:`eligible_bidders` filters the miners allowed to
compete for one client's offer, and :func:`check_offer_awards` audits a batch
of :class:`OfferAward` records and returns a :class:`ConflictReport` listing
every self-win :class:`ConflictViolation`.

An award conflicts when the winner declared the posting client account
(reason ``"declared_client"``) or when the winner and the client are the same
account (reason ``"same_account"``), declared or not.

Everything is pure and deterministic: accounts are compared exactly after
stripping surrounding whitespace (on-chain addresses are case-sensitive),
registry entries are sorted, and violations follow ascending offer id, so the
same input always yields the same report.

Malformed input raises ``TypeError`` or ``ValueError`` with a clear message.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "REASON_DECLARED_CLIENT",
    "REASON_SAME_ACCOUNT",
    "ClientDeclaration",
    "ConflictReport",
    "ConflictViolation",
    "DeclaredClientRegistry",
    "OfferAward",
    "build_declared_client_registry",
    "check_offer_awards",
    "eligible_bidders",
]

#: The winner declared the posting client account as one it controls.
REASON_DECLARED_CLIENT = "declared_client"
#: The winner is itself the posting client account.
REASON_SAME_ACCOUNT = "same_account"


def _require_account(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where}: must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: must be a non-empty string")
    return text


def _require_iterable(value: object, where: str) -> list[object]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{where}: must be an iterable, got {type(value).__name__}")
    return list(value)


@dataclass(frozen=True)
class ClientDeclaration:
    """One miner and the client accounts it declares as controlled."""

    miner: str
    client_accounts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        miner = _require_account(self.miner, "ClientDeclaration.miner")
        object.__setattr__(self, "miner", miner)
        items = _require_iterable(self.client_accounts, f"miner {miner!r} client_accounts")
        accounts = {
            _require_account(item, f"miner {miner!r} client account") for item in items
        }
        object.__setattr__(self, "client_accounts", tuple(sorted(accounts)))


@dataclass(frozen=True)
class OfferAward:
    """A competitive offer posted by ``client_account`` and awarded to ``winner``."""

    offer_id: str
    client_account: str
    winner: str

    def __post_init__(self) -> None:
        offer_id = _require_account(self.offer_id, "OfferAward.offer_id")
        object.__setattr__(self, "offer_id", offer_id)
        where = f"offer {offer_id!r}"
        object.__setattr__(
            self, "client_account", _require_account(self.client_account, f"{where} client_account")
        )
        object.__setattr__(self, "winner", _require_account(self.winner, f"{where} winner"))


@dataclass(frozen=True)
class DeclaredClientRegistry:
    """Validated mapping of client accounts to the miners that declared them."""

    declarations: tuple[ClientDeclaration, ...] = ()

    def controllers_of(self, client_account: str) -> tuple[str, ...]:
        """Return the miners (sorted) that declared ``client_account``."""
        account = _require_account(client_account, "client_account")
        return tuple(
            declaration.miner
            for declaration in self.declarations
            if account in declaration.client_accounts
        )

    def is_conflicted(self, miner: str, client_account: str) -> bool:
        """Return ``True`` when ``miner`` may not win offers from ``client_account``."""
        return self.conflict_reason(miner, client_account) is not None

    def conflict_reason(self, miner: str, client_account: str) -> str | None:
        """Return the self-win reason for ``miner`` on ``client_account``, or ``None``."""
        miner_id = _require_account(miner, "miner")
        account = _require_account(client_account, "client_account")
        if miner_id == account:
            return REASON_SAME_ACCOUNT
        if miner_id in self.controllers_of(account):
            return REASON_DECLARED_CLIENT
        return None

    def to_dict(self) -> dict[str, list[str]]:
        return {
            declaration.miner: list(declaration.client_accounts)
            for declaration in self.declarations
        }


@dataclass(frozen=True)
class ConflictViolation:
    """An award whose winner controls the posting client account."""

    offer_id: str
    client_account: str
    winner: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "offer_id": self.offer_id,
            "client_account": self.client_account,
            "winner": self.winner,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConflictReport:
    """Deterministic result of auditing offer awards against the registry."""

    awards_checked: int = 0
    violations: tuple[ConflictViolation, ...] = ()

    @property
    def passed(self) -> bool:
        """``True`` when no award went to a miner controlling the client."""
        return not self.violations

    @property
    def offending_miners(self) -> tuple[str, ...]:
        """Distinct winners with at least one violation, sorted."""
        return tuple(sorted({violation.winner for violation in self.violations}))

    def to_dict(self) -> dict[str, object]:
        return {
            "awards_checked": self.awards_checked,
            "passed": self.passed,
            "violations": [violation.to_dict() for violation in self.violations],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def _coerce_declaration(item: object, where: str) -> ClientDeclaration:
    if isinstance(item, ClientDeclaration):
        return item
    if isinstance(item, Mapping):
        for key in ("miner", "client_accounts"):
            if key not in item:
                raise ValueError(f"{where}: missing required key {key!r}")
        return ClientDeclaration(item["miner"], item["client_accounts"])
    if isinstance(item, tuple) and len(item) == 2:
        return ClientDeclaration(item[0], item[1])
    raise TypeError(
        f"{where}: expected (miner, client_accounts) pair or mapping, got {type(item).__name__}"
    )


def build_declared_client_registry(declarations: Iterable[object]) -> DeclaredClientRegistry:
    """Validate ``declarations`` and return a registry sorted by miner.

    Each item is a :class:`ClientDeclaration`, a ``(miner, client_accounts)``
    pair, or a mapping with ``miner`` and ``client_accounts`` keys. A miner may
    declare itself only once; several miners may declare the same client.
    """
    items = _require_iterable(declarations, "declarations")
    parsed: dict[str, ClientDeclaration] = {}
    for position, item in enumerate(items):
        declaration = _coerce_declaration(item, f"declaration[{position}]")
        if declaration.miner in parsed:
            raise ValueError(
                f"declaration[{position}]: duplicate declaration for miner {declaration.miner!r}"
            )
        parsed[declaration.miner] = declaration
    return DeclaredClientRegistry(tuple(parsed[miner] for miner in sorted(parsed)))


def eligible_bidders(
    registry: DeclaredClientRegistry, client_account: str, bidders: Iterable[str]
) -> tuple[str, ...]:
    """Return the distinct bidders allowed to win ``client_account``'s offer, sorted."""
    if not isinstance(registry, DeclaredClientRegistry):
        raise TypeError("registry must be a DeclaredClientRegistry")
    account = _require_account(client_account, "client_account")
    candidates = {
        _require_account(bidder, f"bidder[{position}]")
        for position, bidder in enumerate(_require_iterable(bidders, "bidders"))
    }
    return tuple(
        bidder for bidder in sorted(candidates) if not registry.is_conflicted(bidder, account)
    )


def _coerce_award(item: object, where: str) -> OfferAward:
    if isinstance(item, OfferAward):
        return item
    if isinstance(item, Mapping):
        for key in ("offer_id", "client_account", "winner"):
            if key not in item:
                raise ValueError(f"{where}: missing required key {key!r}")
        return OfferAward(item["offer_id"], item["client_account"], item["winner"])
    raise TypeError(f"{where}: expected OfferAward or mapping, got {type(item).__name__}")


def check_offer_awards(
    registry: DeclaredClientRegistry, awards: Iterable[object]
) -> ConflictReport:
    """Audit ``awards`` and report every self-win, ordered by offer id.

    Each award is an :class:`OfferAward` or a mapping with ``offer_id``,
    ``client_account`` and ``winner`` keys. Offer ids must be unique.
    """
    if not isinstance(registry, DeclaredClientRegistry):
        raise TypeError("registry must be a DeclaredClientRegistry")
    parsed: dict[str, OfferAward] = {}
    for position, item in enumerate(_require_iterable(awards, "awards")):
        award = _coerce_award(item, f"award[{position}]")
        if award.offer_id in parsed:
            raise ValueError(f"award[{position}]: duplicate offer id {award.offer_id!r}")
        parsed[award.offer_id] = award

    violations: list[ConflictViolation] = []
    for offer_id in sorted(parsed):
        award = parsed[offer_id]
        reason = registry.conflict_reason(award.winner, award.client_account)
        if reason is not None:
            violations.append(
                ConflictViolation(offer_id, award.client_account, award.winner, reason)
            )
    return ConflictReport(awards_checked=len(parsed), violations=tuple(violations))
