"""Hard spend ceilings, circuit breakers and idempotent dedup for subnet workflows.

``MultiSubnetGuard`` decides whether a single spend (USD and/or alpha) may go
ahead. It enforces:

* per-workflow USD and alpha ceilings (summed across every subnet),
* per-subnet USD and alpha ceilings (summed across every workflow),
* a per-subnet circuit breaker that trips after N consecutive errors,
* an idempotency-key cache so a retried request is never charged twice.

Every refusal is returned as a ``SpendDecision`` carrying a ``RefusalReason``
instead of raising, so callers can log or branch on it. Amounts are tracked as
``Decimal`` for exact, deterministic arithmetic. Idempotency keys are never
echoed back in decisions or snapshots, since callers may derive them from
secrets.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any

__all__ = [
    "MultiSubnetGuard",
    "RefusalReason",
    "SpendDecision",
    "SpendLedger",
    "SpendPolicy",
    "SpendTotals",
]

_ZERO = Decimal(0)


def _to_amount(value: Any, name: str) -> Decimal:
    """Convert ``value`` to a finite, non-negative ``Decimal`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    try:
        amount = Decimal(str(value).strip()) if not isinstance(value, Decimal) else value
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative")
    return amount


def _to_positive_int(value: Any, name: str) -> int:
    """Return ``value`` if it is an ``int`` >= 1, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _to_netuid(value: Any) -> int:
    """Return ``value`` if it is a valid subnet id (``int`` >= 0), else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("netuid must be an integer >= 0")
    return value


def _to_identifier(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


class RefusalReason(str, Enum):
    """Machine-readable reason a spend was refused."""

    INVALID_REQUEST = "invalid_request"
    DUPLICATE_REQUEST = "duplicate_request"
    CIRCUIT_OPEN = "circuit_open"
    WORKFLOW_USD_CEILING = "workflow_usd_ceiling"
    WORKFLOW_ALPHA_CEILING = "workflow_alpha_ceiling"
    SUBNET_USD_CEILING = "subnet_usd_ceiling"
    SUBNET_ALPHA_CEILING = "subnet_alpha_ceiling"


@dataclass(frozen=True)
class SpendPolicy:
    """Hard limits applied by ``MultiSubnetGuard``.

    Ceilings are inclusive: a spend that brings a total exactly to its ceiling
    is allowed. Numeric ceilings accept ``int``, ``float``, ``str`` or
    ``Decimal`` and are normalised to ``Decimal``; invalid values raise
    ``ValueError`` at construction time.
    """

    max_workflow_usd: Decimal
    max_workflow_alpha: Decimal
    max_subnet_usd: Decimal
    max_subnet_alpha: Decimal
    max_consecutive_errors: int = 3
    idempotency_cache_size: int = 1024

    def __post_init__(self) -> None:
        for name in ("max_workflow_usd", "max_workflow_alpha", "max_subnet_usd", "max_subnet_alpha"):
            object.__setattr__(self, name, _to_amount(getattr(self, name), name))
        _to_positive_int(self.max_consecutive_errors, "max_consecutive_errors")
        _to_positive_int(self.idempotency_cache_size, "idempotency_cache_size")


@dataclass(frozen=True)
class SpendTotals:
    """Accumulated USD and alpha spend."""

    usd: Decimal = _ZERO
    alpha: Decimal = _ZERO

    def plus(self, usd: Decimal, alpha: Decimal) -> SpendTotals:
        """Return new totals with ``usd`` and ``alpha`` added."""
        return SpendTotals(usd=self.usd + usd, alpha=self.alpha + alpha)


@dataclass(frozen=True)
class SpendDecision:
    """Outcome of a spend request; ``reason`` is ``None`` when allowed."""

    allowed: bool
    reason: RefusalReason | None
    detail: str
    workflow_id: str | None = None
    netuid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the decision."""
        return {
            "allowed": self.allowed,
            "reason": self.reason.value if self.reason else None,
            "detail": self.detail,
            "workflow_id": self.workflow_id,
            "netuid": self.netuid,
        }


class SpendLedger:
    """Running USD/alpha totals per workflow and per subnet."""

    def __init__(self) -> None:
        self._workflows: dict[str, SpendTotals] = {}
        self._subnets: dict[int, SpendTotals] = {}

    def workflow_totals(self, workflow_id: str) -> SpendTotals:
        """Return totals recorded for ``workflow_id`` (zero if unknown)."""
        return self._workflows.get(workflow_id, SpendTotals())

    def subnet_totals(self, netuid: int) -> SpendTotals:
        """Return totals recorded for ``netuid`` (zero if unknown)."""
        return self._subnets.get(netuid, SpendTotals())

    def record(self, workflow_id: str, netuid: int, usd: Any = 0, alpha: Any = 0) -> None:
        """Add a spend to both the workflow and subnet totals.

        Raises ``ValueError`` for malformed identifiers or amounts; nothing is
        recorded in that case.
        """
        workflow_id = _to_identifier(workflow_id, "workflow_id")
        netuid = _to_netuid(netuid)
        usd_amount = _to_amount(usd, "usd")
        alpha_amount = _to_amount(alpha, "alpha")
        self._workflows[workflow_id] = self.workflow_totals(workflow_id).plus(usd_amount, alpha_amount)
        self._subnets[netuid] = self.subnet_totals(netuid).plus(usd_amount, alpha_amount)

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of all totals."""
        return {
            "workflows": {
                key: {"usd": str(t.usd), "alpha": str(t.alpha)}
                for key, t in sorted(self._workflows.items())
            },
            "subnets": {
                str(key): {"usd": str(t.usd), "alpha": str(t.alpha)}
                for key, t in sorted(self._subnets.items())
            },
        }


class MultiSubnetGuard:
    """Gatekeeper that authorises spends against a ``SpendPolicy``.

    ``authorize`` never raises for bad request data; it returns a refusal with
    ``RefusalReason.INVALID_REQUEST`` instead.
    """

    def __init__(self, policy: SpendPolicy, ledger: SpendLedger | None = None) -> None:
        if not isinstance(policy, SpendPolicy):
            raise TypeError("policy must be a SpendPolicy")
        self.policy = policy
        self.ledger = ledger if ledger is not None else SpendLedger()
        self._errors: dict[int, int] = {}
        self._seen_keys: OrderedDict[str, None] = OrderedDict()

    def authorize(
        self,
        workflow_id: Any,
        netuid: Any,
        *,
        usd: Any = 0,
        alpha: Any = 0,
        idempotency_key: Any,
    ) -> SpendDecision:
        """Check a spend and, if allowed, record it in the ledger.

        Checks run in a fixed order: input validation, idempotency dedup,
        circuit breaker, workflow USD/alpha ceilings, subnet USD/alpha
        ceilings. The first failing check determines the refusal reason.
        Only allowed spends consume their idempotency key.
        """
        try:
            workflow_id = _to_identifier(workflow_id, "workflow_id")
            netuid = _to_netuid(netuid)
            usd_amount = _to_amount(usd, "usd")
            alpha_amount = _to_amount(alpha, "alpha")
            key = _to_identifier(idempotency_key, "idempotency_key")
        except ValueError as exc:
            return SpendDecision(False, RefusalReason.INVALID_REQUEST, str(exc))

        def refuse(reason: RefusalReason, detail: str) -> SpendDecision:
            return SpendDecision(False, reason, detail, workflow_id, netuid)

        if key in self._seen_keys:
            self._seen_keys.move_to_end(key)
            return refuse(RefusalReason.DUPLICATE_REQUEST, "idempotency key already used")
        if self.is_circuit_open(netuid):
            return refuse(
                RefusalReason.CIRCUIT_OPEN,
                f"subnet {netuid} circuit open after {self.consecutive_errors(netuid)} consecutive errors",
            )

        workflow = self.ledger.workflow_totals(workflow_id).plus(usd_amount, alpha_amount)
        subnet = self.ledger.subnet_totals(netuid).plus(usd_amount, alpha_amount)
        policy = self.policy
        ceilings = (
            (RefusalReason.WORKFLOW_USD_CEILING, "workflow USD", workflow.usd, policy.max_workflow_usd),
            (RefusalReason.WORKFLOW_ALPHA_CEILING, "workflow alpha", workflow.alpha, policy.max_workflow_alpha),
            (RefusalReason.SUBNET_USD_CEILING, "subnet USD", subnet.usd, policy.max_subnet_usd),
            (RefusalReason.SUBNET_ALPHA_CEILING, "subnet alpha", subnet.alpha, policy.max_subnet_alpha),
        )
        for reason, label, projected, ceiling in ceilings:
            if projected > ceiling:
                return refuse(reason, f"{label} total {projected} would exceed ceiling {ceiling}")

        self.ledger.record(workflow_id, netuid, usd_amount, alpha_amount)
        self._remember(key)
        return SpendDecision(True, None, "allowed", workflow_id, netuid)

    def record_error(self, netuid: int) -> int:
        """Register a failed operation on ``netuid``; return the consecutive error count."""
        netuid = _to_netuid(netuid)
        self._errors[netuid] = self._errors.get(netuid, 0) + 1
        return self._errors[netuid]

    def record_success(self, netuid: int) -> None:
        """Clear the error streak for ``netuid`` unless its breaker has already tripped."""
        netuid = _to_netuid(netuid)
        if not self.is_circuit_open(netuid):
            self._errors.pop(netuid, None)

    def reset_breaker(self, netuid: int) -> None:
        """Manually close the breaker for ``netuid`` and clear its error streak."""
        self._errors.pop(_to_netuid(netuid), None)

    def consecutive_errors(self, netuid: int) -> int:
        """Return the current consecutive error count for ``netuid``."""
        return self._errors.get(_to_netuid(netuid), 0)

    def is_circuit_open(self, netuid: int) -> bool:
        """Return whether ``netuid`` has hit ``max_consecutive_errors``."""
        return self.consecutive_errors(netuid) >= self.policy.max_consecutive_errors

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of guard state.

        Idempotency keys are reported only as a count so they cannot leak.
        """
        return {
            "ledger": self.ledger.snapshot(),
            "consecutive_errors": {str(k): v for k, v in sorted(self._errors.items())},
            "open_circuits": sorted(k for k in self._errors if self.is_circuit_open(k)),
            "idempotency_keys_cached": len(self._seen_keys),
        }

    def _remember(self, key: str) -> None:
        """Cache ``key``, evicting the least recently used entry beyond capacity."""
        self._seen_keys[key] = None
        while len(self._seen_keys) > self.policy.idempotency_cache_size:
            self._seen_keys.popitem(last=False)
