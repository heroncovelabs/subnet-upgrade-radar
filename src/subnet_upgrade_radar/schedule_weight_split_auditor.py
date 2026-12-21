"""Subnet emission schedule weight-split auditor (stdlib only).

Each epoch of an emission schedule splits emission into five shares:
``owner``, ``validator``, ``miner``, ``gamma`` and ``recycle``.  The auditor
checks that every epoch's shares are valid and sum to the expected total
(default ``1``), and flags per-epoch drift of each share against a target
share.  All arithmetic is exact (:class:`~fractions.Fraction`); no floats,
clock or randomness are used, so results are deterministic.

Shares are ``int``, ``Decimal`` or decimal ``str`` values (``float`` and
``bool`` are rejected).  Reported numbers are :class:`~decimal.Decimal`
quantized half-to-even to :data:`SHARE_QUANTUM`.

Findings:

* ``"negative_share"`` -- a share is below zero;
* ``"sum_mismatch"`` -- ``|sum - total| > sum_tolerance``;
* ``"drift"`` -- ``|share - target| > drift_tolerance``.

Tolerances are inclusive: a deviation equal to the tolerance passes.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Mapping, Optional, Tuple

COMPONENTS: Tuple[str, ...] = ("owner", "validator", "miner", "gamma", "recycle")
SHARE_DECIMALS = 6
SHARE_QUANTUM = Decimal(1).scaleb(-SHARE_DECIMALS)
DEFAULT_TOTAL = Decimal(1)
DEFAULT_SUM_TOLERANCE = Decimal("0.000001")
DEFAULT_DRIFT_TOLERANCE = Decimal("0.01")

FINDING_NEGATIVE = "negative_share"
FINDING_SUM = "sum_mismatch"
FINDING_DRIFT = "drift"


def _frac(value: Any, name: str) -> Fraction:
    if isinstance(value, (bool, float)):
        raise ValueError(f"{name} must be an int, Decimal or decimal string")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{name} is not a decimal number: {value!r}") from None
    if not isinstance(value, Decimal):
        raise ValueError(f"{name} must be an int, Decimal or decimal string")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    return Fraction(value)


def _q(value: Fraction) -> Decimal:
    """Quantize half-to-even to SHARE_QUANTUM with exact integer arithmetic."""
    scaled = value * 10**SHARE_DECIMALS
    q, r = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * r
    if twice > scaled.denominator or (twice == scaled.denominator and q % 2 == 1):
        q += 1
    return Decimal(q).scaleb(-SHARE_DECIMALS).quantize(SHARE_QUANTUM)


@dataclass(frozen=True)
class WeightSplit:
    """Five-way split of one epoch's emission."""

    owner: Any
    validator: Any
    miner: Any
    gamma: Any
    recycle: Any

    def __post_init__(self) -> None:
        for c in COMPONENTS:
            _frac(getattr(self, c), c)

    def fractions(self) -> Mapping[str, Fraction]:
        return {c: _frac(getattr(self, c), c) for c in COMPONENTS}

    @classmethod
    def coerce(cls, obj: Any) -> "WeightSplit":
        if isinstance(obj, WeightSplit):
            return obj
        if isinstance(obj, Mapping):
            missing = [c for c in COMPONENTS if c not in obj]
            if missing:
                raise ValueError("split is missing: " + ", ".join(missing))
            return cls(**{c: obj[c] for c in COMPONENTS})
        raise ValueError("split must be a WeightSplit or mapping")


@dataclass(frozen=True)
class Finding:
    epoch: int
    kind: str
    component: Optional[str]
    observed: Decimal
    expected: Decimal
    deviation: Decimal


@dataclass(frozen=True)
class EpochAudit:
    epoch: int
    total: Decimal
    findings: Tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


@dataclass(frozen=True)
class ScheduleAudit:
    epochs: Tuple[EpochAudit, ...]

    @property
    def ok(self) -> bool:
        return all(e.ok for e in self.epochs)

    @property
    def findings(self) -> Tuple[Finding, ...]:
        return tuple(f for e in self.epochs for f in e.findings)

    @property
    def flagged_epochs(self) -> Tuple[int, ...]:
        return tuple(e.epoch for e in self.epochs if not e.ok)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "flagged_epochs": list(self.flagged_epochs),
            "epochs": [
                {
                    "epoch": e.epoch,
                    "total": str(e.total),
                    "ok": e.ok,
                    "findings": [
                        {
                            "kind": f.kind,
                            "component": f.component,
                            "observed": str(f.observed),
                            "expected": str(f.expected),
                            "deviation": str(f.deviation),
                        }
                        for f in e.findings
                    ],
                }
                for e in self.epochs
            ],
        }


def _tol(value: Any, name: str) -> Fraction:
    f = _frac(value, name)
    if f < 0:
        raise ValueError(f"{name} must be non-negative")
    return f


def audit_epoch(
    epoch: int,
    split: Any,
    targets: Any,
    *,
    total: Any = DEFAULT_TOTAL,
    sum_tolerance: Any = DEFAULT_SUM_TOLERANCE,
    drift_tolerance: Any = DEFAULT_DRIFT_TOLERANCE,
) -> EpochAudit:
    """Audit one epoch's split against ``targets``."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a non-negative int")
    shares = WeightSplit.coerce(split).fractions()
    tgt = WeightSplit.coerce(targets).fractions()
    want = _frac(total, "total")
    stol = _tol(sum_tolerance, "sum_tolerance")
    dtol = _tol(drift_tolerance, "drift_tolerance")

    findings = []
    zero = Fraction(0)
    for c in COMPONENTS:
        if shares[c] < 0:
            findings.append(Finding(epoch, FINDING_NEGATIVE, c, _q(shares[c]), _q(zero), _q(shares[c])))
    actual = sum(shares.values(), zero)
    if abs(actual - want) > stol:
        findings.append(Finding(epoch, FINDING_SUM, None, _q(actual), _q(want), _q(actual - want)))
    for c in COMPONENTS:
        dev = shares[c] - tgt[c]
        if abs(dev) > dtol:
            findings.append(Finding(epoch, FINDING_DRIFT, c, _q(shares[c]), _q(tgt[c]), _q(dev)))
    return EpochAudit(epoch, _q(actual), tuple(findings))


def audit_schedule(
    schedule: Iterable[Any],
    targets: Any,
    *,
    total: Any = DEFAULT_TOTAL,
    sum_tolerance: Any = DEFAULT_SUM_TOLERANCE,
    drift_tolerance: Any = DEFAULT_DRIFT_TOLERANCE,
) -> ScheduleAudit:
    """Audit ``(epoch, split)`` pairs or mappings carrying an ``epoch`` key.

    Epochs are reported in ascending order; duplicates are rejected.
    """
    items = []
    for entry in schedule:
        if isinstance(entry, Mapping):
            if "epoch" not in entry:
                raise ValueError("schedule entry is missing 'epoch'")
            items.append((entry["epoch"], entry))
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            items.append((entry[0], entry[1]))
        else:
            raise ValueError("schedule entry must be a mapping or (epoch, split) pair")
    seen = set()
    for ep, _ in items:
        if isinstance(ep, bool) or not isinstance(ep, int) or ep < 0:
            raise ValueError("epoch must be a non-negative int")
        if ep in seen:
            raise ValueError(f"duplicate epoch {ep!r}")
        seen.add(ep)
    items.sort(key=lambda p: p[0])
    return ScheduleAudit(
        tuple(
            audit_epoch(ep, sp, targets, total=total, sum_tolerance=sum_tolerance,
                        drift_tolerance=drift_tolerance)
            for ep, sp in items
        )
    )
