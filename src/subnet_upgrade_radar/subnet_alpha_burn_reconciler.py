"""Reconcile subnet alpha emission splits across five buckets (stdlib only).

Each record describes one subnet epoch with ``netuid``, ``epoch``,
``total_emission`` and the five buckets ``owner``, ``validator``, ``miner``,
``gamma`` and ``recycle``.  Amounts are non-negative integers (or integral
decimal ``str``); ``bool`` and non-integral values are rejected.

The buckets must sum exactly to ``total_emission``.  The net alpha allocation
is the sum of all buckets except ``recycle``.  Results are ordered by
``(netuid, epoch)`` and do not depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

__all__ = [
    "BUCKETS",
    "ReconcileResult",
    "reconcileAlphaSplits",
    "render_markdown",
]

BUCKETS = ("owner", "validator", "miner", "gamma", "recycle")
_KEYS = ("netuid", "epoch", "total_emission") + BUCKETS


@dataclass(frozen=True)
class ReconcileResult:
    """Reconciliation outcome for one subnet epoch."""

    netuid: int
    epoch: int
    total_emission: int
    bucket_total: int
    net_allocation: int
    recycle: int
    difference: int
    balanced: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _amount(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be a bool")
    if isinstance(value, int):
        result = value
    elif isinstance(value, (str, Decimal)):
        try:
            dec = Decimal(value) if isinstance(value, str) else value
        except InvalidOperation:
            raise ValueError(f"{name} is not a number: {value!r}") from None
        if not dec.is_finite() or dec != dec.to_integral_value():
            raise ValueError(f"{name} must be a finite integer amount")
        result = int(dec)
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be finite")
        if value != int(value):
            raise ValueError(f"{name} must be an integer amount")
        result = int(value)
    else:
        raise ValueError(f"{name} has unsupported type {type(value).__name__}")
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def reconcileAlphaSplits(
    records: Iterable[Mapping[str, Any]],
) -> list[ReconcileResult]:
    """Check each record's buckets sum to its total emission."""
    results: list[ReconcileResult] = []
    seen: set[tuple[int, int]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        missing = [k for k in _KEYS if k not in record]
        if missing:
            raise ValueError(f"record {index} missing keys: {', '.join(missing)}")
        values = {k: _amount(record[k], f"record {index} {k}") for k in _KEYS}
        key = (values["netuid"], values["epoch"])
        if key in seen:
            raise ValueError(f"duplicate (netuid, epoch) pair: {key}")
        seen.add(key)
        bucket_total = sum(values[b] for b in BUCKETS)
        results.append(
            ReconcileResult(
                netuid=key[0],
                epoch=key[1],
                total_emission=values["total_emission"],
                bucket_total=bucket_total,
                net_allocation=bucket_total - values["recycle"],
                recycle=values["recycle"],
                difference=bucket_total - values["total_emission"],
                balanced=bucket_total == values["total_emission"],
            )
        )
    results.sort(key=lambda r: (r.netuid, r.epoch))
    return results


def render_markdown(results: Iterable[ReconcileResult]) -> str:
    """Render results as a deterministic markdown table."""
    lines = [
        "| netuid | epoch | total | net | recycle | difference | status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        status = "Graded: balanced" if r.balanced else "Graded: mismatch"
        lines.append(
            f"| {r.netuid} | {r.epoch} | {r.total_emission} | {r.net_allocation} "
            f"| {r.recycle} | {r.difference} | {status} |"
        )
    return "\n".join(lines) + "\n"
