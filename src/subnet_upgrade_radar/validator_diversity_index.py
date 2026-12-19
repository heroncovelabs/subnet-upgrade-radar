"""Validator stake diversity index per subnet (stdlib only).

Each :class:`StakeShare` records one validator's stake on one subnet.
:func:`compute_validator_diversity` groups them by netuid and measures how
concentrated stake is:

* ``hhi`` -- the Herfindahl-Hirschman index, the sum of squared stake
  fractions, ranging from ``1/n`` (perfectly even) to ``1`` (one validator
  holds everything).
* ``normalized_hhi`` -- ``(hhi - 1/n) / (1 - 1/n)`` rescaled onto ``[0, 1]``;
  a single-validator subnet is fully concentrated (``1.0``).
* ``top_k_share`` -- fraction of total stake held by the ``top_k`` largest
  validators.
* ``diversity_index`` -- ``1 - normalized_hhi``, so higher is more diverse.

Zero-stake validators count towards ``n`` (they widen the gap to an even
split); subnets whose total stake is zero have no distribution to measure and
are omitted. Results are ranked most diverse first and
:func:`format_diversity_table` renders them as an aligned plain-text table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable

__all__ = [
    "StakeShare",
    "SubnetDiversity",
    "compute_validator_diversity",
    "format_diversity_table",
]


@dataclass(frozen=True)
class StakeShare:
    """One validator's stake on one subnet."""

    netuid: int
    hotkey: str
    stake: float


@dataclass(frozen=True)
class SubnetDiversity:
    """Stake concentration metrics for one subnet.

    Attributes:
        rank: 1-based position, most diverse subnet first.
        netuid: Subnet the metrics belong to.
        validator_count: Number of validators, including zero-stake ones.
        total_stake: Sum of all validator stake on the subnet.
        hhi: Herfindahl-Hirschman index of stake fractions, in ``[1/n, 1]``.
        normalized_hhi: HHI rescaled onto ``[0, 1]``.
        top_k_share: Fraction of stake held by the ``top_k`` largest validators.
        diversity_index: ``1 - normalized_hhi``; higher means more diverse.
    """

    rank: int
    netuid: int
    validator_count: int
    total_stake: float
    hhi: float
    normalized_hhi: float
    top_k_share: float
    diversity_index: float


def _validate(share: StakeShare) -> None:
    if not isinstance(share, StakeShare):
        raise TypeError("shares must contain StakeShare instances")
    if isinstance(share.netuid, bool) or not isinstance(share.netuid, int) or share.netuid < 0:
        raise ValueError("netuid must be a non-negative integer")
    if not isinstance(share.hotkey, str) or not share.hotkey:
        raise ValueError(f"subnet {share.netuid} has an invalid hotkey")
    stake = share.stake
    if isinstance(stake, bool) or not isinstance(stake, (int, float)):
        raise TypeError(f"validator {share.hotkey} stake must be a number")
    if not math.isfinite(stake) or stake < 0:
        raise ValueError(f"validator {share.hotkey} stake must be a finite non-negative number")


def _subnet_metrics(netuid: int, stakes: list[float], top_k: int) -> SubnetDiversity | None:
    total = math.fsum(stakes)
    if total == 0:
        return None
    count = len(stakes)
    fractions = sorted((stake / total for stake in stakes), reverse=True)
    hhi = math.fsum(f * f for f in fractions)
    if count == 1:
        normalized = 1.0
    else:
        floor = 1.0 / count
        normalized = min(1.0, max(0.0, (hhi - floor) / (1.0 - floor)))
    return SubnetDiversity(
        rank=0,
        netuid=netuid,
        validator_count=count,
        total_stake=total,
        hhi=hhi,
        normalized_hhi=normalized,
        top_k_share=min(1.0, math.fsum(fractions[:top_k])),
        diversity_index=1.0 - normalized,
    )


def compute_validator_diversity(
    shares: Iterable[StakeShare],
    *,
    top_k: int = 3,
) -> list[SubnetDiversity]:
    """Compute per-subnet diversity metrics, ranked most diverse first.

    Ties on ``diversity_index`` are broken by lower ``top_k_share`` and then
    by netuid. Raises ``TypeError``/``ValueError`` on malformed shares, a
    duplicate ``(netuid, hotkey)`` pair or a ``top_k`` below 1.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    by_subnet: dict[int, dict[str, float]] = {}
    for share in shares:
        _validate(share)
        validators = by_subnet.setdefault(share.netuid, {})
        if share.hotkey in validators:
            raise ValueError(f"duplicate validator {share.hotkey} on subnet {share.netuid}")
        validators[share.hotkey] = float(share.stake)

    metrics = [
        result
        for netuid, validators in by_subnet.items()
        if (result := _subnet_metrics(netuid, list(validators.values()), top_k)) is not None
    ]
    metrics.sort(key=lambda m: (-m.diversity_index, m.top_k_share, m.netuid))
    return [replace(m, rank=position) for position, m in enumerate(metrics, start=1)]


_HEADERS = ("Rank", "Netuid", "Validators", "Total stake", "HHI", "Norm HHI", "Top-k share", "Diversity")


def format_diversity_table(results: list[SubnetDiversity]) -> str:
    """Render ranked diversity metrics as an aligned plain-text table."""
    if not results:
        return "No subnets with stake to rank.\n"
    rows = [
        (
            str(r.rank),
            str(r.netuid),
            str(r.validator_count),
            f"{r.total_stake:,.2f}",
            f"{r.hhi:.4f}",
            f"{r.normalized_hhi:.4f}",
            f"{100 * r.top_k_share:.2f}%",
            f"{r.diversity_index:.4f}",
        )
        for r in sorted(results, key=lambda r: (r.rank, r.netuid))
    ]
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(_HEADERS)]
    lines = [
        "  ".join(header.ljust(width) for header, width in zip(_HEADERS, widths)).rstrip(),
        "  ".join("-" * width for width in widths),
    ]
    lines += ["  ".join(cell.rjust(width) for cell, width in zip(row, widths)) for row in rows]
    return "\n".join(lines) + "\n"
