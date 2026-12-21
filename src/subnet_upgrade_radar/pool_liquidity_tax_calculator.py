"""Pool liquidity tax and net emission split calculator.

Reconciles a gross block emission (integer rao) against the net amounts
distributed to neurons after a liquidity tax is routed to the subnet pool.
All math is exact integer arithmetic; leftovers are assigned by the largest
remainder method with ties broken by neuron order, so output is deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

BPS_DENOMINATOR = 10_000


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class EmissionSplit:
    """Result of splitting a gross emission."""

    gross_rao: int
    tax_rao: int
    net_rao: int
    distributions: tuple[tuple[str, int], ...]

    @property
    def distributed_rao(self) -> int:
        return sum(amount for _, amount in self.distributions)

    @property
    def is_reconciled(self) -> bool:
        return (
            self.tax_rao + self.net_rao == self.gross_rao
            and self.distributed_rao == self.net_rao
        )


def compute_liquidity_tax(gross_rao: int, tax_bps: int) -> int:
    """Return the tax in rao (rounded down) for ``tax_bps`` basis points."""
    _require_int(gross_rao, "gross_rao", 0)
    _require_int(tax_bps, "tax_bps", 0)
    if tax_bps > BPS_DENOMINATOR:
        raise ValueError(f"tax_bps must be <= {BPS_DENOMINATOR}")
    return gross_rao * tax_bps // BPS_DENOMINATOR


def split_net_emission(net_rao: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``net_rao`` across neurons pro rata by integer weights.

    The result sums exactly to ``net_rao`` when total weight is positive.
    An empty mapping or all-zero weights is only valid for ``net_rao == 0``.
    """
    _require_int(net_rao, "net_rao", 0)
    if not isinstance(weights, Mapping):
        raise TypeError(f"weights must be a mapping, got {type(weights).__name__}")
    for key, weight in weights.items():
        if not isinstance(key, str) or not key:
            raise ValueError("neuron ids must be non-empty strings")
        _require_int(weight, f"weights[{key}]", 0)
    total = sum(weights.values())
    if total == 0:
        if net_rao != 0:
            raise ValueError("total weight must be positive to distribute a non-zero net emission")
        return {key: 0 for key in weights}
    shares = {key: net_rao * w // total for key, w in weights.items()}
    leftover = net_rao - sum(shares.values())
    order = sorted(
        range(len(weights)),
        key=lambda i: (-(net_rao * list(weights.values())[i] % total), i),
    )
    keys = list(weights)
    for i in order[:leftover]:
        shares[keys[i]] += 1
    return shares


def calculate_emission_split(
    gross_rao: int, tax_bps: int, weights: Mapping[str, int]
) -> EmissionSplit:
    """Apply the liquidity tax to ``gross_rao`` and split the net by ``weights``."""
    tax = compute_liquidity_tax(gross_rao, tax_bps)
    net = gross_rao - tax
    shares = split_net_emission(net, weights)
    return EmissionSplit(
        gross_rao=gross_rao,
        tax_rao=tax,
        net_rao=net,
        distributions=tuple(shares.items()),
    )


def reconcile(gross_rao: int, tax_rao: int, distributions: Mapping[str, int]) -> int:
    """Return gross minus tax minus distributed amounts (0 means reconciled)."""
    _require_int(gross_rao, "gross_rao", 0)
    _require_int(tax_rao, "tax_rao", 0)
    if not isinstance(distributions, Mapping):
        raise TypeError(f"distributions must be a mapping, got {type(distributions).__name__}")
    paid = sum(_require_int(v, f"distributions[{k}]", 0) for k, v in distributions.items())
    return gross_rao - tax_rao - paid


def render_report(split: EmissionSplit) -> str:
    """Render a deterministic plain-text Graded report. Signed by The Ormas team."""
    lines = [
        "Graded pool liquidity tax report",
        f"gross_rao: {split.gross_rao}",
        f"tax_rao: {split.tax_rao}",
        f"net_rao: {split.net_rao}",
    ]
    lines.extend(f"neuron {nid}: {amt}" for nid, amt in split.distributions)
    lines.append(f"reconciled: {'yes' if split.is_reconciled else 'no'}")
    lines.append("The Ormas team")
    return "\n".join(lines)
