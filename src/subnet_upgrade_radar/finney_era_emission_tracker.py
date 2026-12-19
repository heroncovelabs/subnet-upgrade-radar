"""Per-subnet TAO/alpha emission share tracking across Finney block windows.

Each side of a window is a sequence of :class:`SubnetEmissionPoint` sampled at
the same block. A subnet's *share* is its emission as a percentage of the total
emission of that kind across all subnets in the sample, computed with
:class:`~decimal.Decimal` arithmetic so results are exact and reproducible.

:func:`analyze_emission_trends` emits three kinds of :class:`EmissionAlert`:

* ``emission_drop`` -- the subnet's TAO or alpha share fell by at least
  ``drop_threshold_pct`` percent of its previous share (relative drop).
  Only subnets present in both samples are compared.
* ``immunity_expired`` -- the subnet's immunity period
  (``registered_at_block + immunity_period``) ended inside the window
  ``(prev block, curr block]``.
* ``deregistration_risk`` -- at the current block the subnet is not immune and
  is the lowest TAO share among non-immune subnets (``critical``, next in line
  for pruning), or its TAO share is below ``dereg_share_threshold_pct``
  (``warning``). The root network (netuid 0) is never at risk.

Alerts are returned in a deterministic order and
:func:`format_emission_alert_md` renders them as a Markdown bulletin.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from typing import Any, Iterable, Mapping

__all__ = [
    "EmissionAlert",
    "SubnetEmissionPoint",
    "analyze_emission_trends",
    "format_emission_alert_md",
]

KIND_DROP = "emission_drop"
KIND_IMMUNITY = "immunity_expired"
KIND_DEREG = "deregistration_risk"
_KIND_ORDER = {KIND_DROP: 0, KIND_IMMUNITY: 1, KIND_DEREG: 2}

SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"

ROOT_NETUID = 0
_HUNDRED = Decimal(100)
_QUANTUM = Decimal("0.0001")
_PRECISION = 50


def _decimal(value: Any, field: str) -> Decimal:
    """Coerce ``int``/``str``/``Decimal`` to a finite non-negative Decimal.

    Floats are rejected because their binary representation is not exact.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise TypeError(f"{field} must be an int, str or Decimal")
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{field} is not a valid decimal: {value!r}") from exc
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be a finite non-negative decimal")
    return result


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class SubnetEmissionPoint:
    """Emission sample of one subnet at one Finney block.

    Attributes:
        netuid: Subnet identifier.
        block: Block number the sample was taken at.
        tao_emission: TAO emitted to the subnet per block (int, str or Decimal).
        alpha_emission: Alpha emitted by the subnet per block.
        registered_at_block: Block the subnet was registered at.
        immunity_period: Number of blocks the subnet is immune to pruning.
    """

    netuid: int
    block: int
    tao_emission: Decimal
    alpha_emission: Decimal
    registered_at_block: int = 0
    immunity_period: int = 0

    def __post_init__(self) -> None:
        _non_negative_int(self.netuid, "netuid")
        _non_negative_int(self.block, "block")
        _non_negative_int(self.registered_at_block, "registered_at_block")
        _non_negative_int(self.immunity_period, "immunity_period")
        object.__setattr__(self, "tao_emission", _decimal(self.tao_emission, "tao_emission"))
        object.__setattr__(self, "alpha_emission", _decimal(self.alpha_emission, "alpha_emission"))

    @property
    def immunity_expires_at(self) -> int:
        """First block at which the subnet is no longer immune."""
        return self.registered_at_block + self.immunity_period

    def is_immune(self, block: int) -> bool:
        return block < self.immunity_expires_at


@dataclass(frozen=True)
class EmissionAlert:
    """One emission anomaly on a subnet.

    Share values are percentages of total emission, quantized to 4 decimals.

    Attributes:
        netuid: Subnet the alert belongs to.
        kind: ``emission_drop``, ``immunity_expired`` or ``deregistration_risk``.
        severity: ``critical``, ``warning`` or ``info``.
        tao_share: TAO share at the current block.
        tao_share_delta: Change in TAO share (percentage points).
        alpha_share_delta: Change in alpha share (percentage points).
        detail: Human-readable one-line explanation.
    """

    netuid: int
    kind: str
    severity: str
    tao_share: Decimal
    tao_share_delta: Decimal
    alpha_share_delta: Decimal
    detail: str


def _sample(points: Iterable[SubnetEmissionPoint], name: str) -> tuple[int, dict[int, SubnetEmissionPoint]]:
    """Validate one block sample and return ``(block, {netuid: point})``."""
    by_netuid: dict[int, SubnetEmissionPoint] = {}
    blocks: set[int] = set()
    for point in points:
        if not isinstance(point, SubnetEmissionPoint):
            raise TypeError(f"{name} must contain SubnetEmissionPoint items")
        if point.netuid in by_netuid:
            raise ValueError(f"{name} has duplicate netuid {point.netuid}")
        by_netuid[point.netuid] = point
        blocks.add(point.block)
    if not by_netuid:
        raise ValueError(f"{name} must contain at least one point")
    if len(blocks) != 1:
        raise ValueError(f"{name} points must share one block number")
    return blocks.pop(), by_netuid


def _shares(points: Mapping[int, SubnetEmissionPoint], attr: str) -> dict[int, Decimal]:
    total = sum((getattr(p, attr) for p in points.values()), Decimal(0))
    if total == 0:
        return {netuid: Decimal(0) for netuid in points}
    return {netuid: _HUNDRED * getattr(p, attr) / total for netuid, p in points.items()}


def _relative_drop(before: Decimal, after: Decimal) -> Decimal:
    if before == 0 or after >= before:
        return Decimal(0)
    return _HUNDRED * (before - after) / before


def _q(value: Decimal) -> Decimal:
    return value.quantize(_QUANTUM, rounding=ROUND_HALF_EVEN)


def analyze_emission_trends(
    prev_block: Iterable[SubnetEmissionPoint],
    curr_block: Iterable[SubnetEmissionPoint],
    *,
    drop_threshold_pct: Decimal | int | str = Decimal(25),
    dereg_share_threshold_pct: Decimal | int | str = Decimal("0.5"),
) -> list[EmissionAlert]:
    """Compare two block samples and return alerts in deterministic order.

    Alerts are sorted by netuid then kind (drop, immunity, deregistration).
    An ``emission_drop`` is ``critical`` when the relative drop is at least
    twice ``drop_threshold_pct``. Raises ``TypeError``/``ValueError`` on
    malformed samples, a current block not after the previous one, or a
    ``drop_threshold_pct`` outside ``(0, 100]``.
    """
    drop_threshold = _decimal(drop_threshold_pct, "drop_threshold_pct")
    if drop_threshold == 0 or drop_threshold > _HUNDRED:
        raise ValueError("drop_threshold_pct must be in (0, 100]")
    dereg_threshold = _decimal(dereg_share_threshold_pct, "dereg_share_threshold_pct")
    prev_at, prev = _sample(prev_block, "prev_block")
    curr_at, curr = _sample(curr_block, "curr_block")
    if curr_at <= prev_at:
        raise ValueError("curr_block must be later than prev_block")

    alerts: list[EmissionAlert] = []
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        prev_tao, curr_tao = _shares(prev, "tao_emission"), _shares(curr, "tao_emission")
        prev_alpha, curr_alpha = _shares(prev, "alpha_emission"), _shares(curr, "alpha_emission")

        def make(netuid: int, kind: str, severity: str, detail: str) -> EmissionAlert:
            tao_delta = curr_tao[netuid] - prev_tao.get(netuid, curr_tao[netuid])
            alpha_delta = curr_alpha[netuid] - prev_alpha.get(netuid, curr_alpha[netuid])
            return EmissionAlert(
                netuid=netuid,
                kind=kind,
                severity=severity,
                tao_share=_q(curr_tao[netuid]),
                tao_share_delta=_q(tao_delta),
                alpha_share_delta=_q(alpha_delta),
                detail=detail,
            )

        for netuid in sorted(set(prev) & set(curr)):
            tao_drop = _relative_drop(prev_tao[netuid], curr_tao[netuid])
            alpha_drop = _relative_drop(prev_alpha[netuid], curr_alpha[netuid])
            drop = max(tao_drop, alpha_drop)
            if drop >= drop_threshold:
                severity = SEVERITY_CRITICAL if drop >= 2 * drop_threshold else SEVERITY_WARNING
                alerts.append(make(
                    netuid, KIND_DROP, severity,
                    f"TAO share {_q(prev_tao[netuid])}% -> {_q(curr_tao[netuid])}% (-{_q(tao_drop)}%), "
                    f"alpha share {_q(prev_alpha[netuid])}% -> {_q(curr_alpha[netuid])}% (-{_q(alpha_drop)}%).",
                ))

        for netuid in sorted(curr):
            expires_at = curr[netuid].immunity_expires_at
            if netuid != ROOT_NETUID and prev_at < expires_at <= curr_at:
                alerts.append(make(
                    netuid, KIND_IMMUNITY, SEVERITY_INFO,
                    f"Immunity period ended at block {expires_at}; subnet is now prunable.",
                ))

        candidates = sorted(
            (curr_tao[netuid], netuid)
            for netuid, point in curr.items()
            if netuid != ROOT_NETUID and not point.is_immune(curr_at)
        )
        for rank, (share, netuid) in enumerate(candidates):
            if rank == 0:
                alerts.append(make(
                    netuid, KIND_DEREG, SEVERITY_CRITICAL,
                    f"Lowest TAO share among prunable subnets ({_q(share)}%); next in line for deregistration.",
                ))
            elif share < dereg_threshold:
                alerts.append(make(
                    netuid, KIND_DEREG, SEVERITY_WARNING,
                    f"TAO share {_q(share)}% is below the {dereg_threshold}% deregistration watch line.",
                ))

    alerts.sort(key=lambda a: (a.netuid, _KIND_ORDER[a.kind]))
    return alerts


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def format_emission_alert_md(alerts: Iterable[EmissionAlert]) -> str:
    """Render alerts as a Markdown bulletin with a single table."""
    ordered = sorted(
        alerts,
        key=lambda a: (a.netuid, _KIND_ORDER.get(a.kind, len(_KIND_ORDER)), a.kind, a.severity, a.detail),
    )
    lines = ["# Finney emission alerts", ""]
    if not ordered:
        lines.append("No emission anomalies detected.")
        return "\n".join(lines) + "\n"
    critical = sum(1 for a in ordered if a.severity == SEVERITY_CRITICAL)
    lines += [
        f"{len(ordered)} alert(s), {critical} critical.",
        "",
        "| Netuid | Severity | Kind | TAO share % | TAO Δ pp | Alpha Δ pp | Detail |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for alert in ordered:
        lines.append(
            f"| {alert.netuid} | {alert.severity} | {alert.kind} | {alert.tao_share} "
            f"| {alert.tao_share_delta:+} | {alert.alpha_share_delta:+} | {_md_cell(alert.detail)} |"
        )
    return "\n".join(lines) + "\n"
