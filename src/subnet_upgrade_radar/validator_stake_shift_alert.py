"""Validator stake shift alerts between two metagraph snapshots (stdlib only).

A snapshot is a mapping ``{"subnets": {netuid: {hotkey: validator}}}`` where
each validator is a mapping with a non-negative ``stake`` and an optional
``weights`` mapping of target uid to non-negative weight. Netuids may be ints
or digit strings. Only subnets present in both snapshots are compared, so a
subnet appearing or being dissolved does not flood the feed.

:func:`detect_stake_shifts` emits three kinds of :class:`StakeShiftAlert`:

* ``concentration_shift`` -- a validator's share of the subnet's total stake
  moved by at least ``shift_pct_threshold`` percentage points.
* ``unstake_spike`` -- a validator's stake fell by at least
  ``shift_pct_threshold`` percent of its previous stake (a validator that
  disappeared counts as fully unstaked).
* ``weight_copy`` -- a validator's current weights mirror another validator's
  *previous* weights while that validator has since moved on, the classic
  lagged weight-copying signature.

Alerts are returned in a deterministic order and :func:`format_stake_alerts_md`
renders them as a Markdown bulletin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["StakeShiftAlert", "detect_stake_shifts", "format_stake_alerts_md"]

KIND_CONCENTRATION = "concentration_shift"
KIND_UNSTAKE = "unstake_spike"
KIND_WEIGHT_COPY = "weight_copy"
_KIND_ORDER = {KIND_CONCENTRATION: 0, KIND_UNSTAKE: 1, KIND_WEIGHT_COPY: 2}

SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"

WEIGHT_COPY_SIMILARITY = 0.995
"""Cosine similarity at or above which two weight vectors count as identical."""


@dataclass(frozen=True)
class StakeShiftAlert:
    """One detected anomaly on a subnet.

    Attributes:
        netuid: Subnet the alert belongs to.
        kind: ``concentration_shift``, ``unstake_spike`` or ``weight_copy``.
        hotkey: Validator the alert is about (the copier for ``weight_copy``).
        severity: ``critical`` or ``warning``.
        metric: Share delta in percentage points, stake drop in percent, or
            cosine similarity, depending on ``kind``; rounded to 4 decimals.
        detail: Human-readable one-line explanation.
        counterpart: Validator whose weights were copied, else ``None``.
    """

    netuid: int
    kind: str
    hotkey: str
    severity: str
    metric: float
    detail: str
    counterpart: str | None = None


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return float(value)


def _netuid(value: Any) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("netuid must be a non-negative integer")
    return value


def _normalize_snapshot(snap: Any) -> dict[int, dict[str, tuple[float, dict[str, float]]]]:
    """Return ``{netuid: {hotkey: (stake, weights)}}`` with validated values."""
    if not isinstance(snap, Mapping):
        raise TypeError("snapshot must be a mapping")
    subnets = snap.get("subnets", {})
    if not isinstance(subnets, Mapping):
        raise TypeError("snapshot['subnets'] must be a mapping")
    result: dict[int, dict[str, tuple[float, dict[str, float]]]] = {}
    for raw_netuid, validators in subnets.items():
        netuid = _netuid(raw_netuid)
        if netuid in result:
            raise ValueError(f"duplicate netuid {netuid}")
        if not isinstance(validators, Mapping):
            raise TypeError(f"subnet {netuid} validators must be a mapping")
        parsed: dict[str, tuple[float, dict[str, float]]] = {}
        for hotkey, validator in validators.items():
            if not isinstance(hotkey, str) or not hotkey:
                raise ValueError(f"subnet {netuid} has an invalid hotkey")
            if not isinstance(validator, Mapping):
                raise TypeError(f"validator {hotkey} must be a mapping")
            stake = _number(validator.get("stake"), f"validator {hotkey} stake")
            raw_weights = validator.get("weights") or {}
            if not isinstance(raw_weights, Mapping):
                raise TypeError(f"validator {hotkey} weights must be a mapping")
            weights = {
                str(target): _number(weight, f"validator {hotkey} weight")
                for target, weight in raw_weights.items()
            }
            parsed[hotkey] = (stake, weights)
        result[netuid] = parsed
    return result


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    dot = sum(w * b.get(target, 0.0) for target, w in a.items())
    return dot / (norm_a * norm_b)


def _shares(validators: Mapping[str, tuple[float, dict[str, float]]]) -> dict[str, float]:
    total = sum(stake for stake, _ in validators.values())
    if total == 0:
        return {hotkey: 0.0 for hotkey in validators}
    return {hotkey: 100.0 * stake / total for hotkey, (stake, _) in validators.items()}


def _severity(magnitude: float, threshold: float) -> str:
    return SEVERITY_CRITICAL if magnitude >= 2 * threshold else SEVERITY_WARNING


def _subnet_alerts(
    netuid: int,
    prev: Mapping[str, tuple[float, dict[str, float]]],
    curr: Mapping[str, tuple[float, dict[str, float]]],
    threshold: float,
) -> list[StakeShiftAlert]:
    alerts: list[StakeShiftAlert] = []
    prev_shares, curr_shares = _shares(prev), _shares(curr)

    for hotkey in sorted(set(prev) | set(curr)):
        before, after = prev_shares.get(hotkey, 0.0), curr_shares.get(hotkey, 0.0)
        delta = after - before
        if abs(delta) >= threshold:
            alerts.append(StakeShiftAlert(
                netuid=netuid,
                kind=KIND_CONCENTRATION,
                hotkey=hotkey,
                severity=_severity(abs(delta), threshold),
                metric=round(delta, 4),
                detail=f"Stake share moved from {before:.2f}% to {after:.2f}% ({delta:+.2f} pp).",
            ))

    for hotkey in sorted(prev):
        prev_stake = prev[hotkey][0]
        if prev_stake == 0:
            continue
        curr_stake = curr[hotkey][0] if hotkey in curr else 0.0
        drop_pct = 100.0 * (prev_stake - curr_stake) / prev_stake
        if drop_pct >= threshold:
            alerts.append(StakeShiftAlert(
                netuid=netuid,
                kind=KIND_UNSTAKE,
                hotkey=hotkey,
                severity=_severity(drop_pct, threshold),
                metric=round(drop_pct, 4),
                detail=f"Stake fell from {prev_stake:g} to {curr_stake:g} (-{drop_pct:.2f}%).",
            ))

    for copier in sorted(curr):
        copier_weights = curr[copier][1]
        if copier in prev and _cosine(copier_weights, prev[copier][1]) >= WEIGHT_COPY_SIMILARITY:
            continue  # unchanged weights are stale, not copied
        for source in sorted(prev):
            if source == copier or source not in curr:
                continue
            source_prev = prev[source][1]
            if _cosine(curr[source][1], source_prev) >= WEIGHT_COPY_SIMILARITY:
                continue  # source has not moved on, so matching it is consensus
            similarity = _cosine(copier_weights, source_prev)
            if similarity >= WEIGHT_COPY_SIMILARITY:
                alerts.append(StakeShiftAlert(
                    netuid=netuid,
                    kind=KIND_WEIGHT_COPY,
                    hotkey=copier,
                    severity=SEVERITY_WARNING,
                    metric=round(similarity, 4),
                    detail=f"Current weights mirror {source}'s previous weights (cosine {similarity:.4f}).",
                    counterpart=source,
                ))
    return alerts


def detect_stake_shifts(
    prev_snap: Mapping[str, Any],
    curr_snap: Mapping[str, Any],
    *,
    shift_pct_threshold: float = 15.0,
) -> list[StakeShiftAlert]:
    """Compare two metagraph snapshots and return alerts in deterministic order.

    Alerts are sorted by netuid, kind (concentration, unstake, weight copy),
    hotkey and counterpart. Raises ``TypeError``/``ValueError`` on malformed
    snapshots or a threshold outside ``(0, 100]``.
    """
    threshold = _number(shift_pct_threshold, "shift_pct_threshold")
    if threshold == 0 or threshold > 100:
        raise ValueError("shift_pct_threshold must be in (0, 100]")
    prev, curr = _normalize_snapshot(prev_snap), _normalize_snapshot(curr_snap)
    alerts: list[StakeShiftAlert] = []
    for netuid in sorted(set(prev) & set(curr)):
        alerts.extend(_subnet_alerts(netuid, prev[netuid], curr[netuid], threshold))
    alerts.sort(key=lambda a: (a.netuid, _KIND_ORDER[a.kind], a.hotkey, a.counterpart or ""))
    return alerts


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def format_stake_alerts_md(alerts: list[StakeShiftAlert]) -> str:
    """Render alerts as a Markdown bulletin with one table per subnet."""
    lines = ["# Validator stake shift alerts", ""]
    if not alerts:
        lines.append("No material stake shifts detected.")
        return "\n".join(lines) + "\n"
    ordered = sorted(
        alerts,
        key=lambda a: (a.netuid, _KIND_ORDER.get(a.kind, len(_KIND_ORDER)), a.kind, a.hotkey, a.counterpart or ""),
    )
    critical = sum(1 for a in ordered if a.severity == SEVERITY_CRITICAL)
    lines.append(f"{len(ordered)} alert(s), {critical} critical.")
    current_netuid: int | None = None
    for alert in ordered:
        if alert.netuid != current_netuid:
            current_netuid = alert.netuid
            lines += [
                "",
                f"## Subnet {alert.netuid}",
                "",
                "| Severity | Kind | Hotkey | Metric | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        lines.append(
            f"| {alert.severity} | {alert.kind} | `{_md_cell(alert.hotkey)}` "
            f"| {alert.metric:g} | {_md_cell(alert.detail)} |"
        )
    return "\n".join(lines) + "\n"
