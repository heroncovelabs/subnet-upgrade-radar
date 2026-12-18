"""Stake-weighted upgrade readiness and supermajority quorum check.

Pure stdlib; all stake and percentage arithmetic uses ``decimal.Decimal``.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

__all__ = ["evaluate_upgrade_quorum", "TOP_LAGGING_LIMIT"]

TOP_LAGGING_LIMIT = 5

_PCT_Q = Decimal("0.01")


def _to_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, not bool")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field} must be a number, got {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def evaluate_upgrade_quorum(
    validators: Iterable[Mapping[str, Any]],
    *,
    target_spec_version: int,
    quorum_pct: Decimal = Decimal("66.7"),
) -> dict:
    """Evaluate stake-weighted upgrade readiness.

    Each validator is a mapping with keys ``id`` (str), ``stake`` (number) and
    ``spec_version`` (int, the runtime spec version the validator is running).
    A validator is ready when its ``spec_version`` >= ``target_spec_version``.

    Returns a dict with:
      - ``readiness_pct``: ready stake as a percentage of total stake (2 dp).
      - ``quorum_met``: True when ``readiness_pct`` >= ``quorum_pct``.
      - ``total_stake`` / ``ready_stake``: Decimal stake totals.
      - ``validator_count`` / ``ready_count`` / ``lagging_count``.
      - ``top_lagging``: up to TOP_LAGGING_LIMIT lagging validators, sorted by
        stake descending, then id ascending (deterministic).
    An empty validator set yields readiness 0 and quorum not met.
    """
    quorum = _to_decimal(quorum_pct, "quorum_pct")
    if not (Decimal(0) < quorum <= Decimal(100)):
        raise ValueError("quorum_pct must be in (0, 100]")

    entries = []
    for index, v in enumerate(validators):
        vid = str(v.get("id", f"validator[{index}]"))
        stake = _to_decimal(v.get("stake"), f"stake of {vid}")
        if stake < 0:
            raise ValueError(f"stake of {vid} must be non-negative")
        spec = v.get("spec_version")
        if isinstance(spec, bool) or not isinstance(spec, int):
            raise ValueError(f"spec_version of {vid} must be an int")
        entries.append((vid, stake, spec))

    total = sum((s for _, s, _ in entries), Decimal(0))
    ready = [e for e in entries if e[2] >= target_spec_version]
    lagging = [e for e in entries if e[2] < target_spec_version]
    ready_stake = sum((s for _, s, _ in ready), Decimal(0))

    if total > 0:
        pct_exact = ready_stake * Decimal(100) / total
        readiness = pct_exact.quantize(_PCT_Q, rounding=ROUND_HALF_UP)
        quorum_met = pct_exact >= quorum
    else:
        readiness = Decimal("0.00")
        quorum_met = False

    lagging_sorted = sorted(lagging, key=lambda e: (-e[1], e[0]))
    top = [
        {"id": vid, "stake": stake, "spec_version": spec}
        for vid, stake, spec in lagging_sorted[:TOP_LAGGING_LIMIT]
    ]

    return {
        "target_spec_version": target_spec_version,
        "quorum_pct": quorum,
        "readiness_pct": readiness,
        "quorum_met": quorum_met,
        "total_stake": total,
        "ready_stake": ready_stake,
        "validator_count": len(entries),
        "ready_count": len(ready),
        "lagging_count": len(lagging),
        "top_lagging": top,
    }
