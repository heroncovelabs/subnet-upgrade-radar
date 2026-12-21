"""Validator weight-update age and staleness checker.

Flags validators whose last weight update is approaching (or past) the
max-weight-age threshold, and reports whether stake-weighted quorum would
degrade if the approaching validators go stale.

Pure stdlib; stake and percentage arithmetic uses ``decimal.Decimal``.
Ages are measured in blocks and the evaluation is fully deterministic.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

__all__ = [
    "check_weight_freshness",
    "STATUS_FRESH",
    "STATUS_APPROACHING",
    "STATUS_STALE",
]

STATUS_FRESH = "fresh"
STATUS_APPROACHING = "approaching"
STATUS_STALE = "stale"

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


def _to_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int")
    return value


def _pct(part: Decimal, total: Decimal) -> Decimal:
    if total <= 0:
        return Decimal("0.00")
    return (part * Decimal(100) / total).quantize(_PCT_Q, rounding=ROUND_HALF_UP)


def check_weight_freshness(
    validators: Iterable[Mapping[str, Any]],
    *,
    current_block: int,
    max_weight_age: int,
    warn_ratio: Decimal = Decimal("0.8"),
    quorum_pct: Decimal = Decimal("66.7"),
) -> dict:
    """Classify validators by weight-update age.

    Each validator is a mapping with ``id`` (str), ``stake`` (number) and
    ``last_weight_block`` (int, block of the last accepted weight update).

    A validator is ``stale`` when age >= ``max_weight_age``, ``approaching``
    when age >= ``warn_ratio * max_weight_age`` (but not stale), otherwise
    ``fresh``. Age is ``current_block - last_weight_block``.

    Returns a dict with per-validator ``validators`` (sorted by age desc, then
    id), ``approaching`` / ``stale`` id lists, stake totals, ``fresh_pct`` (stake
    share not stale), ``projected_pct`` (stake share fresh, i.e. if approaching
    validators also lapse), ``quorum_met``, ``quorum_at_risk`` (quorum met now
    but not once approaching validators lapse) and a ``status`` of ``ok``,
    ``warning`` or ``critical``.
    """
    block = _to_int(current_block, "current_block")
    max_age = _to_int(max_weight_age, "max_weight_age")
    if max_age <= 0:
        raise ValueError("max_weight_age must be positive")
    ratio = _to_decimal(warn_ratio, "warn_ratio")
    if not (Decimal(0) < ratio <= Decimal(1)):
        raise ValueError("warn_ratio must be in (0, 1]")
    quorum = _to_decimal(quorum_pct, "quorum_pct")
    if not (Decimal(0) < quorum <= Decimal(100)):
        raise ValueError("quorum_pct must be in (0, 100]")

    warn_age = ratio * Decimal(max_age)

    rows = []
    for index, v in enumerate(validators):
        vid = str(v.get("id", f"validator[{index}]"))
        stake = _to_decimal(v.get("stake"), f"stake of {vid}")
        if stake < 0:
            raise ValueError(f"stake of {vid} must be non-negative")
        last = _to_int(v.get("last_weight_block"), f"last_weight_block of {vid}")
        if last > block:
            raise ValueError(f"last_weight_block of {vid} is after current_block")
        age = block - last
        if age >= max_age:
            status = STATUS_STALE
        elif Decimal(age) >= warn_age:
            status = STATUS_APPROACHING
        else:
            status = STATUS_FRESH
        rows.append(
            {
                "id": vid,
                "stake": stake,
                "last_weight_block": last,
                "age": age,
                "blocks_remaining": max(max_age - age, 0),
                "status": status,
            }
        )

    rows.sort(key=lambda r: (-r["age"], r["id"]))

    total = sum((r["stake"] for r in rows), Decimal(0))
    stale_stake = sum((r["stake"] for r in rows if r["status"] == STATUS_STALE), Decimal(0))
    appr_stake = sum(
        (r["stake"] for r in rows if r["status"] == STATUS_APPROACHING), Decimal(0)
    )
    fresh_stake = total - stale_stake - appr_stake

    def met(stake: Decimal) -> bool:
        return total > 0 and stake * Decimal(100) / total >= quorum

    quorum_met = met(total - stale_stake)
    projected_met = met(fresh_stake)
    at_risk = quorum_met and not projected_met

    if not quorum_met:
        status = "critical"
    elif at_risk or any(r["status"] != STATUS_FRESH for r in rows):
        status = "warning"
    else:
        status = "ok"

    return {
        "current_block": block,
        "max_weight_age": max_age,
        "warn_ratio": ratio,
        "quorum_pct": quorum,
        "validators": rows,
        "validator_count": len(rows),
        "stale": [r["id"] for r in rows if r["status"] == STATUS_STALE],
        "approaching": [r["id"] for r in rows if r["status"] == STATUS_APPROACHING],
        "total_stake": total,
        "stale_stake": stale_stake,
        "approaching_stake": appr_stake,
        "fresh_pct": _pct(total - stale_stake, total),
        "projected_pct": _pct(fresh_stake, total),
        "quorum_met": quorum_met,
        "quorum_at_risk": at_risk,
        "status": status,
    }
