"""Stake-weighted validator readiness and release status for a runtime upgrade.

Pure stdlib; all stake and percentage arithmetic uses ``decimal.Decimal``.

Each validator is a mapping with keys ``hotkey`` (str), ``stake`` (number) and
``spec_version`` (int, the runtime spec version the validator is running). A
validator is ready when its ``spec_version`` >= ``target_spec``.

Release status thresholds, relative to ``min_stake_pct``:

* ``green``: ready stake percentage >= ``min_stake_pct``.
* ``amber``: ready stake percentage >= half of ``min_stake_pct``.
* ``red``: anything lower, including an empty or zero-stake validator set.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

__all__ = [
    "STATUS_AMBER",
    "STATUS_GREEN",
    "STATUS_RED",
    "TOP_BLOCKING_LIMIT",
    "score_validator_readiness",
]

TOP_BLOCKING_LIMIT = 5

STATUS_GREEN = "green"
STATUS_AMBER = "amber"
STATUS_RED = "red"

_PCT_Q = Decimal("0.01")
_HUNDRED = Decimal(100)
_ZERO = Decimal(0)


def _to_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, not bool")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be finite")
    return result


def _to_spec(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative int")
    return value


def _pct(part: Decimal, total: Decimal) -> Decimal:
    """Return ``part`` as a percentage of ``total`` (exact, unrounded)."""
    return part * _HUNDRED / total if total > 0 else _ZERO


def _round_pct(value: Decimal) -> Decimal:
    return value.quantize(_PCT_Q, rounding=ROUND_HALF_UP)


def score_validator_readiness(
    validators: Iterable[Mapping[str, Any]],
    *,
    target_spec: int,
    min_stake_pct: Decimal = Decimal("75"),
) -> dict:
    """Score how ready a validator set is for the runtime ``target_spec``.

    Returns a dict with:
      - ``target_spec`` / ``min_stake_pct``: the inputs, normalized.
      - ``status``: ``"green"``, ``"amber"`` or ``"red"`` (see module docs).
      - ``ready_stake_pct``: ready stake as a percentage of total stake (2 dp).
      - ``total_stake`` / ``ready_stake`` / ``blocking_stake``: Decimal totals.
      - ``validator_count`` / ``ready_count`` / ``blocking_count``.
      - ``top_blocking``: up to TOP_BLOCKING_LIMIT not-ready validators sorted
        by stake descending, then hotkey ascending, each with its ``hotkey``,
        ``stake``, ``spec_version`` and ``stake_pct`` of total stake (2 dp).

    Raises ValueError for malformed validators, duplicate hotkeys, a negative
    or non-int ``target_spec`` or a ``min_stake_pct`` outside ``(0, 100]``.
    """
    target = _to_spec(target_spec, "target_spec")
    threshold = _to_decimal(min_stake_pct, "min_stake_pct")
    if not (_ZERO < threshold <= _HUNDRED):
        raise ValueError("min_stake_pct must be in (0, 100]")

    entries: list[tuple[str, Decimal, int]] = []
    seen: set[str] = set()
    for index, validator in enumerate(validators):
        if not isinstance(validator, Mapping):
            raise ValueError(f"validator[{index}] must be a mapping")
        hotkey = validator.get("hotkey")
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ValueError(f"hotkey of validator[{index}] must be a non-empty string")
        hotkey = hotkey.strip()
        if hotkey in seen:
            raise ValueError(f"duplicate hotkey {hotkey!r}")
        seen.add(hotkey)
        stake = _to_decimal(validator.get("stake"), f"stake of {hotkey}")
        if stake < 0:
            raise ValueError(f"stake of {hotkey} must be non-negative")
        spec = _to_spec(validator.get("spec_version"), f"spec_version of {hotkey}")
        entries.append((hotkey, stake, spec))

    ready = [e for e in entries if e[2] >= target]
    blocking = [e for e in entries if e[2] < target]
    total_stake = sum((e[1] for e in entries), _ZERO)
    ready_stake = sum((e[1] for e in ready), _ZERO)
    blocking_stake = total_stake - ready_stake

    ready_pct = _pct(ready_stake, total_stake)
    if total_stake > 0 and ready_pct >= threshold:
        status = STATUS_GREEN
    elif total_stake > 0 and ready_pct >= threshold / 2:
        status = STATUS_AMBER
    else:
        status = STATUS_RED

    top_blocking = [
        {
            "hotkey": hotkey,
            "stake": stake,
            "spec_version": spec,
            "stake_pct": _round_pct(_pct(stake, total_stake)),
        }
        for hotkey, stake, spec in sorted(blocking, key=lambda e: (-e[1], e[0]))[
            :TOP_BLOCKING_LIMIT
        ]
    ]

    return {
        "target_spec": target,
        "min_stake_pct": threshold,
        "status": status,
        "ready_stake_pct": _round_pct(ready_pct),
        "total_stake": total_stake,
        "ready_stake": ready_stake,
        "blocking_stake": blocking_stake,
        "validator_count": len(entries),
        "ready_count": len(ready),
        "blocking_count": len(blocking),
        "top_blocking": top_blocking,
    }
