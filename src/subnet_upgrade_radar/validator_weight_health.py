"""Stake-weighted validator weight health from offline fixtures (stdlib only).

``metagraph`` is a mapping with the current chain ``block`` (non-negative int)
and ``validators``, an iterable of mappings each holding a unique
non-negative int ``uid``, a finite non-negative ``stake``, a non-negative int
``last_update`` block no later than ``block`` and an optional ``hotkey``
string.

``weights`` maps a validator uid to the weights it set: a mapping of target
uid (non-negative int) to a finite non-negative weight.  Weights are
normalized per validator, so raw ``u16`` values and fractions both work.  A
validator missing from ``weights`` (or whose weights sum to zero) has no
weights.

``options`` is an optional mapping:

* ``top_n`` -- number of highest-stake validators analyzed (int >= 1,
  default :data:`DEFAULT_TOP_N`);
* ``stale_after_blocks`` -- a validator is stale when more than this many
  blocks passed since its ``last_update`` (int >= 0, default
  :data:`DEFAULT_STALE_AFTER_BLOCKS`);
* ``alignment_threshold`` -- minimum alignment ratio counted as aligned
  (number in ``(0, 1]``, default :data:`DEFAULT_ALIGNMENT_THRESHOLD`);
* ``majority_threshold`` -- share of analyzed stake that aligned validators
  must hold for a Yuma majority (number in ``(0, 1]``, default
  :data:`DEFAULT_MAJORITY_THRESHOLD`).

The consensus vector is the stake-weighted mean of the normalized weights of
every analyzed validator that has weights, is not burn-only (100% of its
weight on UID 0) and is not stale.  A validator's alignment ratio is the
overlap ``sum(min(own[t], consensus[t]))`` of its weights with that consensus,
from 0 (disjoint) to 1 (identical).  A validator is aligned when it is
neither burn-only nor stale and its ratio reaches ``alignment_threshold``;
every other analyzed validator is diverged.

The result is read-only informational analytics; nothing is submitted to the
chain and nothing in it is financial, tax, or investment advice.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "BURN_UID",
    "DEFAULT_ALIGNMENT_THRESHOLD",
    "DEFAULT_MAJORITY_THRESHOLD",
    "DEFAULT_STALE_AFTER_BLOCKS",
    "DEFAULT_TOP_N",
    "DISCLAIMER",
    "SCHEMA",
    "analyze_validator_weight_health",
]

SCHEMA = "subnet_upgrade_radar.validator_weight_health/v1"
DISCLAIMER = (
    "Read-only informational analytics computed from offline fixtures. "
    "Nothing here is financial, tax, or investment advice, and no weights, "
    "stake, or transactions are changed."
)

BURN_UID = 0
DEFAULT_TOP_N = 64
DEFAULT_STALE_AFTER_BLOCKS = 1000
DEFAULT_ALIGNMENT_THRESHOLD = 0.8
DEFAULT_MAJORITY_THRESHOLD = 0.5

REASON_NO_WEIGHTS = "no_weights"
REASON_BURN_ONLY = "burn_only"
REASON_STALE = "stale"
REASON_LOW_ALIGNMENT = "low_alignment"

_PRECISION = 6
"""Decimal places kept for ratios and percentages so float noise cannot leak out."""

_OPTION_KEYS = {"top_n", "stale_after_blocks", "alignment_threshold", "majority_threshold"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _non_negative_int(value: Any, name: str) -> int:
    if not _is_int(value):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _non_negative_number(value: Any, name: str) -> float:
    if not _is_number(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


def _fraction(value: Any, name: str) -> float:
    if not _is_number(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be within (0, 1], got {value!r}")
    return float(value)


def _parse_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return validated options with defaults filled in."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    unknown = sorted(set(options) - _OPTION_KEYS, key=str)
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(map(str, unknown))}")
    top_n = _non_negative_int(options.get("top_n", DEFAULT_TOP_N), "top_n")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    return {
        "top_n": top_n,
        "stale_after_blocks": _non_negative_int(
            options.get("stale_after_blocks", DEFAULT_STALE_AFTER_BLOCKS), "stale_after_blocks"
        ),
        "alignment_threshold": _fraction(
            options.get("alignment_threshold", DEFAULT_ALIGNMENT_THRESHOLD), "alignment_threshold"
        ),
        "majority_threshold": _fraction(
            options.get("majority_threshold", DEFAULT_MAJORITY_THRESHOLD), "majority_threshold"
        ),
    }


def _parse_validators(metagraph: Mapping[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Return ``(block, validators)`` validated from ``metagraph``."""
    if not isinstance(metagraph, Mapping):
        raise TypeError("metagraph must be a mapping")
    if "block" not in metagraph or "validators" not in metagraph:
        raise ValueError("metagraph needs 'block' and 'validators'")
    block = _non_negative_int(metagraph["block"], "metagraph block")
    entries = metagraph["validators"]
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError("metagraph validators must be an iterable of mappings")
    validators: list[dict[str, Any]] = []
    seen: set[int] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError(f"each validator must be a mapping, got {type(entry).__name__}")
        missing = [key for key in ("uid", "stake", "last_update") if key not in entry]
        if missing:
            raise ValueError(f"validator is missing {', '.join(missing)}")
        uid = _non_negative_int(entry["uid"], "validator uid")
        if uid in seen:
            raise ValueError(f"duplicate validator uid {uid}")
        seen.add(uid)
        last_update = _non_negative_int(entry["last_update"], f"last_update of uid {uid}")
        if last_update > block:
            raise ValueError(f"last_update of uid {uid} ({last_update}) is after block {block}")
        hotkey = entry.get("hotkey")
        if hotkey is not None and not isinstance(hotkey, str):
            raise TypeError(f"hotkey of uid {uid} must be a string or None")
        validators.append(
            {
                "uid": uid,
                "hotkey": hotkey,
                "stake": _non_negative_number(entry["stake"], f"stake of uid {uid}"),
                "last_update": last_update,
            }
        )
    return block, validators


def _normalized_weights(raw: Any, uid: int) -> dict[int, float]:
    """Return the weights of validator ``uid`` scaled to sum to 1 (empty if none)."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"weights of uid {uid} must be a mapping of target uid to weight")
    parsed: dict[int, float] = {}
    for target, weight in raw.items():
        target = _non_negative_int(target, f"weight target of uid {uid}")
        value = _non_negative_number(weight, f"weight of uid {uid} on {target}")
        if value > 0:
            parsed[target] = value
    total = sum(parsed.values())
    if total == 0:
        return {}
    return {target: value / total for target, value in sorted(parsed.items())}


def _consensus(contributors: list[tuple[float, dict[int, float]]]) -> dict[int, float]:
    """Return the stake-weighted mean of the contributors' normalized weights."""
    total_stake = sum(stake for stake, _ in contributors)
    if total_stake == 0:
        return {}
    consensus: dict[int, float] = {}
    for stake, vector in contributors:
        for target, share in vector.items():
            consensus[target] = consensus.get(target, 0.0) + stake * share / total_stake
    return consensus


def _alignment(vector: Mapping[int, float], consensus: Mapping[int, float]) -> float:
    overlap = sum(min(share, consensus.get(target, 0.0)) for target, share in vector.items())
    return min(1.0, overlap)


def _percent(part: float, whole: float) -> float:
    return round(100.0 * part / whole, _PRECISION) if whole > 0 else 0.0


def analyze_validator_weight_health(
    metagraph: Mapping[str, Any],
    weights: Mapping[int, Any],
    *,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize consensus alignment, burn-only and stale validators.

    Analyzes the ``top_n`` validators by stake (ties broken by uid) and
    returns a JSON-serializable dict with one row per validator, the
    stake-weighted alignment percentage, the aligned stake percentage, the
    diverged, burn-only and stale uid lists and ``yuma_majority``: whether
    aligned stake reaches ``majority_threshold`` of analyzed stake.  Raises
    ``TypeError`` for malformed input types and ``ValueError`` for missing
    fields, duplicate uids, out-of-range values and unknown options.
    """
    settings = _parse_options(options)
    block, validators = _parse_validators(metagraph)
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping of validator uid to weights")

    top = sorted(validators, key=lambda v: (-v["stake"], v["uid"]))[: settings["top_n"]]
    for validator in top:
        vector = _normalized_weights(weights.get(validator["uid"]), validator["uid"])
        validator["weights"] = vector
        validator["burn_only"] = bool(vector) and set(vector) == {BURN_UID}
        validator["blocks_since_update"] = block - validator["last_update"]
        validator["stale"] = validator["blocks_since_update"] > settings["stale_after_blocks"]

    consensus = _consensus(
        [
            (v["stake"], v["weights"])
            for v in top
            if v["weights"] and not v["burn_only"] and not v["stale"]
        ]
    )

    rows: list[dict[str, Any]] = []
    total_stake = aligned_stake = weighted_alignment = 0.0
    for validator in top:
        ratio = round(_alignment(validator["weights"], consensus), _PRECISION)
        reasons: list[str] = []
        if not validator["weights"]:
            reasons.append(REASON_NO_WEIGHTS)
        if validator["burn_only"]:
            reasons.append(REASON_BURN_ONLY)
        if validator["stale"]:
            reasons.append(REASON_STALE)
        if ratio < settings["alignment_threshold"] and not reasons:
            reasons.append(REASON_LOW_ALIGNMENT)
        aligned = not reasons
        stake = validator["stake"]
        total_stake += stake
        weighted_alignment += stake * ratio
        if aligned:
            aligned_stake += stake
        rows.append(
            {
                "uid": validator["uid"],
                "hotkey": validator["hotkey"],
                "stake": stake,
                "alignment_ratio": ratio,
                "aligned": aligned,
                "burn_only": validator["burn_only"],
                "stale": validator["stale"],
                "last_update": validator["last_update"],
                "blocks_since_update": validator["blocks_since_update"],
                "reasons": reasons,
            }
        )

    return {
        "schema": SCHEMA,
        "block": block,
        "options": settings,
        "validator_count": len(rows),
        "validators": rows,
        "total_stake": total_stake,
        "aligned_stake": aligned_stake,
        "aligned_stake_pct": _percent(aligned_stake, total_stake),
        "stake_weighted_alignment_pct": _percent(weighted_alignment, total_stake),
        "diverged_validators": [row["uid"] for row in rows if not row["aligned"]],
        "burn_only_validators": [row["uid"] for row in rows if row["burn_only"]],
        "stale_validators": [row["uid"] for row in rows if row["stale"]],
        "yuma_majority": total_stake > 0
        and aligned_stake >= settings["majority_threshold"] * total_stake,
        "disclaimer": DISCLAIMER,
    }
