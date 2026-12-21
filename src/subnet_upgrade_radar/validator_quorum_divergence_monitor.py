"""Validator weight-vector cosine similarity and stake-quorum divergence monitor.

Part of the Graded public repo tooling (pure stdlib, deterministic).

Each validator reports a stake and a weight vector.  The monitor builds a
stake-weighted consensus vector, measures the cosine similarity of every
validator against it, and flags validators below ``similarity_threshold`` as
holdouts.  The share of total stake held by holdouts drives the alert level:

* ``OK``       -- holdout stake below ``warn_stake_pct``;
* ``WARN``     -- holdout stake at or above ``warn_stake_pct``;
* ``CRITICAL`` -- holdout stake at or above ``critical_stake_pct``.

A validator whose weight vector is all zeros has no direction; its similarity
is reported as ``0.0`` and it counts as a holdout.  Each vector is rescaled by
its largest entry before use, so cosine similarity is unaffected and extreme
finite weights cannot overflow.

Malformed input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CRITICAL",
    "OK",
    "WARN",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DEFAULT_WARN_STAKE_PCT",
    "DEFAULT_CRITICAL_STAKE_PCT",
    "ValidatorSimilarity",
    "QuorumDivergenceReport",
    "cosine_similarity",
    "evaluate_quorum_divergence",
]

OK = "OK"
WARN = "WARN"
CRITICAL = "CRITICAL"

DEFAULT_SIMILARITY_THRESHOLD = 0.9
DEFAULT_WARN_STAKE_PCT = 10.0
DEFAULT_CRITICAL_STAKE_PCT = 33.0

_DECIMALS = 6
_SIGNATURE = "The Ormas team"


def _round(value: float) -> float:
    return round(value, _DECIMALS) + 0.0


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    if result < 0:
        raise ValueError(f"{field} must be non-negative")
    return result


def _vector(values: Any, field: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{field} must be a sequence of numbers")
    result = tuple(_number(v, f"{field} entry") for v in values)
    if not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _unit_max(vector: tuple[float, ...]) -> tuple[float, ...] | None:
    peak = max(vector)
    if peak <= 0:
        return None
    return tuple(v / peak for v in vector)


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine of two equal-length vectors already scaled to max 1 (or None-safe)."""
    dot = math.fsum(x * y for x, y in zip(a, b))
    norm = math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(y * y for y in b))
    if norm == 0 or not math.isfinite(norm):
        return 0.0
    return max(-1.0, min(1.0, dot / norm))


def cosine_similarity(left: Iterable[Any], right: Iterable[Any]) -> float:
    """Cosine similarity of two equal-length non-negative weight vectors.

    Returns ``0.0`` when either vector is all zeros.  Raises ``ValueError`` on
    unequal lengths, empty, negative or non-finite entries.
    """
    a = _vector(left, "left")
    b = _vector(right, "right")
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    ua, ub = _unit_max(a), _unit_max(b)
    if ua is None or ub is None:
        return 0.0
    return _round(_cosine(ua, ub))


@dataclass(frozen=True)
class ValidatorSimilarity:
    """Similarity of one validator to the stake-weighted consensus vector."""

    validator_id: str
    stake: float
    stake_pct: float
    similarity: float
    holdout: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator_id": self.validator_id,
            "stake": self.stake,
            "stake_pct": self.stake_pct,
            "similarity": self.similarity,
            "holdout": self.holdout,
        }


@dataclass(frozen=True)
class QuorumDivergenceReport:
    """Result of a quorum divergence evaluation."""

    level: str
    holdout_stake_pct: float
    holdout_ids: tuple[str, ...]
    validators: tuple[ValidatorSimilarity, ...]
    similarity_threshold: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "holdout_stake_pct": self.holdout_stake_pct,
            "holdout_ids": list(self.holdout_ids),
            "validators": [v.to_dict() for v in self.validators],
            "similarity_threshold": self.similarity_threshold,
            "message": self.message,
        }


def _pct(value: Any, field: str) -> float:
    result = _number(value, field)
    if result > 100:
        raise ValueError(f"{field} must be at most 100")
    return result


def evaluate_quorum_divergence(
    validators: Iterable[Mapping[str, Any]],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    warn_stake_pct: float = DEFAULT_WARN_STAKE_PCT,
    critical_stake_pct: float = DEFAULT_CRITICAL_STAKE_PCT,
) -> QuorumDivergenceReport:
    """Detect holdout validators and emit an OK/WARN/CRITICAL quorum alert.

    ``validators`` is an iterable of mappings with ``id`` (non-blank str,
    unique after stripping), ``stake`` (finite non-negative number) and
    ``weights`` (equal-length, non-empty sequence of finite non-negative
    numbers).  Total stake must be positive.  ``similarity_threshold`` must be
    in ``[0, 1]``; the stake percentages in ``[0, 100]`` with
    ``warn_stake_pct <= critical_stake_pct``.

    Validators are reported sorted by id.  A validator is a holdout when its
    similarity is strictly below ``similarity_threshold``.
    """
    threshold = _number(similarity_threshold, "similarity_threshold")
    if threshold > 1:
        raise ValueError("similarity_threshold must be at most 1")
    warn = _pct(warn_stake_pct, "warn_stake_pct")
    critical = _pct(critical_stake_pct, "critical_stake_pct")
    if warn > critical:
        raise ValueError("warn_stake_pct must not exceed critical_stake_pct")
    if isinstance(validators, (str, bytes, Mapping)) or not isinstance(validators, Iterable):
        raise TypeError("validators must be an iterable of mappings")

    entries: dict[str, tuple[float, tuple[float, ...]]] = {}
    for index, item in enumerate(validators):
        if not isinstance(item, Mapping):
            raise TypeError(f"validator[{index}] must be a mapping")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"validator[{index}] id must be a non-blank string")
        vid = raw_id.strip()
        if vid in entries:
            raise ValueError(f"duplicate validator id {vid!r}")
        stake = _number(item.get("stake"), f"stake of {vid}")
        weights = _vector(item.get("weights"), f"weights of {vid}")
        entries[vid] = (stake, weights)

    if not entries:
        raise ValueError("validators must not be empty")
    lengths = {len(w) for _, w in entries.values()}
    if len(lengths) != 1:
        raise ValueError("all weight vectors must have the same length")
    total = math.fsum(s for s, _ in entries.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("total stake must be positive and finite")

    ids = sorted(entries)
    size = lengths.pop()
    units = {vid: _unit_max(entries[vid][1]) for vid in ids}
    consensus = tuple(
        math.fsum(
            entries[vid][0] / total * units[vid][i]  # type: ignore[index]
            for vid in ids
            if units[vid] is not None
        )
        for i in range(size)
    )
    consensus_unit = _unit_max(consensus)

    rows: list[ValidatorSimilarity] = []
    holdout_stake = 0.0
    parts: list[float] = []
    for vid in ids:
        stake = entries[vid][0]
        unit = units[vid]
        sim = 0.0 if unit is None or consensus_unit is None else _round(_cosine(unit, consensus_unit))
        holdout = sim < threshold
        if holdout:
            parts.append(stake)
        rows.append(
            ValidatorSimilarity(
                validator_id=vid,
                stake=stake,
                stake_pct=_round(stake * 100.0 / total),
                similarity=sim,
                holdout=holdout,
            )
        )
    holdout_stake = math.fsum(parts)
    holdout_pct = _round(holdout_stake * 100.0 / total)
    exact_pct = holdout_stake * 100.0 / total

    if exact_pct >= critical and parts:
        level = CRITICAL
    elif exact_pct >= warn and parts:
        level = WARN
    else:
        level = OK
    holdout_ids = tuple(r.validator_id for r in rows if r.holdout)
    listed = ", ".join(holdout_ids) if holdout_ids else "none"
    message = (
        f"[{level}] Quorum divergence: {len(holdout_ids)} holdout validator(s) "
        f"({listed}) hold {holdout_pct}% of stake; "
        f"similarity threshold {threshold}. - {_SIGNATURE}"
    )
    return QuorumDivergenceReport(
        level=level,
        holdout_stake_pct=holdout_pct,
        holdout_ids=holdout_ids,
        validators=tuple(rows),
        similarity_threshold=threshold,
        message=message,
    )
