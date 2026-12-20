"""Score validator weight vectors for weight-copying anomalies (stdlib only).

Weight copying is when a validator sets weights by mirroring another
validator instead of evaluating miners itself.  :func:`scoreWeightCopyAnomalies`
takes an injected mapping of ``{validator: weight_vector}`` and, for every
validator, finds the *closest source*: the other validator whose weight
vector has the highest cosine similarity to its own.  That similarity is the
validator's anomaly score (``0.0`` -- nothing in common, ``1.0`` -- an exact
proportional copy).

A weight vector is either a mapping of ``{target_uid: weight}`` or a sequence
of weights indexed by uid.  Weights must be finite and non-negative; vectors
are compared on the union of their targets, so a missing target counts as
weight ``0``.

Options (all optional):

* ``threshold`` -- score at or above which a validator is ``flagged``
  (default :data:`DEFAULT_THRESHOLD`, must be within ``[0, 1]``);
* ``commit_blocks`` -- mapping of ``{validator: block}`` at which each
  validator committed its weights.  When given, a validator can only copy
  from a validator that committed in a strictly earlier block, and every
  validator must have a block.

Deterministic tie handling
--------------------------
* Equal similarities are attributed to the source with the earliest commit
  block (when ``commit_blocks`` is given) and then the lexically smallest id.
* Validators whose vector is all zeros cannot be compared: they score
  ``0.0`` with no source and are never picked as a source.
* Results are ordered by descending score, then ascending validator id.

Malformed input raises ``TypeError`` (wrong container or value type) or
``ValueError`` (blank or duplicate ids, negative or non-finite weights,
unknown options, an out-of-range threshold or missing commit blocks).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLD",
    "SCORE_DECIMALS",
    "WeightCopyAnomaly",
    "scoreWeightCopyAnomalies",
    "score_weight_copy_anomalies",
]

#: Default similarity at or above which a validator is flagged as a copier.
DEFAULT_THRESHOLD = 0.95

#: Decimal places kept on every reported score.
SCORE_DECIMALS = 6

_OPTION_KEYS = frozenset({"threshold", "commit_blocks"})


@dataclass(frozen=True)
class WeightCopyAnomaly:
    """Copy-similarity score of one validator.

    Attributes:
        validator: Validator id (stripped).
        closest_source: Id of the most similar eligible validator, or ``None``
            when no validator could be compared with it.
        score: Cosine similarity to ``closest_source`` rounded to
            :data:`SCORE_DECIMALS` places, ``0.0`` without a source.
        flagged: ``True`` when ``score`` reaches the threshold.
        candidates: Number of eligible sources that were compared.
    """

    validator: str
    closest_source: str | None
    score: float
    flagged: bool
    candidates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator": self.validator,
            "closest_source": self.closest_source,
            "score": self.score,
            "flagged": self.flagged,
            "candidates": self.candidates,
        }


def _validator_id(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"validator id must be a str, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("validator id must be a non-empty string")
    return cleaned


def _weight(value: Any, validator: str, target: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"validator {validator}: weight for {target!r} must be a number, "
            f"got {type(value).__name__}"
        )
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(
            f"validator {validator}: weight for {target!r} must be finite and "
            f"non-negative, got {value!r}"
        )
    return weight


def _parse_vector(validator: str, vector: Any) -> dict[Any, float]:
    """Return the vector as ``{target: weight}`` without zero entries."""
    if isinstance(vector, Mapping):
        items = list(vector.items())
    elif isinstance(vector, Sequence) and not isinstance(vector, (str, bytes, bytearray)):
        items = list(enumerate(vector))
    else:
        raise TypeError(
            f"validator {validator}: weight vector must be a mapping or a sequence, "
            f"got {type(vector).__name__}"
        )
    parsed: dict[Any, float] = {}
    for target, value in items:
        if isinstance(target, bool) or not isinstance(target, (str, int)):
            raise TypeError(f"validator {validator}: target {target!r} must be a str or int")
        weight = _weight(value, validator, target)
        if weight > 0:
            parsed[target] = weight
    return parsed


def _unit(vector: dict[Any, float]) -> dict[Any, float] | None:
    """Scale ``vector`` to unit length, or return ``None`` for a zero vector.

    Weights are divided by the largest one first so that extreme finite
    weights cannot overflow or underflow when squared.
    """
    if not vector:
        return None
    peak = max(vector.values())
    scaled = {target: weight / peak for target, weight in vector.items()}
    norm = math.sqrt(math.fsum(weight * weight for weight in scaled.values()))
    return {target: weight / norm for target, weight in scaled.items()}


def _cosine(left: dict[Any, float], right: dict[Any, float]) -> float:
    if len(right) < len(left):
        left, right = right, left
    dot = math.fsum(weight * right[target] for target, weight in left.items() if target in right)
    return max(0.0, min(1.0, dot))


def _parse_options(options: Any, validators: list[str]) -> tuple[float, dict[str, int] | None]:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown options: {', '.join(unknown)}")

    threshold = options.get("threshold", DEFAULT_THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be within [0, 1], got {threshold!r}")

    raw_blocks = options.get("commit_blocks")
    if raw_blocks is None:
        return float(threshold), None
    if not isinstance(raw_blocks, Mapping):
        raise TypeError("commit_blocks must be a mapping of validator id to block")
    blocks: dict[str, int] = {}
    for raw_id, block in raw_blocks.items():
        validator = _validator_id(raw_id)
        if isinstance(block, bool) or not isinstance(block, int) or block < 0:
            raise ValueError(f"commit block for {validator} must be a non-negative integer")
        blocks[validator] = block
    missing = [validator for validator in validators if validator not in blocks]
    if missing:
        raise ValueError(f"commit_blocks is missing validators: {', '.join(missing)}")
    return float(threshold), blocks


def scoreWeightCopyAnomalies(
    vectors: Mapping[str, Any],
    options: Mapping[str, Any] | None = None,
) -> list[WeightCopyAnomaly]:
    """Score every validator's weight vector against its closest source.

    Returns one :class:`WeightCopyAnomaly` per validator, ordered by
    descending score then validator id; an empty mapping yields ``[]``.  See
    the module docstring for the accepted options and tie rules.
    """
    if not isinstance(vectors, Mapping):
        raise TypeError(f"vectors must be a mapping, got {type(vectors).__name__}")
    parsed: dict[str, dict[Any, float]] = {}
    for raw_id, vector in vectors.items():
        validator = _validator_id(raw_id)
        if validator in parsed:
            raise ValueError(f"duplicate validator id {validator!r} after normalisation")
        parsed[validator] = _parse_vector(validator, vector)

    validators = sorted(parsed)
    threshold, blocks = _parse_options(options, validators)
    units = {validator: _unit(parsed[validator]) for validator in validators}

    def source_order(source: str) -> tuple[int, str]:
        return (blocks[source] if blocks is not None else 0, source)

    results: list[WeightCopyAnomaly] = []
    for validator in validators:
        unit = units[validator]
        best_source: str | None = None
        best_score = 0.0
        candidates = 0
        if unit is not None:
            for source in sorted(validators, key=source_order):
                other = units[source]
                if source == validator or other is None:
                    continue
                if blocks is not None and blocks[source] >= blocks[validator]:
                    continue
                candidates += 1
                score = round(_cosine(unit, other), SCORE_DECIMALS) + 0.0
                if best_source is None or score > best_score:
                    best_source, best_score = source, score
        results.append(
            WeightCopyAnomaly(
                validator=validator,
                closest_source=best_source,
                score=best_score,
                flagged=best_source is not None and best_score >= threshold,
                candidates=candidates,
            )
        )
    results.sort(key=lambda anomaly: (-anomaly.score, anomaly.validator))
    return results


score_weight_copy_anomalies = scoreWeightCopyAnomalies
"""Snake-case alias of :func:`scoreWeightCopyAnomalies` (same function object)."""
