"""Validator weight-submission liveness SLO tracker (standard library only).

Inputs
------
* ``submissions`` -- iterable of mappings with ``validator`` (non-empty str)
  and ``block`` (non-negative int): a block at which the validator submitted
  weights.  A validator may submit many times, in any order.
* ``validators`` -- mapping ``validator -> stake`` (non-negative finite
  number) naming the validator set.  An iterable of names means equal stake 1.
* ``epochs`` -- epoch boundaries: either an ``int`` epoch length in blocks
  (epoch ``e`` covers blocks ``[e*L, (e+1)*L - 1]``, evaluated for ``first``
  through ``last`` epochs) or a mapping ``epoch -> end_block``.

Definitions
-----------
For each epoch the *reference block* is the epoch's end block.  A validator's
*stale-block age* is ``reference - latest submission block <= reference``
(submissions carry across epochs); a validator that has never submitted by the
reference block has age ``None`` and is *missing*.  A validator is *live* when
its age is not ``None`` and ``age <= max_age`` blocks.  *Quorum coverage* is
the stake share of live validators; the epoch meets quorum when coverage is at
least ``quorum`` (default 2/3).  The SLO is met overall when the fraction of
epochs meeting quorum is at least ``slo_target``.

Age distributions use nearest-rank percentiles over validators that have an
age.  Everything is deterministic and uses exact ``Fraction`` arithmetic for
coverage; reported ratios are floats.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

DEFAULT_MAX_AGE = 100
DEFAULT_QUORUM = Fraction(2, 3)
DEFAULT_SLO_TARGET = Fraction(99, 100)
PERCENTILES = (50, 90, 95, 99)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _frac(v: Any, name: str) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (int, float, Fraction)):
        raise ValueError(f"{name} must be a number")
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    f = Fraction(v)
    if f < 0:
        raise ValueError(f"{name} must be non-negative")
    return f


def percentile(sorted_values: List[int], pct: int) -> Optional[int]:
    """Nearest-rank percentile of an ascending list (``None`` when empty)."""
    if not sorted_values:
        return None
    if not _is_int(pct) or not 0 <= pct <= 100:
        raise ValueError("pct must be an int in 0..100")
    rank = max(1, math.ceil(pct * len(sorted_values) / 100))
    return sorted_values[rank - 1]


@dataclass(frozen=True)
class AgeDistribution:
    count: int
    minimum: Optional[int]
    maximum: Optional[int]
    mean: Optional[float]
    percentiles: Tuple[Tuple[int, Optional[int]], ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "percentiles": {f"p{p}": v for p, v in self.percentiles},
        }


def age_distribution(ages: Iterable[int]) -> AgeDistribution:
    vals = sorted(ages)
    for a in vals:
        if not _is_int(a) or a < 0:
            raise ValueError("ages must be non-negative ints")
    return AgeDistribution(
        count=len(vals),
        minimum=vals[0] if vals else None,
        maximum=vals[-1] if vals else None,
        mean=(sum(vals) / len(vals)) if vals else None,
        percentiles=tuple((p, percentile(vals, p)) for p in PERCENTILES),
    )


@dataclass(frozen=True)
class EpochLiveness:
    epoch: int
    reference_block: int
    validators: int
    live: int
    stale: int
    missing: int
    coverage: float
    quorum_met: bool
    ages: AgeDistribution
    stale_validators: Tuple[str, ...]
    missing_validators: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "reference_block": self.reference_block,
            "validators": self.validators,
            "live": self.live,
            "stale": self.stale,
            "missing": self.missing,
            "coverage": self.coverage,
            "quorum_met": self.quorum_met,
            "ages": self.ages.as_dict(),
            "stale_validators": list(self.stale_validators),
            "missing_validators": list(self.missing_validators),
        }


@dataclass(frozen=True)
class SloReport:
    epochs: Tuple[EpochLiveness, ...]
    epochs_met: int
    compliance: float
    slo_target: float
    slo_met: bool
    worst_coverage: Optional[float]
    overall_ages: AgeDistribution

    def as_dict(self) -> Dict[str, Any]:
        return {
            "epochs": [e.as_dict() for e in self.epochs],
            "epochs_met": self.epochs_met,
            "compliance": self.compliance,
            "slo_target": self.slo_target,
            "slo_met": self.slo_met,
            "worst_coverage": self.worst_coverage,
            "overall_ages": self.overall_ages.as_dict(),
        }


def _parse_validators(validators: Any) -> Dict[str, Fraction]:
    if isinstance(validators, Mapping):
        items = list(validators.items())
    else:
        if isinstance(validators, str):
            raise ValueError("validators must be a mapping or iterable of names")
        items = [(v, 1) for v in validators]
    out: Dict[str, Fraction] = {}
    for name, stake in items:
        if not isinstance(name, str) or not name:
            raise ValueError("validator names must be non-empty strings")
        if name in out:
            raise ValueError(f"duplicate validator {name!r}")
        out[name] = _frac(stake, "stake")
    return out


def _parse_epochs(epochs: Any, first: int, last: Optional[int]) -> List[Tuple[int, int]]:
    if isinstance(epochs, Mapping):
        out = []
        for e, end in epochs.items():
            if not _is_int(e) or e < 0 or not _is_int(end) or end < 0:
                raise ValueError("epochs must map non-negative int to non-negative int")
            out.append((e, end))
        out.sort()
        for (_, a), (_, b) in zip(out, out[1:]):
            if b <= a:
                raise ValueError("epoch end blocks must strictly increase")
        return out
    if not _is_int(epochs) or epochs <= 0:
        raise ValueError("epochs must be a positive int length or a mapping")
    if last is None or not _is_int(last) or not _is_int(first) or first < 0 or last < first:
        raise ValueError("first/last epoch range required with an epoch length")
    return [(e, (e + 1) * epochs - 1) for e in range(first, last + 1)]


def evaluate(
    submissions: Iterable[Mapping[str, Any]],
    validators: Any,
    epochs: Any,
    *,
    first: int = 0,
    last: Optional[int] = None,
    max_age: int = DEFAULT_MAX_AGE,
    quorum: Any = DEFAULT_QUORUM,
    slo_target: Any = DEFAULT_SLO_TARGET,
) -> SloReport:
    """Evaluate weight-submission liveness per epoch and overall."""
    if not _is_int(max_age) or max_age < 0:
        raise ValueError("max_age must be a non-negative int")
    q = _frac(quorum, "quorum")
    t = _frac(slo_target, "slo_target")
    if q > 1 or t > 1:
        raise ValueError("quorum and slo_target must be at most 1")
    stakes = _parse_validators(validators)
    total = sum(stakes.values(), Fraction(0))
    bounds = _parse_epochs(epochs, first, last)

    by_val: Dict[str, List[int]] = {v: [] for v in stakes}
    for s in submissions:
        if not isinstance(s, Mapping):
            raise ValueError("submission must be a mapping")
        v, b = s.get("validator"), s.get("block")
        if not isinstance(v, str) or not v:
            raise ValueError("submission validator must be a non-empty string")
        if not _is_int(b) or b < 0:
            raise ValueError("submission block must be a non-negative int")
        if v in by_val:  # submissions from unknown validators are ignored
            by_val[v].append(b)
    for blocks in by_val.values():
        blocks.sort()

    results: List[EpochLiveness] = []
    all_ages: List[int] = []
    for epoch, ref in bounds:
        ages: List[int] = []
        live_stake = Fraction(0)
        stale: List[str] = []
        missing: List[str] = []
        for name in sorted(stakes):
            prior = [b for b in by_val[name] if b <= ref]
            if not prior:
                missing.append(name)
                continue
            age = ref - prior[-1]
            ages.append(age)
            if age <= max_age:
                live_stake += stakes[name]
            else:
                stale.append(name)
        n = len(stakes)
        n_live = n - len(stale) - len(missing)
        cov = live_stake / total if total > 0 else Fraction(0)
        met = n > 0 and total > 0 and cov >= q
        all_ages.extend(ages)
        results.append(EpochLiveness(
            epoch=epoch, reference_block=ref, validators=n, live=n_live,
            stale=len(stale), missing=len(missing), coverage=float(cov),
            quorum_met=met, ages=age_distribution(ages),
            stale_validators=tuple(stale), missing_validators=tuple(missing),
        ))
    n_met = sum(1 for r in results if r.quorum_met)
    comp = Fraction(n_met, len(results)) if results else Fraction(0)
    return SloReport(
        epochs=tuple(results), epochs_met=n_met, compliance=float(comp),
        slo_target=float(t), slo_met=bool(results) and comp >= t,
        worst_coverage=min((r.coverage for r in results), default=None),
        overall_ages=age_distribution(all_ages),
    )
