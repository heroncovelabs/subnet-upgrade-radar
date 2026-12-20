"""Composite subnet health score (stdlib only).

Each subnet is a mapping::

    {
        "netuid": 1,
        "uptime": 0.98,
        "validators": [{"hotkey": "5F...", "coldkey": "5C...", "stake": 1200.0}],
        "emissions": [0.041, 0.040, 0.042],
    }

``netuid`` is a non-negative ``int``; ``uptime`` a finite fraction in
``[0, 1]``; ``validators`` a list of mappings with a non-empty ``hotkey`` and
``coldkey`` and a finite non-negative ``stake``; ``emissions`` a list of finite
non-negative per-epoch emissions.  ``bool`` is never accepted as a number.

:func:`scoreSubnetHealth` scores four components, each in ``[0, 1]`` with
higher meaning healthier:

* ``uptime`` -- the reported uptime fraction;
* ``stake_concentration`` -- ``1`` minus the normalized Herfindahl-Hirschman
  index of validator stake, so evenly spread stake scores ``1`` and a single
  holder scores ``0``.  No validators or zero total stake scores ``0``;
* ``emission_stability`` -- ``1`` minus the coefficient of variation of the
  emission series, floored at ``0``.  A single sample scores ``1``; an empty
  or all-zero series scores ``0``;
* ``validator_diversity`` -- distinct coldkeys divided by validator count, so
  every validator run by a different operator scores ``1``.  No validators
  scores ``0``.

The ``composite`` is the weighted mean of the components.  ``weights`` maps
component names (see :data:`COMPONENTS`) to finite non-negative numbers; a
missing component weighs ``0`` and ``None`` means :data:`DEFAULT_WEIGHTS`.
Scores are rounded to :data:`SCORE_DECIMALS` places and subnets are ranked
by higher composite, then lower netuid, so equal inputs always produce equal
results regardless of order.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "COMPONENTS",
    "DEFAULT_WEIGHTS",
    "SCORE_DECIMALS",
    "SubnetHealthScore",
    "scoreSubnetHealth",
    "score_subnet_health",
]

#: Decimal places kept on every reported score.
SCORE_DECIMALS = 6

#: Names of the scored components, in reporting order.
COMPONENTS = ("uptime", "stake_concentration", "emission_stability", "validator_diversity")

#: Weights used when none are supplied: every component counts equally.
DEFAULT_WEIGHTS: Mapping[str, float] = {name: 1.0 for name in COMPONENTS}


@dataclass(frozen=True)
class SubnetHealthScore:
    """Health score for one subnet.

    Attributes:
        rank: 1-based position, healthiest first.
        netuid: Subnet the score belongs to.
        composite: Weighted mean of the four component scores.
        uptime: Uptime component score.
        stake_concentration: Stake spread score (``1`` is evenly spread).
        emission_stability: Emission steadiness score.
        validator_diversity: Operator diversity score.
    """

    rank: int
    netuid: int
    composite: float
    uptime: float
    stake_concentration: float
    emission_stability: float
    validator_diversity: float


def _round(value: float) -> float:
    # Adding 0.0 folds a rounded -0.0 into 0.0.
    return round(value, SCORE_DECIMALS) + 0.0


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")
    return float(value)


def _parse_weights(weights: Mapping[str, Any] | None) -> dict[str, float]:
    if weights is None:
        weights = DEFAULT_WEIGHTS
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping")
    unknown = sorted(set(weights) - set(COMPONENTS), key=str)
    if unknown:
        raise ValueError(f"unknown weight components: {unknown}")
    parsed = {name: _number(weights.get(name, 0.0), f"weight {name!r}") for name in COMPONENTS}
    if math.fsum(parsed.values()) <= 0:
        raise ValueError("weights must not all be zero")
    return parsed


def _stake_concentration(stakes: list[float]) -> float:
    total = math.fsum(stakes)
    if total == 0 or len(stakes) == 1:
        return 0.0
    hhi = math.fsum((stake / total) ** 2 for stake in stakes)
    floor = 1 / len(stakes)
    return min(1.0, max(0.0, 1 - (hhi - floor) / (1 - floor)))


def _emission_stability(emissions: list[float]) -> float:
    mean = math.fsum(emissions) / len(emissions) if emissions else 0.0
    if mean == 0:
        return 0.0
    return max(0.0, 1 - statistics.pstdev(emissions) / mean)


def _validator_diversity(validators: list[tuple[str, str, float]]) -> float:
    if not validators:
        return 0.0
    return len({coldkey for _, coldkey, _ in validators}) / len(validators)


def _parse_validators(netuid: int, raw: Any) -> list[tuple[str, str, float]]:
    if not isinstance(raw, list):
        raise TypeError(f"subnet {netuid} validators must be a list")
    validators = []
    seen: set[str] = set()
    for validator in raw:
        if not isinstance(validator, Mapping):
            raise TypeError(f"subnet {netuid} validators must be mappings")
        hotkey, coldkey = validator.get("hotkey"), validator.get("coldkey")
        for label, key in (("hotkey", hotkey), ("coldkey", coldkey)):
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"subnet {netuid} has a validator with an invalid {label}")
        hotkey = hotkey.strip()
        if hotkey in seen:
            raise ValueError(f"duplicate validator {hotkey} on subnet {netuid}")
        seen.add(hotkey)
        stake = _number(validator.get("stake"), f"validator {hotkey} stake")
        validators.append((hotkey, coldkey.strip(), stake))
    return validators


def _score(subnet: Any, weights: dict[str, float]) -> SubnetHealthScore:
    if not isinstance(subnet, Mapping):
        raise TypeError("subnets must be mappings")
    for key in ("netuid", "uptime", "validators", "emissions"):
        if key not in subnet:
            raise ValueError(f"subnet is missing {key!r}")
    netuid = subnet["netuid"]
    if isinstance(netuid, bool) or not isinstance(netuid, int) or netuid < 0:
        raise ValueError("netuid must be a non-negative integer")
    uptime = _number(subnet["uptime"], f"subnet {netuid} uptime")
    if uptime > 1:
        raise ValueError(f"subnet {netuid} uptime must be within [0, 1]")
    validators = _parse_validators(netuid, subnet["validators"])
    raw_emissions = subnet["emissions"]
    if not isinstance(raw_emissions, list):
        raise TypeError(f"subnet {netuid} emissions must be a list")
    emissions = [_number(e, f"subnet {netuid} emission") for e in raw_emissions]

    components = {
        "uptime": uptime,
        "stake_concentration": _stake_concentration([stake for _, _, stake in validators]),
        "emission_stability": _emission_stability(emissions),
        "validator_diversity": _validator_diversity(validators),
    }
    composite = math.fsum(weights[name] * components[name] for name in COMPONENTS)
    composite /= math.fsum(weights.values())
    return SubnetHealthScore(
        rank=0,
        netuid=netuid,
        composite=_round(composite),
        **{name: _round(components[name]) for name in COMPONENTS},
    )


def scoreSubnetHealth(
    subnets: Iterable[Mapping[str, Any]],
    weights: Mapping[str, Any] | None = None,
) -> list[SubnetHealthScore]:
    """Score every subnet and rank them healthiest first.

    Returns an empty list when there are no subnets. Raises ``TypeError`` or
    ``ValueError`` on malformed subnets or weights, or a duplicate netuid.
    """
    parsed_weights = _parse_weights(weights)
    scores: list[SubnetHealthScore] = []
    seen: set[int] = set()
    for subnet in subnets:
        score = _score(subnet, parsed_weights)
        if score.netuid in seen:
            raise ValueError(f"duplicate subnet {score.netuid}")
        seen.add(score.netuid)
        scores.append(score)
    scores.sort(key=lambda s: (-s.composite, s.netuid))
    return [replace(s, rank=position) for position, s in enumerate(scores, start=1)]


score_subnet_health = scoreSubnetHealth
