"""Cost per Accepted Outcome (CPAO) and a comparison scorecard.

CPAO is the total cost of producing work (compute + retries + verification +
human review) divided by the number of outcomes that were *independently*
accepted, i.e. accepted by someone other than the producer. A workflow that
is cheap per attempt but rarely accepted therefore scores poorly.

``build_scorecard`` compares a candidate (typically a decentralized subnet)
against one or more centralized alternatives across eight dimensions, each
with a fixed direction (lower or higher is better). Amounts are tracked as
``Decimal`` for exact, deterministic arithmetic; invalid inputs raise
``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Iterable

__all__ = [
    "ComparisonResult",
    "CostBreakdown",
    "Dimension",
    "DimensionScore",
    "Outcome",
    "Scorecard",
    "SolutionProfile",
    "Winner",
    "build_scorecard",
    "cost_per_accepted_outcome",
    "count_independently_accepted",
]

_ZERO = Decimal(0)
_ONE = Decimal(1)


def _to_amount(value: Any, name: str) -> Decimal:
    """Convert ``value`` to a finite, non-negative ``Decimal`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative")
    return amount


def _to_count(value: Any, name: str) -> int:
    """Return ``value`` if it is an ``int`` >= 0, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _to_identifier(value: Any, name: str) -> str:
    """Return ``value`` stripped if it is a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class CostBreakdown:
    """Cost components of a workflow, normalised to non-negative ``Decimal``."""

    compute: Decimal = _ZERO
    retry: Decimal = _ZERO
    verification: Decimal = _ZERO
    review: Decimal = _ZERO

    def __post_init__(self) -> None:
        for name in ("compute", "retry", "verification", "review"):
            object.__setattr__(self, name, _to_amount(getattr(self, name), name))

    @property
    def total(self) -> Decimal:
        return self.compute + self.retry + self.verification + self.review

    def share(self, component: str) -> Decimal | None:
        """Return ``component``'s fraction of the total, or ``None`` if the total is zero."""
        if component not in ("compute", "retry", "verification", "review"):
            raise ValueError(f"unknown cost component: {component!r}")
        total = self.total
        return None if total == 0 else getattr(self, component) / total


@dataclass(frozen=True)
class Outcome:
    """A produced outcome and who (if anyone) accepted it."""

    outcome_id: str
    producer: str
    accepted_by: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome_id", _to_identifier(self.outcome_id, "outcome_id"))
        object.__setattr__(self, "producer", _to_identifier(self.producer, "producer"))
        if self.accepted_by is not None:
            object.__setattr__(self, "accepted_by", _to_identifier(self.accepted_by, "accepted_by"))

    @property
    def independently_accepted(self) -> bool:
        """True when accepted by a party other than the producer."""
        return self.accepted_by is not None and self.accepted_by != self.producer


def count_independently_accepted(outcomes: Iterable[Outcome]) -> int:
    """Count independently accepted outcomes; duplicate ``outcome_id`` values raise ``ValueError``."""
    seen: set[str] = set()
    accepted = 0
    for outcome in outcomes:
        if not isinstance(outcome, Outcome):
            raise ValueError(f"expected Outcome, got {type(outcome).__name__}")
        if outcome.outcome_id in seen:
            raise ValueError(f"duplicate outcome_id: {outcome.outcome_id}")
        seen.add(outcome.outcome_id)
        accepted += outcome.independently_accepted
    return accepted


def cost_per_accepted_outcome(costs: CostBreakdown, accepted_outcomes: int) -> Decimal | None:
    """Return total cost divided by ``accepted_outcomes``, or ``None`` when nothing was accepted."""
    accepted = _to_count(accepted_outcomes, "accepted_outcomes")
    return None if accepted == 0 else costs.total / accepted


@dataclass(frozen=True)
class SolutionProfile:
    """Observed cost, acceptance and service figures for one solution.

    ``accepted`` counts independently accepted outcomes and may not exceed
    ``attempted``. ``availability`` is a fraction in ``[0, 1]``.
    """

    name: str
    costs: CostBreakdown
    attempted: int
    accepted: int
    latency_seconds: Decimal
    availability: Decimal
    provider_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _to_identifier(self.name, "name"))
        if not isinstance(self.costs, CostBreakdown):
            raise ValueError("costs must be a CostBreakdown")
        _to_count(self.attempted, "attempted")
        _to_count(self.accepted, "accepted")
        if self.accepted > self.attempted:
            raise ValueError("accepted must not exceed attempted")
        object.__setattr__(self, "latency_seconds", _to_amount(self.latency_seconds, "latency_seconds"))
        availability = _to_amount(self.availability, "availability")
        if availability > _ONE:
            raise ValueError("availability must be between 0 and 1")
        object.__setattr__(self, "availability", availability)
        _to_count(self.provider_count, "provider_count")

    @property
    def cost_per_accepted_outcome(self) -> Decimal | None:
        return cost_per_accepted_outcome(self.costs, self.accepted)

    @property
    def acceptance_rate(self) -> Decimal | None:
        return None if self.attempted == 0 else Decimal(self.accepted) / self.attempted


class Dimension(str, Enum):
    """The eight scorecard dimensions."""

    COST_PER_ACCEPTED_OUTCOME = "cost_per_accepted_outcome"
    ACCEPTANCE_RATE = "acceptance_rate"
    RETRY_OVERHEAD = "retry_overhead"
    VERIFICATION_OVERHEAD = "verification_overhead"
    REVIEW_OVERHEAD = "review_overhead"
    LATENCY = "latency"
    AVAILABILITY = "availability"
    PROVIDER_DIVERSITY = "provider_diversity"

    @property
    def higher_is_better(self) -> bool:
        return self in _HIGHER_IS_BETTER

    def measure(self, profile: SolutionProfile) -> Decimal | None:
        """Return ``profile``'s value on this dimension, or ``None`` if undefined."""
        if self is Dimension.COST_PER_ACCEPTED_OUTCOME:
            return profile.cost_per_accepted_outcome
        if self is Dimension.ACCEPTANCE_RATE:
            return profile.acceptance_rate
        if self is Dimension.RETRY_OVERHEAD:
            return profile.costs.share("retry")
        if self is Dimension.VERIFICATION_OVERHEAD:
            return profile.costs.share("verification")
        if self is Dimension.REVIEW_OVERHEAD:
            return profile.costs.share("review")
        if self is Dimension.LATENCY:
            return profile.latency_seconds
        if self is Dimension.AVAILABILITY:
            return profile.availability
        return Decimal(profile.provider_count)


_HIGHER_IS_BETTER = frozenset(
    {Dimension.ACCEPTANCE_RATE, Dimension.AVAILABILITY, Dimension.PROVIDER_DIVERSITY}
)


class Winner(str, Enum):
    """Which side a dimension favours."""

    CANDIDATE = "candidate"
    ALTERNATIVE = "alternative"
    TIE = "tie"


def _pick_winner(dimension: Dimension, candidate: Decimal | None, alternative: Decimal | None) -> Winner:
    """Compare two values; an undefined value always loses to a defined one."""
    if candidate is None or alternative is None:
        if candidate is None and alternative is None:
            return Winner.TIE
        return Winner.ALTERNATIVE if candidate is None else Winner.CANDIDATE
    if candidate == alternative:
        return Winner.TIE
    candidate_better = candidate > alternative if dimension.higher_is_better else candidate < alternative
    return Winner.CANDIDATE if candidate_better else Winner.ALTERNATIVE


@dataclass(frozen=True)
class DimensionScore:
    """One dimension's values for both sides and the resulting winner."""

    dimension: Dimension
    candidate: Decimal | None
    alternative: Decimal | None
    winner: Winner


@dataclass(frozen=True)
class ComparisonResult:
    """Scores of the candidate against a single centralized alternative."""

    alternative: str
    scores: tuple[DimensionScore, ...]

    def count(self, winner: Winner) -> int:
        return sum(score.winner is winner for score in self.scores)

    @property
    def candidate_wins(self) -> int:
        return self.count(Winner.CANDIDATE)

    @property
    def alternative_wins(self) -> int:
        return self.count(Winner.ALTERNATIVE)

    @property
    def ties(self) -> int:
        return self.count(Winner.TIE)

    @property
    def verdict(self) -> Winner:
        """Overall winner by number of dimensions won."""
        if self.candidate_wins == self.alternative_wins:
            return Winner.TIE
        return Winner.CANDIDATE if self.candidate_wins > self.alternative_wins else Winner.ALTERNATIVE


@dataclass(frozen=True)
class Scorecard:
    """Candidate compared against every centralized alternative, in input order."""

    candidate: str
    comparisons: tuple[ComparisonResult, ...]


def build_scorecard(candidate: SolutionProfile, alternatives: Iterable[SolutionProfile]) -> Scorecard:
    """Score ``candidate`` against each alternative on all eight dimensions.

    Raises ``ValueError`` if no alternatives are given or names are not unique.
    """
    if not isinstance(candidate, SolutionProfile):
        raise ValueError("candidate must be a SolutionProfile")
    alternatives = tuple(alternatives)
    if not alternatives:
        raise ValueError("at least one alternative is required")
    names = {candidate.name}
    comparisons = []
    for alternative in alternatives:
        if not isinstance(alternative, SolutionProfile):
            raise ValueError("alternatives must be SolutionProfile instances")
        if alternative.name in names:
            raise ValueError(f"duplicate solution name: {alternative.name}")
        names.add(alternative.name)
        scores = []
        for dimension in Dimension:
            candidate_value = dimension.measure(candidate)
            alternative_value = dimension.measure(alternative)
            scores.append(
                DimensionScore(
                    dimension=dimension,
                    candidate=candidate_value,
                    alternative=alternative_value,
                    winner=_pick_winner(dimension, candidate_value, alternative_value),
                )
            )
        comparisons.append(ComparisonResult(alternative=alternative.name, scores=tuple(scores)))
    return Scorecard(candidate=candidate.name, comparisons=tuple(comparisons))
