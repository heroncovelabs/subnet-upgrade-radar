"""Evaluate capability-gated roadmap phase transitions (stdlib only).

The Capability Map roadmap advances through four phases:

1. Map & Baseline
2. Verified Composable Pipelines
3. Swappable Multi-Subnet Workflows
4. Open Ecosystem Parity

A phase is entered only when the measured evidence meets every criterion of
the gate leading into it; calendar dates never advance a phase. Gates are
sequential: meeting a later gate does not skip an earlier unmet one.

Gate criteria (each a minimum the measured metric must reach):

* Phase 1 -> 2: ``mapped_capabilities >= 10``, ``baseline_coverage >= 0.8``
* Phase 2 -> 3: ``verified_pipelines >= 3``, ``pipeline_reproduction_rate >= 0.9``
* Phase 3 -> 4: ``multi_subnet_workflows >= 2``, ``swap_success_rate >= 0.95``

Metrics are counts (integers >= 0) or rates (numbers in ``[0, 1]``). A metric
that is missing or ``None`` counts as unmeasured and never meets a criterion.
Unknown metric names (such as target dates) raise ``ValueError`` so that
nothing other than the measured evidence can influence the verdict.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

__all__ = [
    "GATES",
    "PHASE_NAMES",
    "GateCriterion",
    "GateResult",
    "PhaseGate",
    "PhaseGateInput",
    "PhaseGateVerdict",
    "UnmetCriterion",
    "evaluate_phase_gates",
]

PHASE_NAMES: dict[int, str] = {
    1: "Map & Baseline",
    2: "Verified Composable Pipelines",
    3: "Swappable Multi-Subnet Workflows",
    4: "Open Ecosystem Parity",
}

_COUNT_METRICS = frozenset({"mapped_capabilities", "verified_pipelines", "multi_subnet_workflows"})
_RATE_METRICS = frozenset({"baseline_coverage", "pipeline_reproduction_rate", "swap_success_rate"})


@dataclass(frozen=True)
class PhaseGateInput:
    """Measured evidence metrics; ``None`` means the metric was not measured."""

    mapped_capabilities: int | None = None
    baseline_coverage: float | None = None
    verified_pipelines: int | None = None
    pipeline_reproduction_rate: float | None = None
    multi_subnet_workflows: int | None = None
    swap_success_rate: float | None = None

    def __post_init__(self) -> None:
        for name in _COUNT_METRICS:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0")
        for name in _RATE_METRICS:
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be a number between 0 and 1")

    @classmethod
    def from_mapping(cls, metrics: Mapping[str, Any]) -> PhaseGateInput:
        """Build an input from a mapping, rejecting metric names it does not know."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(str(key) for key in metrics if key not in known)
        if unknown:
            raise ValueError(f"unknown metrics: {', '.join(unknown)}")
        return cls(**metrics)


@dataclass(frozen=True)
class GateCriterion:
    """A minimum value a measured metric must reach."""

    metric: str
    threshold: float

    def is_met(self, measured: float | None) -> bool:
        return measured is not None and measured >= self.threshold

    def describe(self) -> str:
        return f"{self.metric} >= {self.threshold}"


@dataclass(frozen=True)
class PhaseGate:
    """The criteria that must all be met to move from ``from_phase`` to ``to_phase``."""

    from_phase: int
    to_phase: int
    criteria: tuple[GateCriterion, ...]


GATES: tuple[PhaseGate, ...] = (
    PhaseGate(1, 2, (GateCriterion("mapped_capabilities", 10), GateCriterion("baseline_coverage", 0.8))),
    PhaseGate(
        2, 3, (GateCriterion("verified_pipelines", 3), GateCriterion("pipeline_reproduction_rate", 0.9))
    ),
    PhaseGate(3, 4, (GateCriterion("multi_subnet_workflows", 2), GateCriterion("swap_success_rate", 0.95))),
)


@dataclass(frozen=True)
class UnmetCriterion:
    """A gate criterion the evidence does not satisfy, with the measured value."""

    criterion: GateCriterion
    measured: float | None

    @property
    def message(self) -> str:
        measured = "not measured" if self.measured is None else f"measured {self.measured}"
        return f"{self.criterion.describe()} ({measured})"


@dataclass(frozen=True)
class GateResult:
    """The outcome of checking one gate against the evidence."""

    gate: PhaseGate
    unmet: tuple[UnmetCriterion, ...]

    @property
    def passed(self) -> bool:
        return not self.unmet


@dataclass(frozen=True)
class PhaseGateVerdict:
    """The phase the evidence supports and what blocks the next transition."""

    phase: int
    gates: tuple[GateResult, ...]

    @property
    def phase_name(self) -> str:
        return PHASE_NAMES[self.phase]

    @property
    def next_phase(self) -> int | None:
        return self.phase + 1 if self.phase + 1 in PHASE_NAMES else None

    @property
    def unmet_criteria(self) -> tuple[UnmetCriterion, ...]:
        """Unmet criteria of the gate into the next phase (empty in the final phase)."""
        if self.next_phase is None:
            return ()
        return self.gates[self.phase - 1].unmet

    @property
    def unmet_messages(self) -> tuple[str, ...]:
        return tuple(item.message for item in self.unmet_criteria)


def evaluate_phase_gates(metrics: PhaseGateInput | Mapping[str, Any]) -> PhaseGateVerdict:
    """Return the highest phase whose gates, taken in order, are all met by ``metrics``."""
    if not isinstance(metrics, PhaseGateInput):
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a PhaseGateInput or a mapping")
        metrics = PhaseGateInput.from_mapping(metrics)

    results = []
    for gate in GATES:
        unmet = []
        for criterion in gate.criteria:
            measured = getattr(metrics, criterion.metric)
            if not criterion.is_met(measured):
                unmet.append(UnmetCriterion(criterion, measured))
        results.append(GateResult(gate, tuple(unmet)))

    phase = 1
    for result in results:
        if not result.passed:
            break
        phase = result.gate.to_phase
    return PhaseGateVerdict(phase=phase, gates=tuple(results))
