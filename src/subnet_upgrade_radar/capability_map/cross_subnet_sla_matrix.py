"""Composite SLA of a multi-subnet workflow chain.

A workflow such as *inference -> storage -> verification* only succeeds when
every layer succeeds, so the layers form a serial chain:

* composite availability is the product of the layer availabilities;
* composite P95 latency is reported as the sum of the layer P95 latencies.
  Percentiles are not additive, so this is a conservative upper bound;
* the end-to-end failure budget is propagated along the chain: layer ``i``
  is charged ``prod(availability[:i]) * (1 - availability[i])``, the
  probability that a request survives every earlier layer and then fails at
  layer ``i``. These charges sum exactly to the composite failure rate.

The weakest reliability link is the layer with the lowest availability (the
earliest in the chain on ties). Invalid inputs raise ``ValueError``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "CompositeSlaReport",
    "LayerBreakdown",
    "LayerSla",
    "evaluate_composite_sla",
]


def _to_fraction(value: Any, name: str) -> float:
    """Return ``value`` as a float in ``[0, 1]`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


def _to_latency(value: Any, name: str) -> float:
    """Return ``value`` as a finite, non-negative float or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


@dataclass(frozen=True)
class LayerSla:
    """Observed SLA of one subnet layer in a workflow chain."""

    name: str
    availability: float
    p95_latency_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "availability", _to_fraction(self.availability, "availability"))
        object.__setattr__(self, "p95_latency_ms", _to_latency(self.p95_latency_ms, "p95_latency_ms"))

    @property
    def failure_rate(self) -> float:
        return 1.0 - self.availability


@dataclass(frozen=True)
class LayerBreakdown:
    """One row of the SLA matrix: a layer's share of the end-to-end figures.

    ``failure_contribution`` is the probability that a request reaches this
    layer and fails there. ``failure_share`` and ``latency_share`` are this
    layer's fractions of the composite failure rate and P95 latency (``0.0``
    when the composite value is zero).
    """

    name: str
    availability: float
    p95_latency_ms: float
    reach_probability: float
    failure_contribution: float
    failure_share: float
    latency_share: float


@dataclass(frozen=True)
class CompositeSlaReport:
    """End-to-end SLA of a workflow chain with a per-layer breakdown in chain order."""

    layers: tuple[LayerBreakdown, ...]
    composite_availability: float
    composite_failure_rate: float
    composite_p95_latency_ms: float
    weakest_link: str
    target_availability: float | None = None

    @property
    def failure_budget(self) -> float | None:
        """Allowed end-to-end failure rate, or ``None`` without a target."""
        return None if self.target_availability is None else 1.0 - self.target_availability

    @property
    def budget_consumed(self) -> float | None:
        """Fraction of the failure budget used; above ``1.0`` means the target is missed."""
        budget = self.failure_budget
        return None if budget is None else self.composite_failure_rate / budget

    @property
    def meets_target(self) -> bool | None:
        if self.target_availability is None:
            return None
        return self.composite_availability >= self.target_availability

    def layer(self, name: str) -> LayerBreakdown:
        """Return the breakdown row for ``name`` or raise ``KeyError``."""
        for row in self.layers:
            if row.name == name:
                return row
        raise KeyError(name)


def evaluate_composite_sla(
    chain: Iterable[LayerSla], *, target_availability: float | None = None
) -> CompositeSlaReport:
    """Compose the SLAs of ``chain`` (in execution order) into one report.

    ``target_availability`` optionally sets an end-to-end target in ``(0, 1)``
    against which the propagated failure budget is measured. Raises
    ``ValueError`` for an empty chain, non-``LayerSla`` items or duplicate
    layer names.
    """
    layers = tuple(chain)
    if not layers:
        raise ValueError("chain must contain at least one layer")
    names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, LayerSla):
            raise ValueError(f"expected LayerSla, got {type(layer).__name__}")
        if layer.name in names:
            raise ValueError(f"duplicate layer name: {layer.name}")
        names.add(layer.name)
    if target_availability is not None:
        target_availability = _to_fraction(target_availability, "target_availability")
        if target_availability in (0.0, 1.0):
            raise ValueError("target_availability must be strictly between 0 and 1")

    reach = 1.0
    reach_probabilities = []
    contributions = []
    for layer in layers:
        reach_probabilities.append(reach)
        contributions.append(reach * layer.failure_rate)
        reach *= layer.availability
    composite_availability = reach
    composite_failure_rate = 1.0 - composite_availability
    total_latency = math.fsum(layer.p95_latency_ms for layer in layers)

    rows = tuple(
        LayerBreakdown(
            name=layer.name,
            availability=layer.availability,
            p95_latency_ms=layer.p95_latency_ms,
            reach_probability=reached,
            failure_contribution=contribution,
            failure_share=contribution / composite_failure_rate if composite_failure_rate else 0.0,
            latency_share=layer.p95_latency_ms / total_latency if total_latency else 0.0,
        )
        for layer, reached, contribution in zip(layers, reach_probabilities, contributions)
    )
    weakest = min(layers, key=lambda layer: layer.availability)
    return CompositeSlaReport(
        layers=rows,
        composite_availability=composite_availability,
        composite_failure_rate=composite_failure_rate,
        composite_p95_latency_ms=total_latency,
        weakest_link=weakest.name,
        target_availability=target_availability,
    )
