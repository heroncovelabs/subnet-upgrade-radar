"""Community adoption funnel for Capability Map listings (stdlib only).

Every listed subnet can progress through four adoption stages::

    listed -> partner_reviewed -> independently_benchmarked -> composed_in_pipeline

Each entry is a mapping keyed by ``subnet_uid`` with optional boolean flags
``partner_reviewed``, ``independently_benchmarked`` and ``composed_in_pipeline``
(missing flags count as ``False``). The funnel is strict: a subnet only counts
towards a stage when it has also reached every earlier stage, so stage counts
never increase down the funnel.

:func:`compute_adoption_funnel` returns one :class:`FunnelStageMetrics` per
stage with conversion percentages, and flags bottlenecks: every stage whose
conversion from the previous stage is below ``alert_below_pct``. Metrics and
alerts mention stages and counts only - no personal names are read or emitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

STAGE_LISTED = "listed"
STAGE_PARTNER_REVIEWED = "partner_reviewed"
STAGE_INDEPENDENTLY_BENCHMARKED = "independently_benchmarked"
STAGE_COMPOSED_IN_PIPELINE = "composed_in_pipeline"
STAGES = (
    STAGE_LISTED,
    STAGE_PARTNER_REVIEWED,
    STAGE_INDEPENDENTLY_BENCHMARKED,
    STAGE_COMPOSED_IN_PIPELINE,
)

# Entry flags for every stage after ``listed``, in funnel order.
_STAGE_FLAGS = STAGES[1:]

DEFAULT_ALERT_BELOW_PCT = 50.0


@dataclass(frozen=True)
class FunnelStageMetrics:
    """Adoption counts and conversion for one funnel stage.

    Percentages are rounded to one decimal place and are ``0.0`` when the
    denominator stage is empty.
    """

    stage: str
    count: int
    conversion_from_previous_pct: float
    conversion_from_listed_pct: float
    is_bottleneck: bool


@dataclass(frozen=True)
class AdoptionFunnel:
    """Funnel metrics for every stage plus human-readable bottleneck alerts."""

    stages: tuple[FunnelStageMetrics, ...]
    bottleneck_alerts: tuple[str, ...]

    def stage(self, name: str) -> FunnelStageMetrics:
        for metrics in self.stages:
            if metrics.stage == name:
                return metrics
        raise KeyError(name)


def _pct(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(100.0 * numerator / denominator, 1)


def _reached_stage_index(entry: Mapping[str, object]) -> int:
    """Index in :data:`STAGES` of the furthest stage reached without gaps."""
    reached = 0
    for flag in _STAGE_FLAGS:
        value = entry.get(flag, False)
        if not isinstance(value, bool):
            raise ValueError(f"{flag} must be a boolean")
        if not value:
            break
        reached += 1
    return reached


def compute_adoption_funnel(
    entries: Iterable[Mapping[str, object]],
    *,
    alert_below_pct: float = DEFAULT_ALERT_BELOW_PCT,
) -> AdoptionFunnel:
    """Compute adoption funnel metrics and bottleneck alerts for ``entries``.

    Raises ``ValueError`` for a missing, negative or duplicate ``subnet_uid``,
    a non-boolean stage flag, or an ``alert_below_pct`` outside 0..100, and
    ``TypeError`` for entries that are not mappings.
    """
    if isinstance(alert_below_pct, bool) or not isinstance(alert_below_pct, (int, float)):
        raise ValueError("alert_below_pct must be a number")
    if not 0 <= alert_below_pct <= 100:
        raise ValueError("alert_below_pct must be between 0 and 100")
    counts = [0] * len(STAGES)
    seen: set[int] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("entries must be mappings")
        subnet_uid = entry.get("subnet_uid")
        if isinstance(subnet_uid, bool) or not isinstance(subnet_uid, int) or subnet_uid < 0:
            raise ValueError("subnet_uid must be a non-negative integer")
        if subnet_uid in seen:
            raise ValueError(f"duplicate subnet_uid {subnet_uid}")
        seen.add(subnet_uid)
        for index in range(_reached_stage_index(entry) + 1):
            counts[index] += 1

    listed = counts[0]
    stages = []
    alerts = []
    for index, stage in enumerate(STAGES):
        previous = counts[index - 1] if index else listed
        conversion = _pct(counts[index], previous)
        is_bottleneck = index > 0 and previous > 0 and conversion < alert_below_pct
        if is_bottleneck:
            alerts.append(
                f"Bottleneck at {stage}: {counts[index]}/{previous} subnets "
                f"({conversion:.1f}%) advanced from {STAGES[index - 1]}, "
                f"below the {float(alert_below_pct):.1f}% threshold."
            )
        stages.append(
            FunnelStageMetrics(
                stage=stage,
                count=counts[index],
                conversion_from_previous_pct=conversion,
                conversion_from_listed_pct=_pct(counts[index], listed),
                is_bottleneck=is_bottleneck,
            )
        )
    return AdoptionFunnel(tuple(stages), tuple(alerts))
