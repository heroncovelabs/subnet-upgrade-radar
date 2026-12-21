"""Hysteresis flap dampener for ops alerts driven by periodic health sweeps (stdlib only).

A raw health check that flips between healthy and unhealthy on every sweep
would page and resolve on every sweep. The dampener adds hysteresis:

* while the alert is quiet, it pages only after ``page_after`` consecutive
  unhealthy sweeps;
* while the alert is firing, it auto-resolves only after ``resolve_after``
  consecutive healthy sweeps.

Any sweep of the opposite health resets the pending streak. :func:`step`
advances one sweep and :func:`replay` folds a whole sweep history; both are
pure functions of their inputs, so the same history always yields the same
decisions. Error messages name the offending field but never echo its value.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

__all__ = [
    "AlertState",
    "DampenerConfig",
    "SweepDecision",
    "replay",
    "step",
]

Action = Literal["page", "resolve"]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class DampenerConfig:
    """Thresholds: ``page_after`` unhealthy (N) and ``resolve_after`` healthy (M) sweeps."""

    page_after: int
    resolve_after: int

    def __post_init__(self) -> None:
        _positive_int(self.page_after, "page_after")
        _positive_int(self.resolve_after, "resolve_after")


@dataclass(frozen=True)
class AlertState:
    """Alert status plus the length of the current pending streak toward a transition."""

    firing: bool = False
    streak: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.firing, bool):
            raise ValueError("firing must be a bool")
        _non_negative_int(self.streak, "streak")


@dataclass(frozen=True)
class SweepDecision:
    """Outcome of one sweep: the state after it and the action it triggered, if any."""

    sweep: int
    healthy: bool
    state: AlertState
    action: Action | None


def step(state: AlertState, healthy: bool, config: DampenerConfig) -> tuple[AlertState, Action | None]:
    """Advance ``state`` by one sweep and return ``(new_state, action)``.

    ``action`` is ``"page"`` when the alert starts firing, ``"resolve"`` when it
    auto-resolves, and ``None`` otherwise. Raises ``ValueError`` on bad input.
    """
    if not isinstance(state, AlertState):
        raise ValueError("state must be an AlertState")
    if not isinstance(config, DampenerConfig):
        raise ValueError("config must be a DampenerConfig")
    if not isinstance(healthy, bool):
        raise ValueError("healthy must be a bool")

    if state.firing:
        if not healthy:
            return AlertState(firing=True, streak=0), None
        streak = state.streak + 1
        if streak >= config.resolve_after:
            return AlertState(firing=False, streak=0), "resolve"
        return AlertState(firing=True, streak=streak), None

    if healthy:
        return AlertState(firing=False, streak=0), None
    streak = state.streak + 1
    if streak >= config.page_after:
        return AlertState(firing=True, streak=0), "page"
    return AlertState(firing=False, streak=streak), None


def replay(
    sweeps: Iterable[bool],
    config: DampenerConfig,
    initial: AlertState | None = None,
) -> list[SweepDecision]:
    """Fold ``sweeps`` (``True`` = healthy) through :func:`step`, one decision per sweep.

    Starts from ``initial`` or a quiet alert. Raises ``ValueError`` if
    ``sweeps`` is not an iterable of bools or any other input is invalid.
    """
    if isinstance(sweeps, (str, bytes)) or not isinstance(sweeps, Iterable):
        raise ValueError("sweeps must be an iterable of bools")
    state = AlertState() if initial is None else initial
    decisions: list[SweepDecision] = []
    for index, healthy in enumerate(sweeps):
        if not isinstance(healthy, bool):
            raise ValueError(f"sweeps[{index}] must be a bool")
        state, action = step(state, healthy, config)
        decisions.append(SweepDecision(sweep=index, healthy=healthy, state=state, action=action))
    return decisions
