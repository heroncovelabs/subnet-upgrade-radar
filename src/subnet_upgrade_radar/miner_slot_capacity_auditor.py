"""Miner slot and runtime-profile coverage auditor (stdlib only).

Miners are injected as an iterable of mappings::

    {"hotkey": "5F...", "active": True, "slots": 4, "runtimes": ["python", "go"]}

``hotkey`` is a non-empty unique ``str``; ``active`` is an optional ``bool``
(default ``True``); ``slots`` is a non-negative ``int`` (``bool`` is
rejected); ``runtimes`` is a non-string iterable of runtime profile names.
Names are matched case-insensitively and a few common aliases are accepted
(``py``, ``nodejs``, ``node.js``, ``golang``); anything outside
:data:`RUNTIME_PROFILES` is rejected.

Only active miners with at least one slot serve a runtime.  A miner's slots
are counted towards every runtime it supports, so per-runtime capacities may
add up to more than ``total_slots``; ``dedicated_slots`` counts only slots of
miners that serve that single runtime.

A runtime is reported as under-served when any of these holds:

* ``miner_count < min_miners`` -- too few miners for redundancy;
* ``slot_capacity < min_slots`` -- too little total capacity;
* ``slot_capacity < demand`` -- an optional per-runtime slot demand is unmet.

:func:`audit_miner_slot_capacity` returns a :class:`SlotCapacityReport` whose
runtimes always appear in :data:`RUNTIME_PROFILES` order, so equal inputs give
equal reports regardless of miner order.  :func:`render_capacity_summary`
turns a report into a short Markdown summary for the public repo.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RATIO_DECIMALS",
    "RUNTIME_PROFILES",
    "RuntimeCoverage",
    "SlotCapacityReport",
    "audit_miner_slot_capacity",
    "render_capacity_summary",
]

RUNTIME_PROFILES: tuple[str, ...] = ("python", "node", "go", "rust")
"""Runtime profiles audited, in report order."""

RATIO_DECIMALS = 4
"""Decimal places kept on reported coverage ratios."""

_ALIASES: dict[str, str] = {
    "py": "python",
    "nodejs": "node",
    "node.js": "node",
    "golang": "go",
}

_SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class RuntimeCoverage:
    """Capacity serving one runtime profile and why it may be under-served."""

    runtime: str
    miner_count: int
    slot_capacity: int
    dedicated_slots: int
    demand: int
    coverage_ratio: float | None
    under_served: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SlotCapacityReport:
    """Deterministic runtime-profile coverage across active miners."""

    active_miner_count: int
    total_slots: int
    min_miners: int
    min_slots: int
    runtimes: tuple[RuntimeCoverage, ...]

    @property
    def under_served(self) -> tuple[str, ...]:
        """Names of under-served runtimes in :data:`RUNTIME_PROFILES` order."""
        return tuple(item.runtime for item in self.runtimes if item.under_served)


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


def _runtime(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"runtime profile must be a str, got {type(value).__name__}")
    name = value.strip().lower()
    name = _ALIASES.get(name, name)
    if name not in RUNTIME_PROFILES:
        raise ValueError(f"unknown runtime profile {value!r}; expected one of {RUNTIME_PROFILES}")
    return name


def _runtimes(value: Any, hotkey: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"runtimes for miner {hotkey!r} must be a non-string iterable")
    return frozenset(_runtime(item) for item in value)


def _demand(demand: Mapping[str, Any] | None) -> dict[str, int]:
    if demand is None:
        return {}
    if not isinstance(demand, Mapping):
        raise TypeError("demand must be a {runtime: slots} mapping")
    parsed: dict[str, int] = {}
    for raw_runtime, raw_slots in demand.items():
        runtime = _runtime(raw_runtime)
        if runtime in parsed:
            raise ValueError(f"duplicate demand for runtime profile {runtime!r}")
        parsed[runtime] = _count(raw_slots, f"demand for {runtime!r}")
    return parsed


@dataclass(frozen=True)
class _Miner:
    hotkey: str
    active: bool
    slots: int
    runtimes: frozenset[str]


def _miners(miners: Any) -> list[_Miner]:
    if isinstance(miners, (str, bytes, Mapping)) or not isinstance(miners, Iterable):
        raise TypeError("miners must be an iterable of miner mappings")
    parsed: list[_Miner] = []
    seen: set[str] = set()
    for record in miners:
        if not isinstance(record, Mapping):
            raise TypeError(f"each miner must be a mapping, got {type(record).__name__}")
        for key in ("hotkey", "slots", "runtimes"):
            if key not in record:
                raise ValueError(f"miner is missing {key!r}")
        hotkey = record["hotkey"]
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ValueError(f"miner hotkey must be a non-empty str, got {hotkey!r}")
        if hotkey in seen:
            raise ValueError(f"duplicate miner hotkey {hotkey!r}")
        seen.add(hotkey)
        active = record.get("active", True)
        if not isinstance(active, bool):
            raise TypeError(f"active flag for miner {hotkey!r} must be a bool")
        slots = _count(record["slots"], f"slots for miner {hotkey!r}")
        parsed.append(_Miner(hotkey, active, slots, _runtimes(record["runtimes"], hotkey)))
    return parsed


def audit_miner_slot_capacity(
    miners: Iterable[Mapping[str, Any]],
    *,
    min_miners: int = 2,
    min_slots: int = 4,
    demand: Mapping[str, int] | None = None,
) -> SlotCapacityReport:
    """Audit slot capacity per runtime profile and flag under-served runtimes.

    Raises ``TypeError`` for unsupported input shapes, non-mapping miners,
    non-bool ``active`` flags and non-string runtimes, and ``ValueError`` for
    missing fields, empty or duplicate hotkeys, unknown runtime profiles and
    negative or non-integer slot counts, thresholds or demands.
    """
    min_miners = _count(min_miners, "min_miners")
    min_slots = _count(min_slots, "min_slots")
    wanted = _demand(demand)
    serving = [miner for miner in _miners(miners) if miner.active and miner.slots > 0]

    coverage: list[RuntimeCoverage] = []
    for runtime in RUNTIME_PROFILES:
        supporting = [miner for miner in serving if runtime in miner.runtimes]
        capacity = sum(miner.slots for miner in supporting)
        dedicated = sum(miner.slots for miner in supporting if len(miner.runtimes) == 1)
        required = wanted.get(runtime, 0)
        reasons: list[str] = []
        if len(supporting) < min_miners:
            reasons.append(f"{len(supporting)} miner(s) serving, below minimum {min_miners}")
        if capacity < min_slots:
            reasons.append(f"{capacity} slot(s) available, below minimum {min_slots}")
        if capacity < required:
            reasons.append(f"{capacity} slot(s) available, below demand {required}")
        coverage.append(
            RuntimeCoverage(
                runtime=runtime,
                miner_count=len(supporting),
                slot_capacity=capacity,
                dedicated_slots=dedicated,
                demand=required,
                coverage_ratio=round(capacity / required, RATIO_DECIMALS) if required else None,
                under_served=bool(reasons),
                reasons=tuple(reasons),
            )
        )

    return SlotCapacityReport(
        active_miner_count=len(serving),
        total_slots=sum(miner.slots for miner in serving),
        min_miners=min_miners,
        min_slots=min_slots,
        runtimes=tuple(coverage),
    )


def render_capacity_summary(report: SlotCapacityReport) -> str:
    """Render ``report`` as a Markdown summary signed by the publishing team."""
    lines = [
        "## Miner runtime-profile coverage",
        "",
        f"Active miners: {report.active_miner_count}; total slots: {report.total_slots}.",
        "",
        "| Runtime | Miners | Slots | Dedicated | Demand | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in report.runtimes:
        status = "under-served" if item.under_served else "ok"
        lines.append(
            f"| {item.runtime} | {item.miner_count} | {item.slot_capacity} "
            f"| {item.dedicated_slots} | {item.demand} | {status} |"
        )
    lines.append("")
    if report.under_served:
        lines.append("Under-served runtimes:")
        for item in report.runtimes:
            if item.under_served:
                lines.append(f"- {item.runtime}: {'; '.join(item.reasons)}")
    else:
        lines.append("All runtime profiles meet coverage thresholds.")
    lines.extend(["", f"-- {_SIGNATURE}"])
    return "\n".join(lines) + "\n"
