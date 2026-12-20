"""Compare validator uptime across subnets (stdlib only).

Each record is a mapping describing one validator's uptime on one subnet::

    {"netuid": 1, "hotkey": "5F...", "uptime": 0.98}

``netuid`` is a non-negative ``int``, ``hotkey`` a non-empty ``str`` and
``uptime`` a finite fraction in ``[0, 1]`` (``bool`` is rejected).
:func:`compareCrossSubnetUptime` groups the records by netuid and reports, per
subnet, the validator count, the mean / median / minimum / maximum uptime and
``delta_from_network`` -- the subnet mean minus the network-wide mean over
every record.  Metrics are rounded to :data:`UPTIME_DECIMALS` places so equal
inputs always produce equal reports, whatever order the records arrive in.

Subnets are ranked best first: higher mean, then higher median, then higher
minimum, then lower netuid.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "UPTIME_DECIMALS",
    "UptimeComparison",
    "compareCrossSubnetUptime",
    "compare_cross_subnet_uptime",
]

#: Decimal places kept on every reported uptime metric.
UPTIME_DECIMALS = 6


@dataclass(frozen=True)
class UptimeComparison:
    """Uptime summary for one subnet, positioned against the other subnets.

    Attributes:
        rank: 1-based position, best uptime first.
        netuid: Subnet the summary belongs to.
        validator_count: Number of validator records on the subnet.
        mean_uptime: Average validator uptime.
        median_uptime: Median validator uptime.
        min_uptime: Lowest validator uptime.
        max_uptime: Highest validator uptime.
        delta_from_network: ``mean_uptime`` minus the network-wide mean.
    """

    rank: int
    netuid: int
    validator_count: int
    mean_uptime: float
    median_uptime: float
    min_uptime: float
    max_uptime: float
    delta_from_network: float


def _round(value: float) -> float:
    # Adding 0.0 folds a rounded -0.0 into 0.0.
    return round(value, UPTIME_DECIMALS) + 0.0


def _parse(record: Any) -> tuple[int, str, float]:
    if not isinstance(record, Mapping):
        raise TypeError("records must be mappings")
    for key in ("netuid", "hotkey", "uptime"):
        if key not in record:
            raise ValueError(f"record is missing {key!r}")
    netuid, hotkey, uptime = record["netuid"], record["hotkey"], record["uptime"]
    if isinstance(netuid, bool) or not isinstance(netuid, int) or netuid < 0:
        raise ValueError("netuid must be a non-negative integer")
    if not isinstance(hotkey, str) or not hotkey.strip():
        raise ValueError(f"subnet {netuid} has an invalid hotkey")
    if isinstance(uptime, bool) or not isinstance(uptime, (int, float)):
        raise TypeError(f"validator {hotkey} uptime must be a number")
    if not math.isfinite(uptime) or not 0 <= uptime <= 1:
        raise ValueError(f"validator {hotkey} uptime must be within [0, 1]")
    return netuid, hotkey.strip(), float(uptime)


def compareCrossSubnetUptime(records: Iterable[Mapping[str, Any]]) -> list[UptimeComparison]:
    """Summarize validator uptime per subnet and rank the subnets best first.

    Returns an empty list when there are no records. Raises ``TypeError`` or
    ``ValueError`` on a malformed record or a duplicate ``(netuid, hotkey)``.
    """
    by_subnet: dict[int, dict[str, float]] = {}
    for record in records:
        netuid, hotkey, uptime = _parse(record)
        validators = by_subnet.setdefault(netuid, {})
        if hotkey in validators:
            raise ValueError(f"duplicate validator {hotkey} on subnet {netuid}")
        validators[hotkey] = uptime

    all_uptimes = [u for validators in by_subnet.values() for u in validators.values()]
    if not all_uptimes:
        return []
    network_mean = math.fsum(all_uptimes) / len(all_uptimes)

    summaries = []
    for netuid, validators in by_subnet.items():
        uptimes = sorted(validators.values())
        mean = math.fsum(uptimes) / len(uptimes)
        summaries.append(
            UptimeComparison(
                rank=0,
                netuid=netuid,
                validator_count=len(uptimes),
                mean_uptime=_round(mean),
                median_uptime=_round(statistics.median(uptimes)),
                min_uptime=_round(uptimes[0]),
                max_uptime=_round(uptimes[-1]),
                delta_from_network=_round(mean - network_mean),
            )
        )
    summaries.sort(key=lambda s: (-s.mean_uptime, -s.median_uptime, -s.min_uptime, s.netuid))
    return [replace(s, rank=position) for position, s in enumerate(summaries, start=1)]


compare_cross_subnet_uptime = compareCrossSubnetUptime
