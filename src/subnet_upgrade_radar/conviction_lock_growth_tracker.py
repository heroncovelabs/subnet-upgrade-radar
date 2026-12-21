"""Verify subnet owner conviction-lock mass grows monotonically (stdlib only).

An observation is a mapping with:

* ``netuid`` -- non-negative ``int`` subnet id;
* ``block`` -- non-negative ``int`` block number;
* ``lock_mass`` -- finite, non-negative number: owner conviction-lock mass;
* ``emission`` -- finite, non-negative number: total emission since the
  previous observation of the subnet (ignored for a subnet's first one);
* ``owner_share`` -- scheduled owner emission share, a number in ``[0, 1]``.

Observations may arrive in any order. Per subnet they are ordered by block;
duplicate blocks raise ``ValueError``. For every consecutive pair the
``growth`` is ``lock_mass - previous lock_mass`` and the ``expected_growth``
is ``emission * owner_share``. Statuses:

* ``"decrease"`` -- growth is negative (monotonicity broken);
* ``"shortfall"`` -- growth is below ``expected_growth`` by more than the
  relative ``tolerance`` (default 0.0);
* ``"ok"`` -- otherwise.

Results are sorted by ``netuid`` then ``block``. The tracker is a Graded
check; the output is for the public repo reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

STATUSES = ("ok", "shortfall", "decrease")


@dataclass(frozen=True)
class LockGrowthRecord:
    netuid: int
    block: int
    previous_block: int
    lock_mass: float
    previous_lock_mass: float
    growth: float
    expected_growth: float
    owner_share: float
    status: str


@dataclass(frozen=True)
class LockGrowthReport:
    records: tuple[LockGrowthRecord, ...]
    monotonic: bool
    compliant: bool
    counts: dict[str, int]


def _int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return v


def trackConvictionLockGrowth(
    observations: Iterable[Mapping[str, Any]], tolerance: float = 0.0
) -> LockGrowthReport:
    """Check lock-mass growth per subnet against the scheduled owner share."""
    tol = _num(tolerance, "tolerance")
    if tol > 1:
        raise ValueError("tolerance must be at most 1")
    by_subnet: dict[int, list[tuple[int, float, float, float]]] = {}
    for obs in observations:
        if not isinstance(obs, Mapping):
            raise ValueError("observation must be a mapping")
        for key in ("netuid", "block", "lock_mass", "emission", "owner_share"):
            if key not in obs:
                raise ValueError(f"observation missing {key}")
        netuid = _int(obs["netuid"], "netuid")
        block = _int(obs["block"], "block")
        mass = _num(obs["lock_mass"], "lock_mass")
        emission = _num(obs["emission"], "emission")
        share = _num(obs["owner_share"], "owner_share")
        if share > 1:
            raise ValueError("owner_share must be within [0, 1]")
        by_subnet.setdefault(netuid, []).append((block, mass, emission, share))

    records: list[LockGrowthRecord] = []
    for netuid in sorted(by_subnet):
        rows = sorted(by_subnet[netuid], key=lambda r: r[0])
        for i in range(1, len(rows)):
            if rows[i][0] == rows[i - 1][0]:
                raise ValueError(f"duplicate block {rows[i][0]} for netuid {netuid}")
        for prev, cur in zip(rows, rows[1:]):
            growth = cur[1] - prev[1]
            expected = cur[2] * cur[3]
            if growth < 0:
                status = "decrease"
            elif growth < expected * (1 - tol) and not math.isclose(
                growth, expected * (1 - tol), rel_tol=1e-12, abs_tol=1e-12
            ):
                status = "shortfall"
            else:
                status = "ok"
            records.append(
                LockGrowthRecord(netuid, cur[0], prev[0], cur[1], prev[1],
                                 growth, expected, cur[3], status)
            )
    counts = {s: sum(1 for r in records if r.status == s) for s in STATUSES}
    return LockGrowthReport(
        records=tuple(records),
        monotonic=counts["decrease"] == 0,
        compliant=counts["decrease"] == 0 and counts["shortfall"] == 0,
        counts=counts,
    )
