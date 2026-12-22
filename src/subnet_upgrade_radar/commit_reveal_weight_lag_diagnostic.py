"""Diagnose how long commit-reveal weights take to be revealed per subnet epoch.

Pure stdlib; no network I/O. Findings are deterministic: sorted by descending
lag, then ascending netuid and epoch, regardless of input order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "WeightTick",
    "LagFinding",
    "diagnose_lag",
    "STATUS_OK",
    "STATUS_WARN",
    "STATUS_STALE",
]

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_STALE = "stale"


@dataclass(frozen=True)
class WeightTick:
    netuid: int
    epoch: int
    commit_block: int
    reveal_block: int
    tempo: int


@dataclass(frozen=True)
class LagFinding:
    netuid: int
    epoch: int
    lag_blocks: int
    lag_epochs: float
    status: str


def _validate(tick: WeightTick) -> None:
    label = f"netuid {tick.netuid} epoch {tick.epoch}"
    if tick.commit_block < 0 or tick.reveal_block < 0:
        raise ValueError(f"{label}: blocks must be non-negative")
    if tick.tempo <= 0:
        raise ValueError(f"{label}: tempo must be positive")
    if tick.reveal_block < tick.commit_block:
        raise ValueError(f"{label}: reveal_block precedes commit_block")


def _classify(lag_blocks: int, tempo: int) -> str:
    if lag_blocks <= 1:
        return STATUS_OK
    if lag_blocks <= 2 * tempo:
        return STATUS_WARN
    return STATUS_STALE


def diagnose_lag(ticks: Iterable[WeightTick]) -> list[LagFinding]:
    """Return one finding per tick with its commit-to-reveal lag and status.

    ``lag_blocks`` is ``reveal_block - commit_block`` and ``lag_epochs`` is
    that lag divided by ``tempo``, rounded to 2 decimals. A lag of at most 1
    block is ``ok``, up to ``2 * tempo`` blocks is ``warn`` and anything
    longer is ``stale``.

    Raises ``ValueError`` for a negative block, a non-positive tempo or a
    reveal before its commit.
    """
    findings = []
    for tick in ticks:
        _validate(tick)
        lag_blocks = tick.reveal_block - tick.commit_block
        findings.append(
            LagFinding(
                netuid=tick.netuid,
                epoch=tick.epoch,
                lag_blocks=lag_blocks,
                lag_epochs=round(lag_blocks / tick.tempo, 2),
                status=_classify(lag_blocks, tick.tempo),
            )
        )
    findings.sort(key=lambda f: (-f.lag_blocks, f.netuid, f.epoch))
    return findings
