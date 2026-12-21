"""Deterministic SN76 reward-observation block-gap detection (stdlib only).

A reward-observation store records the chain blocks at which SN76 reward
snapshots were captured. When the store suffers an outage, whole epoch
windows go unobserved. This module maps observed blocks onto epoch windows,
reports every run of consecutive missed windows as a gap, and verifies that
the store caught up afterwards: a gap counts as recovered only when it is
followed by at least ``min_catchup_windows`` consecutive observed windows.

Epoch ``e`` covers blocks ``epoch_offset + e * tempo`` through
``epoch_offset + (e + 1) * tempo - 1``. Windows that only partially overlap
the audited ``[start_block, end_block]`` range are still audited in full.
Observations outside the audited windows are ignored and counted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_SN76_TEMPO",
    "STATUS_OK",
    "STATUS_RECOVERED",
    "STATUS_UNRECOVERED",
    "EpochGap",
    "GapReport",
    "check_reward_observation_gaps",
    "format_gap_report",
]

DEFAULT_SN76_TEMPO = 360

STATUS_OK = "ok"
STATUS_RECOVERED = "gaps_recovered"
STATUS_UNRECOVERED = "unrecovered"

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EpochGap:
    """A run of consecutive epoch windows with no reward observation."""

    first_epoch: int
    last_epoch: int
    first_block: int
    last_block: int
    catchup_windows: int
    recovered: bool

    @property
    def missed_windows(self) -> int:
        return self.last_epoch - self.first_epoch + 1


@dataclass(frozen=True)
class GapReport:
    """Result of auditing a reward-observation store over a block range."""

    tempo: int
    first_epoch: int
    last_epoch: int
    observed_epochs: tuple[int, ...]
    gaps: tuple[EpochGap, ...]
    ignored_observations: int

    @property
    def expected_windows(self) -> int:
        return self.last_epoch - self.first_epoch + 1

    @property
    def missed_windows(self) -> int:
        return sum(gap.missed_windows for gap in self.gaps)

    @property
    def continuity_ok(self) -> bool:
        return all(gap.recovered for gap in self.gaps)

    @property
    def status(self) -> str:
        if not self.gaps:
            return STATUS_OK
        return STATUS_RECOVERED if self.continuity_ok else STATUS_UNRECOVERED


def _check_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _observation_block(observation: object) -> int:
    if isinstance(observation, Mapping):
        if "block" not in observation:
            raise ValueError("observation mapping must contain a 'block' key")
        observation = observation["block"]
    return _check_int("observation block", observation, minimum=0)


def _observed_blocks(observations: object) -> list[int]:
    if isinstance(observations, (str, bytes, bytearray, Mapping)) or not isinstance(
        observations, Iterable
    ):
        raise TypeError("observations must be an iterable of blocks or block records")
    return [_observation_block(item) for item in observations]


def check_reward_observation_gaps(
    observations: Iterable[int | Mapping[str, object]],
    *,
    start_block: int,
    end_block: int,
    tempo: int = DEFAULT_SN76_TEMPO,
    epoch_offset: int = 0,
    min_catchup_windows: int = 2,
) -> GapReport:
    """Find missed epoch windows and verify catch-up after each outage.

    Args:
        observations: Observed block numbers, or mappings with a ``block`` key.
            Duplicates and several observations per window are allowed.
        start_block: First block of the audited range (>= ``epoch_offset``).
        end_block: Last block of the audited range (>= ``start_block``).
        tempo: Blocks per epoch window (> 0).
        epoch_offset: Block at which epoch 0 starts (>= 0).
        min_catchup_windows: Consecutive observed windows required after a
            gap for the store to count as caught up (>= 1).

    Raises:
        TypeError: If an argument or observation has an unsupported type.
        ValueError: If a value is negative, out of order, or missing a block.
    """
    tempo = _check_int("tempo", tempo, minimum=1)
    epoch_offset = _check_int("epoch_offset", epoch_offset, minimum=0)
    start_block = _check_int("start_block", start_block, minimum=epoch_offset)
    end_block = _check_int("end_block", end_block, minimum=start_block)
    min_catchup_windows = _check_int(
        "min_catchup_windows", min_catchup_windows, minimum=1
    )
    blocks = _observed_blocks(observations)

    first_epoch = (start_block - epoch_offset) // tempo
    last_epoch = (end_block - epoch_offset) // tempo

    observed: set[int] = set()
    ignored = 0
    for block in blocks:
        epoch = (block - epoch_offset) // tempo
        if block < epoch_offset or not first_epoch <= epoch <= last_epoch:
            ignored += 1
        else:
            observed.add(epoch)

    missed_runs: list[tuple[int, int]] = []
    for epoch in range(first_epoch, last_epoch + 1):
        if epoch in observed:
            continue
        if missed_runs and missed_runs[-1][1] == epoch - 1:
            missed_runs[-1] = (missed_runs[-1][0], epoch)
        else:
            missed_runs.append((epoch, epoch))

    gaps: list[EpochGap] = []
    for run_first, run_last in missed_runs:
        catchup = 0
        epoch = run_last + 1
        while epoch <= last_epoch and epoch in observed:
            catchup += 1
            epoch += 1
        gaps.append(
            EpochGap(
                first_epoch=run_first,
                last_epoch=run_last,
                first_block=epoch_offset + run_first * tempo,
                last_block=epoch_offset + (run_last + 1) * tempo - 1,
                catchup_windows=catchup,
                recovered=catchup >= min_catchup_windows,
            )
        )

    return GapReport(
        tempo=tempo,
        first_epoch=first_epoch,
        last_epoch=last_epoch,
        observed_epochs=tuple(sorted(observed)),
        gaps=tuple(gaps),
        ignored_observations=ignored,
    )


def format_gap_report(report: GapReport) -> str:
    """Render a deterministic plain-text summary signed by the Ormas team."""
    if not isinstance(report, GapReport):
        raise TypeError("report must be a GapReport")
    lines = [
        f"SN76 reward-observation gap check: {report.status}",
        (
            f"Epochs {report.first_epoch}-{report.last_epoch} (tempo {report.tempo}): "
            f"{report.missed_windows} of {report.expected_windows} windows missed"
        ),
    ]
    for gap in report.gaps:
        outcome = "recovered" if gap.recovered else "not recovered"
        lines.append(
            f"- epochs {gap.first_epoch}-{gap.last_epoch} "
            f"(blocks {gap.first_block}-{gap.last_block}): "
            f"{gap.missed_windows} missed, {gap.catchup_windows} catch-up windows, "
            f"{outcome}"
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
