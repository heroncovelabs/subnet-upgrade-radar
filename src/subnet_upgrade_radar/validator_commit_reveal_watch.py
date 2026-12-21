"""Commit-reveal weight-set watcher for subtensor validators (stdlib only).

The watcher replays an offline log of :class:`WeightEvent` records (weight
``commit`` and ``reveal`` extrinsics per validator hotkey) up to
``current_block`` and reports three things:

* **pending_reward_commit windows** -- every accepted commit with the block
  range in which subtensor accepts its reveal (epoch
  ``commit_epoch + reveal_period_epochs``) and its status at
  ``current_block``: ``pending`` (window not open yet), ``revealable``
  (window open), ``expired`` (window closed without a reveal) or
  ``revealed``;
* **rate-limit cooldowns** -- a commit is accepted only when at least
  ``weights_rate_limit`` blocks passed since the hotkey's last accepted
  commit; rejected commits are counted and the remaining cooldown is
  reported;
* **post-outage consensus restoration** -- an outage is a run of at least
  ``outage_epochs`` whole epochs without a successful reveal.  After an
  outage a hotkey is ``restoring`` until it has revealed in
  ``restore_epochs`` distinct epochs, then ``restored``.  A hotkey that never
  had an outage is ``healthy``; one that never revealed is
  ``never_revealed``.

Epoch arithmetic is delegated to :mod:`subnet_upgrade_radar.commit_reveal_calc`.
Events are processed in block order (input order breaks ties), so the report
is fully deterministic.  The result is read-only informational analytics;
nothing is submitted to the chain.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .commit_reveal_calc import (
    DEFAULT_TEMPO,
    U16_MAX,
    U64_MAX,
    compute_epoch_window,
    next_commit_and_reveal_blocks,
)

__all__ = [
    "ACTIONS",
    "SIGNATURE",
    "ConsensusRestoration",
    "PendingRewardCommit",
    "RateLimitCooldown",
    "RejectedReveal",
    "WatchConfig",
    "WatchReport",
    "WeightEvent",
    "render_watch_summary",
    "watch_commit_reveal",
]

ACTIONS = ("commit", "reveal")
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class WatchConfig:
    """Subnet hyperparameters and watcher thresholds."""

    netuid: int
    tempo: int = DEFAULT_TEMPO
    reveal_period_epochs: int = 1
    weights_rate_limit: int = 100
    outage_epochs: int = 2
    restore_epochs: int = 2


@dataclass(frozen=True)
class WeightEvent:
    """A weight ``commit`` or ``reveal`` extrinsic observed for ``hotkey``."""

    hotkey: str
    block: int
    action: str
    commit_hash: str


@dataclass(frozen=True)
class PendingRewardCommit:
    """An accepted commit and its reveal window (block bounds inclusive)."""

    hotkey: str
    commit_hash: str
    commit_block: int
    reveal_start_block: int
    reveal_end_block: int
    status: str
    reveal_block: int | None = None


@dataclass(frozen=True)
class RateLimitCooldown:
    """Commit rate-limit state of one hotkey at ``current_block``."""

    hotkey: str
    last_commit_block: int
    next_allowed_block: int
    blocks_remaining: int
    rate_limited_commits: int


@dataclass(frozen=True)
class RejectedReveal:
    """A reveal subtensor would reject: ``unknown_commit``, ``too_early`` or ``expired``."""

    hotkey: str
    block: int
    commit_hash: str
    reason: str


@dataclass(frozen=True)
class ConsensusRestoration:
    """Consensus participation state of one hotkey at ``current_block``."""

    hotkey: str
    state: str
    last_reveal_block: int | None
    outage_count: int
    reveals_since_outage: int
    restored_at_block: int | None


@dataclass(frozen=True)
class WatchReport:
    """Everything the watcher derived from the event log."""

    current_block: int
    current_epoch: int
    pending_commits: tuple[PendingRewardCommit, ...]
    cooldowns: tuple[RateLimitCooldown, ...]
    rejected_reveals: tuple[RejectedReveal, ...]
    restorations: tuple[ConsensusRestoration, ...]


def _require_int(name: str, value: object, minimum: int, maximum: int = U64_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_config(config: object) -> WatchConfig:
    if not isinstance(config, WatchConfig):
        raise TypeError(f"config must be a WatchConfig, got {type(config).__name__}")
    _require_int("netuid", config.netuid, 0, U16_MAX)
    _require_int("tempo", config.tempo, 1, U16_MAX)
    _require_int("reveal_period_epochs", config.reveal_period_epochs, 1)
    _require_int("weights_rate_limit", config.weights_rate_limit, 0)
    _require_int("outage_epochs", config.outage_epochs, 1)
    _require_int("restore_epochs", config.restore_epochs, 1)
    return config


def _validate_events(events: object, current_block: int) -> list[WeightEvent]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of WeightEvent")
    checked: list[WeightEvent] = []
    for index, event in enumerate(events):
        if not isinstance(event, WeightEvent):
            raise TypeError(f"events[{index}] must be a WeightEvent, got {type(event).__name__}")
        _require_text(f"events[{index}].hotkey", event.hotkey)
        _require_int(f"events[{index}].block", event.block, 0, current_block)
        if event.action not in ACTIONS:
            raise ValueError(f"events[{index}].action must be one of {ACTIONS}, got {event.action!r}")
        _require_text(f"events[{index}].commit_hash", event.commit_hash)
        checked.append(event)
    # sorted() is stable, so input order breaks ties within a block.
    return sorted(checked, key=lambda event: event.block)


def _epoch_of(block: int, config: WatchConfig) -> int:
    return compute_epoch_window(block, config.netuid, config.tempo).epoch_index


def _reveal_window(commit_block: int, config: WatchConfig) -> tuple[int, int]:
    _, start = next_commit_and_reveal_blocks(
        commit_block, config.netuid, config.tempo, config.reveal_period_epochs
    )
    return start, compute_epoch_window(start, config.netuid, config.tempo).end_block


def _commit_status(commit: PendingRewardCommit, current_block: int) -> str:
    if commit.reveal_block is not None:
        return "revealed"
    if current_block < commit.reveal_start_block:
        return "pending"
    if current_block <= commit.reveal_end_block:
        return "revealable"
    return "expired"


def _restoration(
    hotkey: str, reveal_blocks: list[int], current_epoch: int, config: WatchConfig
) -> ConsensusRestoration:
    if not reveal_blocks:
        return ConsensusRestoration(hotkey, "never_revealed", None, 0, 0, None)
    # First successful reveal block of every distinct epoch, in epoch order.
    first_block_by_epoch: dict[int, int] = {}
    for block in reveal_blocks:
        first_block_by_epoch.setdefault(_epoch_of(block, config), block)
    epochs = sorted(first_block_by_epoch)
    outage_count = 0
    segment_start = 0
    for position in range(1, len(epochs)):
        if epochs[position] - epochs[position - 1] - 1 >= config.outage_epochs:
            outage_count += 1
            segment_start = position
    last_reveal_block = max(reveal_blocks)
    if current_epoch - epochs[-1] - 1 >= config.outage_epochs:
        return ConsensusRestoration(hotkey, "outage", last_reveal_block, outage_count + 1, 0, None)
    reveals_since_outage = len(epochs) - segment_start
    if outage_count == 0:
        return ConsensusRestoration(hotkey, "healthy", last_reveal_block, 0, reveals_since_outage, None)
    if reveals_since_outage < config.restore_epochs:
        return ConsensusRestoration(
            hotkey, "restoring", last_reveal_block, outage_count, reveals_since_outage, None
        )
    restored_epoch = epochs[segment_start + config.restore_epochs - 1]
    return ConsensusRestoration(
        hotkey,
        "restored",
        last_reveal_block,
        outage_count,
        reveals_since_outage,
        first_block_by_epoch[restored_epoch],
    )


def watch_commit_reveal(
    events: Iterable[WeightEvent], current_block: int, config: WatchConfig
) -> WatchReport:
    """Replay ``events`` up to ``current_block`` and build a :class:`WatchReport`.

    Raises:
        TypeError: if ``config``, ``current_block`` or any event field has the wrong type.
        ValueError: if a value is out of range, an event lies after
            ``current_block``, an action is unknown, or a hotkey commits a hash
            it already has an accepted commit for.
    """
    checked_config = _validate_config(config)
    block_now = _require_int("current_block", current_block, 0)
    ordered = _validate_events(events, block_now)

    commits: dict[tuple[str, str], PendingRewardCommit] = {}
    last_commit: dict[str, int] = {}
    rate_limited: dict[str, int] = {}
    reveal_blocks: dict[str, list[int]] = {}
    rejected: list[RejectedReveal] = []

    for event in ordered:
        reveal_blocks.setdefault(event.hotkey, [])
        key = (event.hotkey, event.commit_hash)
        if event.action == "commit":
            previous = last_commit.get(event.hotkey)
            if previous is not None and event.block - previous < checked_config.weights_rate_limit:
                rate_limited[event.hotkey] = rate_limited.get(event.hotkey, 0) + 1
                continue
            if key in commits:
                raise ValueError(
                    f"hotkey {event.hotkey!r} committed hash {event.commit_hash!r} twice"
                )
            start, end = _reveal_window(event.block, checked_config)
            commits[key] = PendingRewardCommit(
                event.hotkey, event.commit_hash, event.block, start, end, "pending"
            )
            last_commit[event.hotkey] = event.block
            continue
        commit = commits.get(key)
        if commit is None or commit.reveal_block is not None:
            reason = "unknown_commit"
        elif event.block < commit.reveal_start_block:
            reason = "too_early"
        elif event.block > commit.reveal_end_block:
            reason = "expired"
        else:
            commits[key] = PendingRewardCommit(
                commit.hotkey,
                commit.commit_hash,
                commit.commit_block,
                commit.reveal_start_block,
                commit.reveal_end_block,
                "revealed",
                event.block,
            )
            reveal_blocks[event.hotkey].append(event.block)
            continue
        rejected.append(RejectedReveal(event.hotkey, event.block, event.commit_hash, reason))

    pending = tuple(
        PendingRewardCommit(
            commit.hotkey,
            commit.commit_hash,
            commit.commit_block,
            commit.reveal_start_block,
            commit.reveal_end_block,
            _commit_status(commit, block_now),
            commit.reveal_block,
        )
        for commit in sorted(commits.values(), key=lambda c: (c.hotkey, c.commit_block, c.commit_hash))
    )
    cooldowns = tuple(
        RateLimitCooldown(
            hotkey,
            last_commit[hotkey],
            last_commit[hotkey] + checked_config.weights_rate_limit,
            max(0, last_commit[hotkey] + checked_config.weights_rate_limit - block_now),
            rate_limited.get(hotkey, 0),
        )
        for hotkey in sorted(last_commit)
    )
    current_epoch = _epoch_of(block_now, checked_config)
    restorations = tuple(
        _restoration(hotkey, reveal_blocks[hotkey], current_epoch, checked_config)
        for hotkey in sorted(reveal_blocks)
    )
    return WatchReport(block_now, current_epoch, pending, cooldowns, tuple(rejected), restorations)


def render_watch_summary(report: WatchReport) -> str:
    """Render ``report`` as plain text for public repo status pages, signed by :data:`SIGNATURE`."""
    if not isinstance(report, WatchReport):
        raise TypeError(f"report must be a WatchReport, got {type(report).__name__}")
    status_counts = {status: 0 for status in ("pending", "revealable", "expired", "revealed")}
    for commit in report.pending_commits:
        status_counts[commit.status] += 1
    cooling = sum(1 for cooldown in report.cooldowns if cooldown.blocks_remaining > 0)
    lines = [
        f"Commit-reveal watch at block {report.current_block} (epoch {report.current_epoch})",
        "Pending reward commits: "
        + ", ".join(f"{count} {status}" for status, count in status_counts.items()),
        f"Hotkeys in rate-limit cooldown: {cooling}",
        f"Rejected reveals: {len(report.rejected_reveals)}",
    ]
    lines.extend(f"- {entry.hotkey}: {entry.state}" for entry in report.restorations)
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines)
