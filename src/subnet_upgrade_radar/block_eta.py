"""Deterministic block-height to UTC ETA estimation (stdlib only).

Given the current and target block heights, estimate when the target block
will be reached, with symmetric jitter bounds around the estimate.

When the target is already in the past (current >= target), the returned
``target_utc`` is the estimated moment the target block was reached, and
``past_target`` is True. ``remaining_blocks`` and ``remaining_seconds`` are
then 0.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _to_utc(now_utc: object) -> datetime:
    if not isinstance(now_utc, datetime):
        raise TypeError("now_utc must be a datetime")
    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    return now_utc.astimezone(timezone.utc)


def estimate_block_eta(
    current_block: int,
    target_block: int,
    *,
    now_utc: datetime,
    block_time_s: float = 12.0,
    jitter_pct: float = 0.05,
) -> dict:
    """Estimate the UTC time at which ``target_block`` is reached.

    Returns a dict with keys:
      - ``target_utc``: ISO-8601 UTC estimate of the target block time.
      - ``low_utc`` / ``high_utc``: bounds under +/- ``jitter_pct`` block-time drift.
      - ``remaining_blocks``: blocks left (0 if already past target).
      - ``remaining_seconds``: seconds left (0.0 if already past target).
      - ``past_target``: True if current_block >= target_block.
      - ``overdue_blocks``: blocks since target (0 if not past target).
      - ``overdue_seconds``: seconds since target estimate (0.0 if not past).
    """
    current = _check_int("current_block", current_block)
    target = _check_int("target_block", target_block)
    now = _to_utc(now_utc)

    if isinstance(block_time_s, bool) or not isinstance(block_time_s, (int, float)):
        raise TypeError("block_time_s must be a number")
    if not block_time_s > 0:
        raise ValueError("block_time_s must be > 0")
    if isinstance(jitter_pct, bool) or not isinstance(jitter_pct, (int, float)):
        raise TypeError("jitter_pct must be a number")
    if not 0 <= jitter_pct < 1:
        raise ValueError("jitter_pct must be in [0, 1)")

    block_time = float(block_time_s)
    jitter = float(jitter_pct)

    if target > current:
        past_target = False
        remaining_blocks = target - current
        remaining_seconds = remaining_blocks * block_time
        overdue_blocks = 0
        overdue_seconds = 0.0
        center = now + timedelta(seconds=remaining_seconds)
        low = now + timedelta(seconds=remaining_seconds * (1 - jitter))
        high = now + timedelta(seconds=remaining_seconds * (1 + jitter))
    else:
        past_target = True
        remaining_blocks = 0
        remaining_seconds = 0.0
        overdue_blocks = current - target
        overdue_seconds = overdue_blocks * block_time
        center = now - timedelta(seconds=overdue_seconds)
        # Reached-time bounds: the earlier bound assumes slower drift (more overdue).
        low = now - timedelta(seconds=overdue_seconds * (1 + jitter))
        high = now - timedelta(seconds=overdue_seconds * (1 - jitter))

    return {
        "target_utc": center.isoformat(),
        "low_utc": low.isoformat(),
        "high_utc": high.isoformat(),
        "remaining_blocks": remaining_blocks,
        "remaining_seconds": remaining_seconds,
        "past_target": past_target,
        "overdue_blocks": overdue_blocks,
        "overdue_seconds": overdue_seconds,
    }


__all__ = ["estimate_block_eta"]
