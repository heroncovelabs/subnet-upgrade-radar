"""Change-freeze checks for scheduled subnet upgrades (pure stdlib).

A freeze window is a mapping with ``start`` and ``end`` (aware datetimes or
ISO-8601 strings, UTC-compatible), an optional ``netuid`` (``None`` means the
window applies to every subnet) and an optional ``reason``. Intervals are
half-open: ``start <= t < end``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional


def _to_utc(value: Any, field: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid ISO-8601 timestamp {value!r}") from exc
    else:
        raise TypeError(f"{field}: expected datetime or ISO string, got {type(value).__name__}")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field}: timestamp must be timezone-aware")
    return dt.astimezone(timezone.utc)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return None if dt is None else dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_windows(freeze_windows: Iterable[Mapping[str, Any]]) -> list:
    normalized = []
    for index, window in enumerate(freeze_windows):
        if not isinstance(window, Mapping):
            raise TypeError(f"freeze_windows[{index}]: expected a mapping")
        if "start" not in window or "end" not in window:
            raise ValueError(f"freeze_windows[{index}]: 'start' and 'end' are required")
        start = _to_utc(window["start"], f"freeze_windows[{index}].start")
        end = _to_utc(window["end"], f"freeze_windows[{index}].end")
        if end <= start:
            raise ValueError(f"freeze_windows[{index}]: end must be after start")
        netuid = window.get("netuid")
        if netuid is not None and (isinstance(netuid, bool) or not isinstance(netuid, int)):
            raise TypeError(f"freeze_windows[{index}].netuid: must be an int or None")
        normalized.append({
            "start": start,
            "end": end,
            "netuid": netuid,
            "reason": str(window.get("reason", "")),
        })
    return normalized


def _applies(window: dict, netuid: Optional[int]) -> bool:
    return window["netuid"] is None or netuid is None or window["netuid"] == netuid


def _describe(window: dict) -> dict:
    return {
        "start": _iso(window["start"]),
        "end": _iso(window["end"]),
        "netuid": window["netuid"],
        "reason": window["reason"],
    }


def evaluate_upgrade_freeze(now_utc: Any, freeze_windows: Iterable[Mapping[str, Any]], *,
                            netuid: Optional[int] = None) -> dict:
    """Report whether ``now_utc`` falls inside an active change-freeze window.

    Windows with ``netuid`` set only apply to that subnet; windows with no
    netuid apply to all subnets. When ``netuid`` is None every window applies.
    """
    now = _to_utc(now_utc, "now_utc")
    windows = _normalize_windows(freeze_windows)
    active = [w for w in windows if _applies(w, netuid) and w["start"] <= now < w["end"]]
    active.sort(key=lambda w: (w["start"], w["end"]))
    return {
        "now_utc": _iso(now),
        "netuid": netuid,
        "frozen": bool(active),
        "upgrade_allowed": not active,
        "active_windows": [_describe(w) for w in active],
        "frozen_until": _iso(max((w["end"] for w in active), default=None)),
    }


def next_allowed_window(now_utc: Any, freeze_windows: Iterable[Mapping[str, Any]]) -> dict:
    """Return the earliest instant >= ``now_utc`` outside every freeze window.

    Overlapping or back-to-back windows are chained, so the result is the end
    of the whole contiguous freeze block that contains ``now_utc`` (or
    ``now_utc`` itself when no freeze is active). Applies to all subnets.
    """
    now = _to_utc(now_utc, "now_utc")
    windows = sorted(_normalize_windows(freeze_windows), key=lambda w: (w["start"], w["end"]))
    candidate = now
    blocking = []
    changed = True
    while changed:
        changed = False
        for w in windows:
            if w["start"] <= candidate < w["end"]:
                candidate = w["end"]
                if w not in blocking:
                    blocking.append(w)
                changed = True
    return {
        "now_utc": _iso(now),
        "frozen": candidate != now,
        "allowed_at": _iso(candidate),
        "wait_seconds": int((candidate - now).total_seconds()),
        "blocking_windows": [_describe(w) for w in blocking],
    }
