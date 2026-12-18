"""Parsing and validation of subnet upgrade watch configs (stdlib only).

Expected config shape::

    {
        "netuids": [1, 18],
        "lead_time_hours": [72, 24, 1],
        "channels": [
            {"name": "ops", "kind": "discord",
             "url": "https://discord.com/api/webhooks/..."},
            {"name": "pager", "kind": "generic",
             "url": "https://alerts.example.org/hook", "secret": "..."},
        ],
        "quiet_hours": {"start": "22:00", "end": "06:00"},  # UTC, optional
    }

Webhook URLs and signing secrets are credentials: validation messages refer to
them by path only and never echo their values.
"""
from __future__ import annotations

import re
from typing import Any, Mapping
from urllib.parse import urlsplit

NETUID_MAX = 65535  # netuids are u16 on-chain
LEAD_TIME_MAX_HOURS = 24 * 30
DEFAULT_LEAD_TIME_HOURS = (72, 24, 1)
MIN_SECRET_LENGTH = 16

TOP_LEVEL_KEYS = ("netuids", "lead_time_hours", "channels", "quiet_hours")
CHANNEL_KEYS = ("name", "kind", "url", "secret")
QUIET_HOURS_KEYS = ("start", "end")
# Allowed webhook hosts per channel kind; ``None`` means any HTTPS host.
CHANNEL_HOSTS: Mapping[str, tuple[str, ...] | None] = {
    "discord": ("discord.com", "discordapp.com"),
    "slack": ("hooks.slack.com",),
    "generic": None,
}

_CLOCK_RE = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strip(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def _as_list(value: Any) -> Any:
    return list(value) if isinstance(value, (list, tuple)) else value


def _parse_channel(raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        return raw
    channel = {key: _strip(value) for key, value in raw.items()}
    if isinstance(channel.get("kind"), str):
        channel["kind"] = channel["kind"].lower()
    return channel


def _parse_quiet_hours(raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        return raw
    return {key: _strip(value) for key, value in raw.items()}


def parse_watch_config(raw_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a normalized copy of ``raw_dict`` with defaults applied.

    Tuples become lists, string fields are stripped, channel kinds are
    lowercased and ``lead_time_hours`` defaults to ``DEFAULT_LEAD_TIME_HOURS``.
    Invalid values and unknown keys are kept as-is so that
    :func:`validate_watch_config` can report them. The input is not mutated.
    """
    if not isinstance(raw_dict, Mapping):
        raise TypeError("watch config must be a mapping")
    cfg = dict(raw_dict)
    cfg["netuids"] = _as_list(raw_dict.get("netuids", []))
    cfg["lead_time_hours"] = _as_list(
        raw_dict.get("lead_time_hours", list(DEFAULT_LEAD_TIME_HOURS))
    )
    channels = _as_list(raw_dict.get("channels", []))
    if isinstance(channels, list):
        channels = [_parse_channel(channel) for channel in channels]
    cfg["channels"] = channels
    cfg["quiet_hours"] = _parse_quiet_hours(raw_dict.get("quiet_hours"))
    return cfg


def _unknown_keys(mapping: Mapping[Any, Any], allowed: tuple[str, ...], path: str) -> list[str]:
    prefix = f"{path}." if path else ""
    return [
        f"{prefix}{key}: unknown field"
        for key in sorted(map(str, mapping))
        if key not in allowed
    ]


def _check_netuids(netuids: Any) -> list[str]:
    if not isinstance(netuids, list):
        return ["netuids: must be a list of integers"]
    if not netuids:
        return ["netuids: at least one netuid is required"]
    errors: list[str] = []
    seen: set[int] = set()
    for index, netuid in enumerate(netuids):
        path = f"netuids[{index}]"
        if not _is_int(netuid):
            errors.append(f"{path}: must be an integer")
        elif not 0 <= netuid <= NETUID_MAX:
            errors.append(f"{path}: {netuid} is outside the valid range 0..{NETUID_MAX}")
        elif netuid in seen:
            errors.append(f"{path}: duplicate netuid {netuid}")
        else:
            seen.add(netuid)
    return errors


def _check_lead_times(lead_times: Any) -> list[str]:
    if not isinstance(lead_times, list):
        return ["lead_time_hours: must be a list of numbers"]
    if not lead_times:
        return ["lead_time_hours: at least one threshold is required"]
    errors: list[str] = []
    seen: set[float] = set()
    for index, hours in enumerate(lead_times):
        path = f"lead_time_hours[{index}]"
        if not _is_number(hours) or hours != hours:  # rejects NaN
            errors.append(f"{path}: must be a number")
        elif not 0 < hours <= LEAD_TIME_MAX_HOURS:
            errors.append(f"{path}: {hours} is outside the valid range (0, {LEAD_TIME_MAX_HOURS}]")
        elif hours in seen:
            errors.append(f"{path}: duplicate threshold {hours}")
        else:
            seen.add(hours)
    return errors


def _check_channel_url(kind: Any, url: Any, path: str) -> list[str]:
    if not isinstance(url, str) or not url:
        return [f"{path}.url: must be a non-empty string"]
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError:
        return [f"{path}.url: is not a valid URL"]
    if parts.scheme != "https" or not parts.hostname:
        return [f"{path}.url: must be an https URL"]
    allowed = CHANNEL_HOSTS.get(kind) if isinstance(kind, str) else None
    if allowed is not None and parts.hostname.lower() not in allowed:
        return [f"{path}.url: host is not a {kind} webhook host"]
    return []


def _check_channel(channel: Any, path: str) -> list[str]:
    if not isinstance(channel, Mapping):
        return [f"{path}: must be a mapping"]
    errors = _unknown_keys(channel, CHANNEL_KEYS, path)
    name = channel.get("name")
    if not isinstance(name, str) or not name:
        errors.append(f"{path}.name: must be a non-empty string")
    kind = channel.get("kind")
    if kind not in CHANNEL_HOSTS:
        errors.append(f"{path}.kind: must be one of {', '.join(sorted(CHANNEL_HOSTS))}")
    errors += _check_channel_url(kind, channel.get("url"), path)
    if "secret" in channel:
        secret = channel["secret"]
        if kind != "generic":
            errors.append(f"{path}.secret: only generic channels support a signing secret")
        elif not isinstance(secret, str) or len(secret) < MIN_SECRET_LENGTH:
            errors.append(
                f"{path}.secret: must be a string of at least {MIN_SECRET_LENGTH} characters"
            )
    return errors


def _check_channels(channels: Any) -> list[str]:
    if not isinstance(channels, list):
        return ["channels: must be a list of channel mappings"]
    if not channels:
        return ["channels: at least one channel is required"]
    errors: list[str] = []
    seen: set[str] = set()
    for index, channel in enumerate(channels):
        path = f"channels[{index}]"
        errors += _check_channel(channel, path)
        name = channel.get("name") if isinstance(channel, Mapping) else None
        if isinstance(name, str) and name:
            if name in seen:
                errors.append(f"{path}.name: duplicate channel name {name!r}")
            seen.add(name)
    return errors


def _check_quiet_hours(quiet_hours: Any) -> list[str]:
    if quiet_hours is None:
        return []
    if not isinstance(quiet_hours, Mapping):
        return ["quiet_hours: must be a mapping with start and end"]
    errors = _unknown_keys(quiet_hours, QUIET_HOURS_KEYS, "quiet_hours")
    clocks: dict[str, str] = {}
    for key in QUIET_HOURS_KEYS:
        value = quiet_hours.get(key)
        if isinstance(value, str) and _CLOCK_RE.fullmatch(value):
            clocks[key] = value
        else:
            errors.append(f"quiet_hours.{key}: must be a 24-hour HH:MM string")
    if len(clocks) == 2 and clocks["start"] == clocks["end"]:
        errors.append("quiet_hours: start and end must differ")
    return errors


def validate_watch_config(cfg: Mapping[str, Any]) -> list[str]:
    """Return human-readable validation errors; an empty list means valid.

    Each error is ``"<path>: <problem>"``. Webhook URLs and secrets are never
    included in any message. Never raises for malformed input.
    """
    if not isinstance(cfg, Mapping):
        return ["config: must be a mapping"]
    return (
        _unknown_keys(cfg, TOP_LEVEL_KEYS, "")
        + _check_netuids(cfg.get("netuids"))
        + _check_lead_times(cfg.get("lead_time_hours"))
        + _check_channels(cfg.get("channels"))
        + _check_quiet_hours(cfg.get("quiet_hours"))
    )
