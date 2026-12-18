"""Deterministic webhook alert payloads for runtime upgrade events (stdlib only).

An upgrade event is a mapping with optional ``network`` (default ``finney``),
``from_spec_version``, ``to_spec_version`` and ``changes``. Each change is a
:class:`~subnet_upgrade_radar.diff.MetadataChange` or a mapping with the same
fields (``kind``, ``pallet``, ``item``, ``severity``, ``detail``).

:func:`build_upgrade_alert` renders the event as a JSON-serializable payload
for a generic, Slack or Discord webhook. Every payload carries an idempotency
digest derived only from the normalized event, so the same upgrade yields the
same digest whatever the channel or change order. This module never performs
network I/O; delivering the payload is left to the caller.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Iterable, Mapping

from .diff import MetadataChange

SCHEMA = "subnet_upgrade_radar.alert/v1"
DEFAULT_NETWORK = "finney"
CHANNELS = ("generic", "slack", "discord")
MAX_LISTED_CHANGES = 10

SEVERITY_BREAKING = "breaking"
SEVERITY_INFO = "info"

_DISCORD_COLORS = {SEVERITY_BREAKING: 0xE01E5A, SEVERITY_INFO: 0x2EB67D}
_DISCORD_TITLE_LIMIT = 256
_SLACK_HEADER_LIMIT = 150


def _text(value: Any) -> str:
    """Return ``value`` stripped if it is a string, else an empty string."""
    return value.strip() if isinstance(value, str) else ""


def _spec_version(value: Any) -> int | None:
    """Return ``value`` if it is a non-negative integer spec version, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _normalize_change(change: Any) -> dict[str, Any]:
    """Return the canonical dict form of one change."""
    if isinstance(change, MetadataChange):
        fields: Mapping[str, Any] = asdict(change)
    elif isinstance(change, Mapping):
        fields = change
    else:
        raise TypeError("each change must be a MetadataChange or a mapping")
    severity = _text(fields.get("severity")).lower()
    return {
        "kind": _text(fields.get("kind")),
        "pallet": _text(fields.get("pallet")),
        "item": _text(fields.get("item")) or None,
        "severity": SEVERITY_BREAKING if severity == SEVERITY_BREAKING else SEVERITY_INFO,
        "detail": _text(fields.get("detail")),
    }


def _change_sort_key(change: Mapping[str, Any]) -> tuple[str, ...]:
    return (change["pallet"], change["item"] or "", change["kind"], change["severity"], change["detail"])


def _normalize_event(event: Any) -> dict[str, Any]:
    """Extract the validated, canonically ordered fields of an upgrade event."""
    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping")
    raw_changes = event.get("changes")
    if raw_changes is None:
        raw_changes = ()
    if isinstance(raw_changes, (str, bytes, Mapping)) or not isinstance(raw_changes, Iterable):
        raise TypeError("event['changes'] must be a sequence of changes")
    unique = {json.dumps(change, sort_keys=True): change for change in map(_normalize_change, raw_changes)}
    return {
        "network": _text(event.get("network")) or DEFAULT_NETWORK,
        "from_spec_version": _spec_version(event.get("from_spec_version")),
        "to_spec_version": _spec_version(event.get("to_spec_version")),
        "changes": sorted(unique.values(), key=_change_sort_key),
    }


def _digest(normalized: Mapping[str, Any]) -> str:
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _title(normalized: Mapping[str, Any], severity: str) -> str:
    before, after = normalized["from_spec_version"], normalized["to_spec_version"]
    title = f"[{severity.upper()}] {normalized['network']} runtime upgrade"
    if before is not None or after is not None:
        title += f" spec {'?' if before is None else before} -> {'?' if after is None else after}"
    return title


def _summary(changes: list[dict[str, Any]]) -> str:
    if not changes:
        return "No metadata changes detected."
    breaking = sum(1 for change in changes if change["severity"] == SEVERITY_BREAKING)
    noun = "change" if len(changes) == 1 else "changes"
    return f"{len(changes)} metadata {noun} ({breaking} breaking)."


def _change_line(change: Mapping[str, Any]) -> str:
    target = change["pallet"] + (f".{change['item']}" if change["item"] else "")
    detail = change["detail"] or f"{change['kind'] or 'change'} {target}".strip()
    return f"- {change['severity']}: {detail}"


def _change_lines(changes: list[dict[str, Any]]) -> list[str]:
    lines = [_change_line(change) for change in changes[:MAX_LISTED_CHANGES]]
    if len(changes) > MAX_LISTED_CHANGES:
        lines.append(f"... and {len(changes) - MAX_LISTED_CHANGES} more")
    return lines


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _slack_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slack_payload(alert: Mapping[str, Any]) -> dict[str, Any]:
    body = "\n".join([alert["summary"], *_change_lines(alert["changes"])])
    return {
        "text": _slack_escape(f"{alert['title']}: {alert['summary']}"),
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": _truncate(alert["title"], _SLACK_HEADER_LIMIT)},
            },
            {"type": "section", "text": {"type": "mrkdwn", "text": _slack_escape(body)}},
            {"type": "context", "elements": [{"type": "mrkdwn", "text": f"digest {alert['digest']}"}]},
        ],
    }


def _discord_payload(alert: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "content": alert["title"],
        "embeds": [
            {
                "title": _truncate(alert["title"], _DISCORD_TITLE_LIMIT),
                "description": "\n".join([alert["summary"], *_change_lines(alert["changes"])]),
                "color": _DISCORD_COLORS[alert["severity"]],
                "footer": {"text": f"digest {alert['digest']}"},
            }
        ],
        # Never let event text ping @everyone, roles or users.
        "allowed_mentions": {"parse": []},
    }


def build_upgrade_alert(event: Mapping[str, Any], *, channel: str = "generic") -> dict[str, Any]:
    """Build a deterministic webhook payload for a runtime upgrade ``event``.

    ``channel`` selects the payload shape: ``generic`` returns the full alert
    record (``schema``, ``digest``, ``severity``, ``title``, ``summary``,
    ``network``, spec versions and normalized ``changes``); ``slack`` returns
    an incoming-webhook body with ``text`` and ``blocks``; ``discord`` returns
    an execute-webhook body with ``content``, one embed and mentions disabled.
    Slack and Discord payloads show the digest in their footer/context.

    Changes are deduplicated and sorted, change severities other than
    ``breaking`` count as ``info``, and invalid spec versions are dropped. The
    alert is ``breaking`` if any change is. Equal events give equal output.

    Raises:
        TypeError: if ``event`` or one of its changes has an unsupported type.
        ValueError: if ``channel`` is not one of :data:`CHANNELS`.
    """
    if channel not in CHANNELS:
        raise ValueError(f"unsupported channel {channel!r}; expected one of {', '.join(CHANNELS)}")
    normalized = _normalize_event(event)
    changes = normalized["changes"]
    has_breaking = any(change["severity"] == SEVERITY_BREAKING for change in changes)
    severity = SEVERITY_BREAKING if has_breaking else SEVERITY_INFO
    alert = {
        "schema": SCHEMA,
        "digest": _digest(normalized),
        "severity": severity,
        "title": _title(normalized, severity),
        "summary": _summary(changes),
        **normalized,
    }
    if channel == "slack":
        return _slack_payload(alert)
    if channel == "discord":
        return _discord_payload(alert)
    return alert


def deduplicate_alerts(
    events: Iterable[Mapping[str, Any]], *, seen_digests: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """Return generic alerts for ``events``, dropping already-seen upgrades.

    An event is dropped when its digest is in ``seen_digests`` (for example the
    digests delivered by a previous run) or matches an earlier event in
    ``events``. Survivors keep their input order. ``seen_digests`` is not
    modified; callers persist the ``digest`` of each returned alert instead.
    """
    seen = set(seen_digests or ())
    alerts: list[dict[str, Any]] = []
    for event in events:
        alert = build_upgrade_alert(event)
        if alert["digest"] in seen:
            continue
        seen.add(alert["digest"])
        alerts.append(alert)
    return alerts
