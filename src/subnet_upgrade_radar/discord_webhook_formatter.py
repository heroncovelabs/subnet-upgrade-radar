"""Safe, bounded Discord webhook payloads for breaking runtime upgrades (stdlib only).

An upgrade event is a mapping with optional ``network`` (default ``finney``),
``from_spec_version``, ``to_spec_version`` and ``changes``. Each change is a
:class:`~subnet_upgrade_radar.diff.MetadataChange` or a mapping with the same
fields. Only ``breaking`` changes are reported.

:func:`format_discord_webhook` renders the event either as a plain-text
``content`` message or as a single embed. Every payload is:

* **scrubbed** -- all text passes through
  :func:`~subnet_upgrade_radar.bundle_redactor.redact_support_payload`, and
  Discord webhook URLs are replaced, before anything is truncated;
* **mention-safe** -- ``@`` is followed by a zero-width space and
  ``allowed_mentions`` disables all pings;
* **bounded** -- every string respects Discord's documented limits and changes
  that do not fit are summarized as an "and N more" note.

Output is deterministic: changes are de-duplicated and sorted. This module
never performs network I/O; delivering the payload is left to the caller.
"""
from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, Iterable, Mapping

from .bundle_redactor import redact_support_payload
from .diff import MetadataChange

DEFAULT_NETWORK = "finney"
MODES = ("text", "embed")
DEFAULT_MAX_CHANGES = 10

CONTENT_LIMIT = 2000
EMBED_TITLE_LIMIT = 256
EMBED_DESCRIPTION_LIMIT = 4096
EMBED_FIELD_LIMIT = 25
EMBED_FIELD_NAME_LIMIT = 256
EMBED_FIELD_VALUE_LIMIT = 1024
EMBED_FOOTER_LIMIT = 2048
EMBED_TOTAL_LIMIT = 6000

COLOR_BREAKING = 0xE01E5A
COLOR_CLEAR = 0x2EB67D

WEBHOOK_PLACEHOLDER = "[REDACTED:webhook_url]"
_WEBHOOK_URL_RE = re.compile(
    r"https?://(?:[a-z0-9-]+\.)?discord(?:app)?\.com/api/webhooks/[^\s<>\"')\]]+",
    re.IGNORECASE,
)
_ELLIPSIS = "…"
_MENTION_BREAK = "@\N{ZERO WIDTH SPACE}"
# Room kept free for the "and N more" note so it always fits.
_OVERFLOW_RESERVE = 64


def scrub_text(text: str) -> str:
    """Return ``text`` with secrets and webhook URLs redacted and mentions defused."""
    text = _WEBHOOK_URL_RE.sub(WEBHOOK_PLACEHOLDER, text)
    redacted, _ = redact_support_payload(text)
    return redacted.replace("@", _MENTION_BREAK)


def _truncate(text: str, limit: int) -> str:
    """Return ``text`` cut to at most ``limit`` characters, ending in an ellipsis if cut."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + _ELLIPSIS


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _spec_version(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _breaking_changes(raw_changes: Any) -> list[dict[str, str]]:
    """Return the de-duplicated, sorted, scrubbed breaking changes of an event."""
    if raw_changes is None:
        return []
    if isinstance(raw_changes, (str, bytes, Mapping)) or not isinstance(raw_changes, Iterable):
        raise TypeError("event['changes'] must be a sequence of changes")
    unique: set[tuple[str, str, str, str]] = set()
    for change in raw_changes:
        if isinstance(change, MetadataChange):
            fields: Mapping[str, Any] = asdict(change)
        elif isinstance(change, Mapping):
            fields = change
        else:
            raise TypeError("each change must be a MetadataChange or a mapping")
        if _text(fields.get("severity")).lower() != "breaking":
            continue
        unique.add((
            scrub_text(_text(fields.get("pallet")) or "?"),
            scrub_text(_text(fields.get("item"))),
            scrub_text(_text(fields.get("kind")) or "change"),
            scrub_text(_text(fields.get("detail"))),
        ))
    return [
        {"pallet": pallet, "item": item, "kind": kind, "detail": detail}
        for pallet, item, kind, detail in sorted(unique)
    ]


def _title(event: Mapping[str, Any]) -> str:
    network = scrub_text(_text(event.get("network")) or DEFAULT_NETWORK)
    before = _spec_version(event.get("from_spec_version"))
    after = _spec_version(event.get("to_spec_version"))
    versions = f"spec {'?' if before is None else before} → {'?' if after is None else after}"
    return f"Runtime upgrade on {network}: {versions}"


def _summary(count: int) -> str:
    if count == 0:
        return "No breaking changes detected."
    return f"{count} breaking change{'s' if count != 1 else ''} detected."


def _target(change: Mapping[str, str]) -> str:
    return f"{change['pallet']}.{change['item']}" if change["item"] else change["pallet"]


def _overflow_note(omitted: int) -> str:
    return f"…and {omitted} more breaking change{'s' if omitted != 1 else ''} not shown."


def _text_payload(title: str, changes: list[dict[str, str]], max_changes: int) -> dict[str, Any]:
    lines = [_truncate(f"**{title}**", EMBED_TITLE_LIMIT), _summary(len(changes))]
    budget = CONTENT_LIMIT - _OVERFLOW_RESERVE
    used = sum(len(line) + 1 for line in lines)
    shown = 0
    for change in changes[:max_changes]:
        line = f"- [{change['kind']}] {_target(change)}"
        if change["detail"]:
            line += f": {change['detail']}"
        line = _truncate(line, EMBED_FIELD_VALUE_LIMIT)
        if used + len(line) + 1 > budget:
            break
        lines.append(line)
        used += len(line) + 1
        shown += 1
    if shown < len(changes):
        lines.append(_overflow_note(len(changes) - shown))
    return {"content": _truncate("\n".join(lines), CONTENT_LIMIT), "allowed_mentions": {"parse": []}}


def _embed_payload(title: str, changes: list[dict[str, str]], max_changes: int) -> dict[str, Any]:
    embed: dict[str, Any] = {
        "title": _truncate(title, EMBED_TITLE_LIMIT),
        "description": _truncate(_summary(len(changes)), EMBED_DESCRIPTION_LIMIT),
        "color": COLOR_BREAKING if changes else COLOR_CLEAR,
    }
    budget = EMBED_TOTAL_LIMIT - len(embed["title"]) - len(embed["description"]) - _OVERFLOW_RESERVE
    fields = []
    for change in changes[: min(max_changes, EMBED_FIELD_LIMIT)]:
        name = _truncate(f"[{change['kind']}] {_target(change)}", EMBED_FIELD_NAME_LIMIT)
        value = _truncate(change["detail"] or "(no detail)", EMBED_FIELD_VALUE_LIMIT)
        if len(name) + len(value) > budget:
            break
        fields.append({"name": name, "value": value, "inline": False})
        budget -= len(name) + len(value)
    if fields:
        embed["fields"] = fields
    if len(fields) < len(changes):
        embed["footer"] = {"text": _truncate(_overflow_note(len(changes) - len(fields)), EMBED_FOOTER_LIMIT)}
    return {"embeds": [embed], "allowed_mentions": {"parse": []}}


def format_discord_webhook(
    event: Mapping[str, Any],
    *,
    mode: str = "embed",
    max_changes: int = DEFAULT_MAX_CHANGES,
) -> dict[str, Any]:
    """Render an upgrade event as a scrubbed, size-bounded Discord webhook payload.

    ``mode`` is ``"embed"`` (one embed with a field per change) or ``"text"``
    (a plain ``content`` message). At most ``max_changes`` changes are listed;
    embeds additionally never exceed Discord's 25-field limit.

    Raises:
        TypeError: if ``event`` or its changes have the wrong shape.
        ValueError: if ``mode`` is unknown or ``max_changes`` is not a positive int.
    """
    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if isinstance(max_changes, bool) or not isinstance(max_changes, int) or max_changes < 1:
        raise ValueError("max_changes must be a positive integer")
    changes = _breaking_changes(event.get("changes"))
    title = _title(event)
    if mode == "text":
        return _text_payload(title, changes, max_changes)
    return _embed_payload(title, changes, max_changes)
