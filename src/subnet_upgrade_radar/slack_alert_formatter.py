"""Safe, bounded Slack Block Kit payloads for breaking runtime upgrades (stdlib only).

An upgrade event is a mapping with optional ``network`` (default ``finney``),
``from_spec_version``, ``to_spec_version`` and ``changes``. Each change is a
:class:`~subnet_upgrade_radar.diff.MetadataChange` or a mapping with the same
fields. Only ``breaking`` changes are reported.

:func:`format_slack_alert` renders the event as a Block Kit message (a header,
a summary, one section per change and an overflow note). Every payload is:

* **scrubbed** -- all text passes through
  :func:`~subnet_upgrade_radar.bundle_redactor.redact_support_payload`, and
  Slack webhook URLs and tokens are replaced, before anything is truncated;
* **mention-safe** -- ``&``, ``<`` and ``>`` are escaped in ``mrkdwn`` text so
  ``<!channel>`` or ``<@U123>`` cannot ping anyone, and unfurling is disabled;
* **bounded** -- every string respects Slack's documented limits, the message
  never exceeds 50 blocks and changes that do not fit are summarized as an
  "and N more" note.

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
DEFAULT_MAX_CHANGES = 10

HEADER_TEXT_LIMIT = 150
SECTION_TEXT_LIMIT = 3000
CONTEXT_TEXT_LIMIT = 3000
FALLBACK_TEXT_LIMIT = 3000
MAX_BLOCKS = 50
# Header, summary section, divider and overflow context.
_FIXED_BLOCKS = 4
MAX_CHANGE_BLOCKS = MAX_BLOCKS - _FIXED_BLOCKS

WEBHOOK_PLACEHOLDER = "[REDACTED:slack_webhook_url]"
TOKEN_PLACEHOLDER = "[REDACTED:slack_token]"
_WEBHOOK_URL_RE = re.compile(
    r"https?://hooks\.slack(?:-gov)?\.com/(?:services|workflows|triggers)/[^\s<>\"')\]]+",
    re.IGNORECASE,
)
_SLACK_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_\-])(?:xox[abeoprs]|xapp)-[A-Za-z0-9\-]{8,}")
_ELLIPSIS = "…"
_PARTIAL_ENTITY_RE = re.compile(r"&[a-z]*$")


def scrub_text(text: str) -> str:
    """Return ``text`` with secrets, Slack webhook URLs and Slack tokens redacted."""
    text = _WEBHOOK_URL_RE.sub(WEBHOOK_PLACEHOLDER, text)
    text = _SLACK_TOKEN_RE.sub(TOKEN_PLACEHOLDER, text)
    redacted, _ = redact_support_payload(text)
    return redacted


def escape_mrkdwn(text: str) -> str:
    """Escape the three control characters Slack requires escaping in ``mrkdwn``."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _truncate(text: str, limit: int) -> str:
    """Return ``text`` cut to at most ``limit`` characters, ending in an ellipsis if cut."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + _ELLIPSIS


def _fit_mrkdwn(text: str, limit: int) -> str:
    """Escape ``text`` and cut it to ``limit`` characters without splitting an entity."""
    escaped = escape_mrkdwn(text)
    if len(escaped) <= limit:
        return escaped
    cut = _PARTIAL_ENTITY_RE.sub("", escaped[: limit - 1])
    return cut.rstrip() + _ELLIPSIS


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


def _mrkdwn(text: str) -> dict[str, str]:
    return {"type": "mrkdwn", "text": text}


def _change_block(change: Mapping[str, str]) -> dict[str, Any]:
    text = f"*[{change['kind']}]* {_target(change)}"
    if change["detail"]:
        text += f"\n{change['detail']}"
    return {"type": "section", "text": _mrkdwn(_fit_mrkdwn(text, SECTION_TEXT_LIMIT))}


def format_slack_alert(
    event: Mapping[str, Any],
    *,
    max_changes: int = DEFAULT_MAX_CHANGES,
) -> dict[str, Any]:
    """Render an upgrade event as a scrubbed, size-bounded Slack Block Kit payload.

    At most ``max_changes`` changes are listed, and never more than
    :data:`MAX_CHANGE_BLOCKS` so the message stays within Slack's 50-block
    limit. The top-level ``text`` is the notification fallback.

    Raises:
        TypeError: if ``event`` or its changes have the wrong shape.
        ValueError: if ``max_changes`` is not a positive int.
    """
    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping")
    if isinstance(max_changes, bool) or not isinstance(max_changes, int) or max_changes < 1:
        raise ValueError("max_changes must be a positive integer")
    changes = _breaking_changes(event.get("changes"))
    title = _title(event)
    summary = _summary(len(changes))
    blocks: list[dict[str, Any]] = [
        {"type": "header", "text": {"type": "plain_text", "text": _truncate(title, HEADER_TEXT_LIMIT)}},
        {"type": "section", "text": _mrkdwn(_fit_mrkdwn(summary, SECTION_TEXT_LIMIT))},
    ]
    shown = changes[: min(max_changes, MAX_CHANGE_BLOCKS)]
    if shown:
        blocks.append({"type": "divider"})
        blocks.extend(_change_block(change) for change in shown)
    if len(shown) < len(changes):
        note = _fit_mrkdwn(_overflow_note(len(changes) - len(shown)), CONTEXT_TEXT_LIMIT)
        blocks.append({"type": "context", "elements": [_mrkdwn(note)]})
    return {
        "text": _fit_mrkdwn(f"{title}: {summary}", FALLBACK_TEXT_LIMIT),
        "blocks": blocks,
        "unfurl_links": False,
        "unfurl_media": False,
    }
