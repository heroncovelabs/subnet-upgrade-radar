"""Opt-in weekly and advisory bulletins for Discord channels (stdlib only).

A *channel* is a mapping whose ``opt_in`` entry lists the bulletin kinds it has
asked for, e.g. ``{"opt_in": ["weekly"]}``. A channel that has not opted in to
the requested kind gets no messages.

Each *item* is a mapping with:

* ``title`` (required): non-empty string.
* ``summary`` (optional): string.
* ``severity`` (optional): one of :data:`~subnet_upgrade_radar.digest.SEVERITIES`.
* ``netuid`` (optional): integer in ``0..65535``.
* ``url`` (optional): ``http``/``https`` link.

:func:`format_bulletin` returns message payloads that are:

* **plain** -- fixed neutral wording; emoji and exclamation marks are removed
  from supplied prose (words are never rewritten) and link previews are off;
* **safe** -- text is scrubbed of secrets and webhook URLs, and mentions are
  disabled;
* **bounded** -- every ``content`` is at most 2000 characters. Messages break
  between items; an item is only split (between lines, then words) when it
  cannot fit in one message. Nothing is dropped.

Output is deterministic: items are de-duplicated and sorted by severity,
netuid and text. No wall clock or network I/O is involved.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from .digest import MAX_NETUID, SEVERITIES
from .discord_webhook_formatter import CONTENT_LIMIT, scrub_text

KINDS = ("weekly", "advisory")
MIN_LIMIT = 200
MAX_HEADER_FIELD = 40
SUPPRESS_EMBEDS = 4

_HEADINGS = {"weekly": "Weekly subnet upgrade bulletin", "advisory": "Subnet upgrade advisory"}
_PART_RESERVE = len(" (part 999999/999999)")
_EMOJI_RE = re.compile("[\u200d\u20e3\u2600-\u27bf\u2b00-\u2bff\ufe0f\U0001f000-\U0001faff]")
_REDUNDANT_BANG_RE = re.compile(r"(?<=[.?:;,])!+(?=\s|$)")
_BANG_RE = re.compile(r"!+(?=\s|$|[\"')\]*_])")
_URL_RE = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)


def _clean(value: Any, context: str) -> str:
    """Return ``value`` as one scrubbed, hype-free line."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string")
    text = _EMOJI_RE.sub("", value)
    text = _BANG_RE.sub(".", _REDUNDANT_BANG_RE.sub("", text))
    # Code fences are defused so formatting cannot spill across messages.
    return " ".join(scrub_text(text).replace("```", "'''").split())


def _item_block(item: Any, index: int) -> tuple[tuple[int, int, str], str]:
    """Validate one item and return its ``(sort key, rendered block)``."""
    context = f"item #{index}"
    if not isinstance(item, Mapping):
        raise ValueError(f"{context} must be a mapping")

    title = _clean(item.get("title"), f"{context} title")
    if not title:
        raise ValueError(f"{context} title must not be empty")
    summary = _clean(item.get("summary"), f"{context} summary")

    severity = item.get("severity")
    rank = len(SEVERITIES)
    if severity is not None:
        name = severity.strip().lower() if isinstance(severity, str) else None
        if name not in SEVERITIES:
            raise ValueError(f"{context} severity must be one of {', '.join(SEVERITIES)}")
        rank = SEVERITIES.index(name)

    netuid = item.get("netuid")
    if netuid is not None and (
        isinstance(netuid, bool) or not isinstance(netuid, int) or not 0 <= netuid <= MAX_NETUID
    ):
        raise ValueError(f"{context} netuid must be an integer between 0 and {MAX_NETUID}")

    url = item.get("url")
    if url is not None and not (isinstance(url, str) and _URL_RE.fullmatch(url)):
        raise ValueError(f"{context} url must be an http(s) URL")

    head = "-"
    if severity is not None:
        head += f" [{SEVERITIES[rank]}]"
    if netuid is not None:
        head += f" netuid {netuid}:"
    lines = [f"{head} {title}"]
    if summary:
        lines.append(f"  {summary}")
    if url is not None:
        lines.append(f"  <{scrub_text(url)}>")
    block = "\n".join(lines)
    return (rank, -1 if netuid is None else netuid, block), block


def _split_block(block: str, budget: int) -> list[str]:
    """Split ``block`` into pieces of at most ``budget`` characters.

    Cuts at the last line break that fits, else the last space, else (for a
    single oversized token) exactly at ``budget``.
    """
    pieces = []
    while len(block) > budget:
        cut = block.rfind("\n", 1, budget + 1)
        if cut == -1:
            # Ignore the indent so it cannot produce a blank piece.
            indent = len(block) - len(block.lstrip(" "))
            cut = block.rfind(" ", indent + 1, budget + 1)
        if cut == -1:
            pieces.append(block[:budget])
            block = block[budget:]
        else:
            pieces.append(block[:cut].rstrip())
            block = block[cut + 1 :]
    if block:
        pieces.append(block)
    return pieces


def _pack(blocks: Iterable[str], budget: int) -> list[str]:
    """Greedily join blocks into bodies of at most ``budget`` characters."""
    bodies: list[str] = []
    for block in blocks:
        if bodies and len(bodies[-1]) + 1 + len(block) <= budget:
            bodies[-1] += "\n" + block
        else:
            bodies.extend(_split_block(block, budget))
    return bodies


def format_bulletin(
    channel: Mapping[str, Any],
    items: Iterable[Mapping[str, Any]],
    *,
    kind: str = "weekly",
    period: str | None = None,
    limit: int = CONTENT_LIMIT,
) -> list[dict[str, Any]]:
    """Render ``items`` as the Discord messages to post to ``channel``, in order.

    ``period`` is an optional label for the heading, such as
    ``"2026-12-14 to 2026-12-20"``; it is cut to :data:`MAX_HEADER_FIELD`
    characters. ``limit`` lowers the per-message size.

    Returns an empty list if the channel has not opted in to ``kind``, or for an
    advisory with no items. A weekly bulletin with no items says so.

    Raises:
        ValueError: if an argument or item is malformed. Items are validated
            even when the channel has not opted in.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not MIN_LIMIT <= limit <= CONTENT_LIMIT:
        raise ValueError(f"limit must be an integer between {MIN_LIMIT} and {CONTENT_LIMIT}")
    if not isinstance(channel, Mapping):
        raise ValueError("channel must be a mapping")
    opt_in = channel.get("opt_in", ())
    if not isinstance(opt_in, (list, tuple, set, frozenset)):
        raise ValueError("channel['opt_in'] must be a list of bulletin kinds")

    label = _clean(period, "period")[:MAX_HEADER_FIELD].rstrip()
    rendered = sorted({_item_block(item, index) for index, item in enumerate(items)})

    if kind not in opt_in or (kind == "advisory" and not rendered):
        return []

    heading = _HEADINGS[kind] + (f": {label}" if label else "")
    budget = limit - len(f"**{heading}**\n") - _PART_RESERVE
    bodies = _pack([block for _, block in rendered] or ["No items to report."], budget)

    messages = []
    for number, body in enumerate(bodies, start=1):
        part = f" (part {number}/{len(bodies)})" if len(bodies) > 1 else ""
        messages.append({
            "content": f"**{heading}**{part}\n{body}",
            "allowed_mentions": {"parse": []},
            "flags": SUPPRESS_EMBEDS,
        })
    return messages
