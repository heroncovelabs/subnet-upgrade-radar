"""Weekly delta bulletin between two Capability Map snapshots (stdlib only).

A snapshot is a mapping with:

* ``week`` (required): non-blank label such as ``2026-W51``.
* ``captured_at`` (required): ``datetime`` or ISO-8601 string; naive values
  and strings without an offset are treated as UTC.
* ``entries`` (required): list of mappings with ``netuid`` (``0..NETUID_MAX``),
  an optional ``name``, ``verified`` (bool, default ``False``),
  ``evidence_tier`` (one of ``EVIDENCE_TIERS``, default ``unverified``),
  ``gaps`` (list of structural gap labels, default empty) and an optional
  ``verified_at`` timestamp.

:func:`diff_capability_snapshots` reports four kinds of change from ``prev`` to
``curr``: newly verified subnets, upgraded evidence tiers, closed structural
gaps and stale entries (verified entries whose evidence is older than
``stale_after_days`` at ``curr``'s capture time). Only those allow-listed
fields are read, so internal keys never reach the bulletin, and free text is
passed through :func:`sanitize_public_text` when rendered. The Markdown and
Atom renderings are signed by :data:`SIGNATURE`, ordered by netuid and never
read the clock, so repeated renders are byte-identical.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..feed_atom import ATOM_NS, escape_xml, format_rfc3339
from .evidence_freshness import DEFAULT_STALE_AFTER_DAYS, parse_timestamp
from .github_pr_bot_comment import EVIDENCE_TIERS
from .seed_records import NETUID_MAX
from .x_article_markdown_exporter import sanitize_public_text

__all__ = [
    "SIGNATURE",
    "ClosedGap",
    "NewlyVerified",
    "StaleEntry",
    "TierUpgrade",
    "WeeklyDelta",
    "diff_capability_snapshots",
    "render_weekly_bulletin_atom",
    "render_weekly_bulletin_md",
]

SIGNATURE = "The Ormas team"
GENERATOR = "subnet-upgrade-radar"
DEFAULT_FEED_ID = "urn:subnet-upgrade-radar:capability-map:weekly"
ENTRY_ID_PREFIX = DEFAULT_FEED_ID + ":"
DEFAULT_TIER = "unverified"

# EVIDENCE_TIERS is ordered strongest first; a higher strength is an upgrade.
_TIER_STRENGTH = {tier: len(EVIDENCE_TIERS) - rank for rank, tier in enumerate(EVIDENCE_TIERS)}
_MD_SPECIAL = "\\`*_[]<>#|"


@dataclass(frozen=True)
class NewlyVerified:
    netuid: int
    name: str
    evidence_tier: str


@dataclass(frozen=True)
class TierUpgrade:
    netuid: int
    name: str
    from_tier: str
    to_tier: str


@dataclass(frozen=True)
class ClosedGap:
    netuid: int
    name: str
    gap: str


@dataclass(frozen=True)
class StaleEntry:
    netuid: int
    name: str
    verified_at: datetime
    age_days: int


@dataclass(frozen=True)
class WeeklyDelta:
    """Changes between two snapshots; every tuple is sorted by netuid."""

    prev_week: str
    curr_week: str
    prev_captured_at: datetime
    curr_captured_at: datetime
    newly_verified: tuple[NewlyVerified, ...] = ()
    tier_upgrades: tuple[TierUpgrade, ...] = ()
    closed_gaps: tuple[ClosedGap, ...] = ()
    stale: tuple[StaleEntry, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.newly_verified or self.tier_upgrades or self.closed_gaps or self.stale)


@dataclass(frozen=True)
class _Entry:
    netuid: int
    name: str
    verified: bool
    tier: str
    gaps: tuple[str, ...]
    verified_at: datetime | None


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _parse_entry(entry: Any) -> _Entry:
    if not isinstance(entry, Mapping):
        raise ValueError("each entry must be a mapping")
    netuid = entry.get("netuid")
    if isinstance(netuid, bool) or not isinstance(netuid, int) or not 0 <= netuid <= NETUID_MAX:
        raise ValueError(f"netuid must be an integer in 0..{NETUID_MAX}")
    name = entry.get("name")
    name = "" if name is None else _text(name, f"SN{netuid} name")
    verified = entry.get("verified", False)
    if not isinstance(verified, bool):
        raise ValueError(f"SN{netuid} verified must be a bool")
    tier = entry.get("evidence_tier", DEFAULT_TIER)
    if tier not in _TIER_STRENGTH:
        raise ValueError(f"SN{netuid} evidence_tier must be one of {', '.join(EVIDENCE_TIERS)}")
    gaps = entry.get("gaps", ())
    if isinstance(gaps, (str, bytes, Mapping)) or not isinstance(gaps, Iterable):
        raise ValueError(f"SN{netuid} gaps must be a list of strings")
    gaps = tuple(sorted({_text(gap, f"SN{netuid} gap") for gap in gaps}))
    verified_at = entry.get("verified_at")
    if verified_at is not None:
        verified_at = parse_timestamp(verified_at)
    return _Entry(netuid, name, verified, tier, gaps, verified_at)


def _parse_snapshot(snapshot: Any, label: str) -> tuple[str, datetime, dict[int, _Entry]]:
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"{label} snapshot must be a mapping")
    week = _text(snapshot.get("week"), f"{label} week")
    captured_at = parse_timestamp(snapshot.get("captured_at"))
    entries = snapshot.get("entries")
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise ValueError(f"{label} entries must be a list of mappings")
    parsed: dict[int, _Entry] = {}
    for raw in entries:
        entry = _parse_entry(raw)
        if entry.netuid in parsed:
            raise ValueError(f"{label} snapshot has duplicate entries for SN{entry.netuid}")
        parsed[entry.netuid] = entry
    return week, captured_at, dict(sorted(parsed.items()))


def diff_capability_snapshots(
    prev: Mapping[str, Any],
    curr: Mapping[str, Any],
    *,
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
) -> WeeklyDelta:
    """Diff two weekly snapshots; raise ``ValueError`` on malformed input.

    ``curr`` must be captured strictly after ``prev``. An entry is stale when it
    is verified in ``curr`` and its ``verified_at`` is more than
    ``stale_after_days`` before ``curr``'s ``captured_at``.
    """
    if isinstance(stale_after_days, bool) or not isinstance(stale_after_days, int) or stale_after_days < 0:
        raise ValueError("stale_after_days must be a non-negative integer")
    prev_week, prev_at, prev_entries = _parse_snapshot(prev, "prev")
    curr_week, curr_at, curr_entries = _parse_snapshot(curr, "curr")
    if curr_at <= prev_at:
        raise ValueError("curr snapshot must be captured after prev snapshot")

    newly_verified, upgrades, closed, stale = [], [], [], []
    for netuid, entry in curr_entries.items():
        before = prev_entries.get(netuid)
        if entry.verified and (before is None or not before.verified):
            newly_verified.append(NewlyVerified(netuid, entry.name, entry.tier))
        if before is not None:
            if _TIER_STRENGTH[entry.tier] > _TIER_STRENGTH[before.tier]:
                upgrades.append(TierUpgrade(netuid, entry.name, before.tier, entry.tier))
            closed.extend(ClosedGap(netuid, entry.name, gap) for gap in before.gaps if gap not in entry.gaps)
        if entry.verified and entry.verified_at is not None:
            age_days = (curr_at - entry.verified_at).days
            if age_days > stale_after_days:
                stale.append(StaleEntry(netuid, entry.name, entry.verified_at, age_days))

    return WeeklyDelta(
        prev_week=prev_week,
        curr_week=curr_week,
        prev_captured_at=prev_at,
        curr_captured_at=curr_at,
        newly_verified=tuple(newly_verified),
        tier_upgrades=tuple(upgrades),
        closed_gaps=tuple(closed),
        stale=tuple(stale),
    )


def _public(text: str) -> str:
    return sanitize_public_text(text)


def _subnet_label(netuid: int, name: str) -> str:
    return f"SN{netuid} {_public(name)}" if name else f"SN{netuid}"


def _md(text: str) -> str:
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in text)


def _changes(diff: WeeklyDelta) -> list[tuple[str, str, list[tuple[int, str]]]]:
    """Return ``(kind, section title, [(netuid, line)])`` for every change kind."""
    return [
        (
            "newly_verified",
            "Newly verified subnets",
            [
                (c.netuid, f"{_subnet_label(c.netuid, c.name)}: verified with {c.evidence_tier} evidence")
                for c in diff.newly_verified
            ],
        ),
        (
            "tier_upgrade",
            "Upgraded evidence tiers",
            [
                (c.netuid, f"{_subnet_label(c.netuid, c.name)}: {c.from_tier} to {c.to_tier}")
                for c in diff.tier_upgrades
            ],
        ),
        (
            "gap_closed",
            "Closed structural gaps",
            [(c.netuid, f"{_subnet_label(c.netuid, c.name)}: {_public(c.gap)}") for c in diff.closed_gaps],
        ),
        (
            "stale",
            "Stale entries",
            [
                (
                    c.netuid,
                    f"{_subnet_label(c.netuid, c.name)}: last verified "
                    f"{format_rfc3339(c.verified_at)} ({c.age_days} days ago)",
                )
                for c in diff.stale
            ],
        ),
    ]


def render_weekly_bulletin_md(diff: WeeklyDelta) -> str:
    """Render ``diff`` as a public-safe Markdown changelog with a trailing newline."""
    lines = [
        f"# Capability Map weekly bulletin: {_md(_public(diff.curr_week))}",
        "",
        f"Changes since {_md(_public(diff.prev_week))} "
        f"({format_rfc3339(diff.prev_captured_at)} to {format_rfc3339(diff.curr_captured_at)}).",
    ]
    for _, title, items in _changes(diff):
        lines.extend(["", f"## {title} ({len(items)})", ""])
        lines.extend(f"- {_md(line)}" for _, line in items)
        if not items:
            lines.append("No changes this week.")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _entry_id(week: str, kind: str, netuid: int, line: str) -> str:
    source = "|".join([week, kind, str(netuid), line])
    return ENTRY_ID_PREFIX + hashlib.sha256(source.encode("utf-8")).hexdigest()


def render_weekly_bulletin_atom(diff: WeeklyDelta, *, feed_id: str = DEFAULT_FEED_ID, link: str = "") -> str:
    """Render ``diff`` as an Atom 1.0 document with one entry per change.

    Every timestamp is ``diff.curr_captured_at``, so the feed is deterministic.
    """
    updated = format_rfc3339(diff.curr_captured_at)
    week = _public(diff.curr_week)
    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<feed xmlns="{ATOM_NS}">',
        f"  <id>{escape_xml(feed_id)}</id>",
        f"  <title>{escape_xml(f'Capability Map weekly bulletin: {week}')}</title>",
        f"  <updated>{updated}</updated>",
        f"  <author><name>{SIGNATURE}</name></author>",
        f"  <generator>{GENERATOR}</generator>",
    ]
    if link:
        out.append(f'  <link rel="alternate" href="{escape_xml(link)}"/>')
    for kind, title, items in _changes(diff):
        for netuid, line in items:
            out.extend(
                [
                    "  <entry>",
                    f"    <id>{_entry_id(diff.curr_week, kind, netuid, line)}</id>",
                    f"    <title>{escape_xml(f'[{title}] {line}')}</title>",
                    f"    <updated>{updated}</updated>",
                    f'    <category term="{kind}"/>',
                    "  </entry>",
                ]
            )
    out.append("</feed>")
    return "\n".join(out) + "\n"
