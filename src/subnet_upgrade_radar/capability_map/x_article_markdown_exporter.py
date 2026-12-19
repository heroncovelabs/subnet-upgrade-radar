"""Public-safe Markdown export of verified Capability Map snapshots (stdlib only).

A snapshot is a mapping with:

* ``snapshot_id`` (required): non-empty string.
* ``verified`` (required): must be ``True``; unverified snapshots are rejected.
* ``captured_at`` (required): timezone-aware ``datetime`` or ISO-8601 string with
  an explicit offset (``Z`` or ``+HH:MM``); rendered in UTC.
* ``network`` (optional): defaults to ``finney``.
* ``entries`` (required): list of mappings with ``netuid`` (``1..MAX_NETUID``),
  ``capability`` (non-empty string), ``status`` (one of ``STATUSES``,
  case-insensitive) and an optional free-text ``note``.

Only those allow-listed fields are ever rendered, so internal keys such as
owners, contacts, costs or payouts never reach the output. Free text is passed
through :func:`sanitize_public_text`, which redacts e-mail addresses, social
handles, monetary/token amounts and any caller-supplied blocked terms (for
example known personal names). Output is deterministic: entries are sorted by
netuid and capability, and the clock is never read.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

MAX_NETUID = 128
STATUSES = ("supported", "partial", "unsupported", "unknown")
REDACTED = "[redacted]"

_RANK = {"unsupported": 0, "partial": 1, "supported": 2}
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_AMOUNT = r"\d[\d,]*(?:\.\d+)?(?:\s?[kmb]\b)?"
_UNIT = r"\s?(?:USD|USDC|USDT|EUR|GBP|TAO|alpha|dollars?)\b"
_PRIVATE_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    re.compile(r"(?<![\w@])@\w+"),
    re.compile(rf"[$€£¥τ]\s?{_AMOUNT}(?:{_UNIT})?|\b{_AMOUNT}{_UNIT}", re.IGNORECASE),
)


class SnapshotError(ValueError):
    """Raised when a snapshot is malformed or not verified."""


def sanitize_public_text(text: str, blocked_terms: Iterable[str] = ()) -> str:
    """Redact personal identifiers and economics from ``text`` and flatten it to one line."""
    for term in sorted({t.strip() for t in blocked_terms if t and t.strip()}, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", REDACTED, text, flags=re.IGNORECASE)
    for pattern in _PRIVATE_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return " ".join(text.split())


def _markdown_cell(text: str) -> str:
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("<", "&lt;").replace(">", "&gt;") or "-"


def _format_utc(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            raise SnapshotError("captured_at must be ISO-8601") from None
    if not isinstance(value, datetime):
        raise SnapshotError("captured_at must be a datetime or ISO-8601 string")
    if value.tzinfo is None or value.utcoffset() is None:
        raise SnapshotError("captured_at must be timezone-aware")
    return value.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SnapshotError(f"{field} must be a non-empty string")
    return value.strip()


def _parse_entry(entry: Any) -> tuple[tuple[int, str], dict[str, str]]:
    if not isinstance(entry, Mapping):
        raise SnapshotError("each entry must be a mapping")
    netuid = entry.get("netuid")
    if isinstance(netuid, bool) or not isinstance(netuid, int) or not 1 <= netuid <= MAX_NETUID:
        raise SnapshotError(f"netuid must be an integer in 1..{MAX_NETUID}")
    capability = _required_text(entry.get("capability"), f"SN{netuid} capability")
    status = entry.get("status")
    status = status.strip().lower() if isinstance(status, str) else ""
    if status not in STATUSES:
        raise SnapshotError(f"SN{netuid} {capability}: status must be one of {', '.join(STATUSES)}")
    note = entry.get("note")
    if note is not None and not isinstance(note, str):
        raise SnapshotError(f"SN{netuid} {capability}: note must be a string")
    return (netuid, capability), {"status": status, "note": note or ""}


def _parse_snapshot(snapshot: Any) -> dict[str, Any]:
    if not isinstance(snapshot, Mapping):
        raise SnapshotError("snapshot must be a mapping")
    snapshot_id = _required_text(snapshot.get("snapshot_id"), "snapshot_id")
    if snapshot.get("verified") is not True:
        raise SnapshotError(f"snapshot {snapshot_id} is not verified")
    entries = snapshot.get("entries")
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise SnapshotError("entries must be a list of mappings")
    rows: dict[tuple[int, str], dict[str, str]] = {}
    for entry in entries:
        key, row = _parse_entry(entry)
        if key in rows:
            raise SnapshotError(f"duplicate entry for SN{key[0]} {key[1]}")
        rows[key] = row
    return {
        "id": snapshot_id,
        "network": _required_text(snapshot.get("network", "finney"), "network"),
        "captured_at": _format_utc(snapshot.get("captured_at")),
        "rows": dict(sorted(rows.items())),
    }


def _table(header: tuple[str, ...], rows: Iterable[Iterable[str]], blocked: tuple[str, ...]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = (_markdown_cell(sanitize_public_text(cell, blocked)) for cell in row)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _heading(snapshot: Mapping[str, Any], blocked: tuple[str, ...]) -> str:
    return sanitize_public_text(snapshot["network"], blocked)


def render_capability_table(snapshot: Mapping[str, Any], *, blocked_terms: Iterable[str] = ()) -> str:
    """Render a verified snapshot as a public-safe Markdown table."""
    parsed = _parse_snapshot(snapshot)
    blocked = tuple(blocked_terms)
    lines = [
        f"## Capability Map: {_heading(parsed, blocked)}",
        "",
        f"_Verified snapshot `{sanitize_public_text(parsed['id'], blocked)}` "
        f"captured {parsed['captured_at']}._",
        "",
    ]
    if not parsed["rows"]:
        lines.append("No capabilities recorded.")
    else:
        lines.extend(_table(
            ("Subnet", "Capability", "Status", "Notes"),
            ((f"SN{netuid}", capability, row["status"], row["note"])
             for (netuid, capability), row in parsed["rows"].items()),
            blocked,
        ))
    return "\n".join(lines) + "\n"


def _direction(before: str, after: str) -> str:
    if before in _RANK and after in _RANK:
        return "upgrade" if _RANK[after] > _RANK[before] else "regression"
    return "changed"


def render_update_digest(
    current: Mapping[str, Any],
    previous: Mapping[str, Any] | None = None,
    *,
    blocked_terms: Iterable[str] = (),
) -> str:
    """Render a community update digest comparing ``current`` against ``previous``.

    Without ``previous`` every capability is reported as added.
    """
    blocked = tuple(blocked_terms)
    now = _parse_snapshot(current)
    before = _parse_snapshot(previous)["rows"] if previous is not None else {}
    rows = now["rows"]
    added = [key for key in rows if key not in before]
    removed = [key for key in before if key not in rows]
    changed = [
        (key, before[key]["status"], rows[key]["status"])
        for key in rows
        if key in before and before[key]["status"] != rows[key]["status"]
    ]
    directions = [_direction(old, new) for _, old, new in changed]
    counts = {status: sum(row["status"] == status for row in rows.values()) for status in STATUSES}

    lines = [
        f"# Capability Map update: {_heading(now, blocked)}",
        "",
        f"_Verified snapshot `{sanitize_public_text(now['id'], blocked)}` captured {now['captured_at']}._",
        "",
        "## Summary",
        "",
        f"- {len(rows)} capabilities tracked across {len({netuid for netuid, _ in rows})} subnets",
        "- " + ", ".join(f"{counts[status]} {status}" for status in STATUSES),
        f"- {len(added)} added, {len(removed)} removed, {len(changed)} status changes "
        f"({directions.count('upgrade')} upgrades, {directions.count('regression')} regressions)",
    ]
    if not (added or removed or changed):
        lines += ["", "No capability changes since the previous snapshot."]
    if changed:
        lines += ["", "## Status changes", ""]
        lines += _table(
            ("Subnet", "Capability", "Before", "After", "Direction"),
            ((f"SN{n}", cap, old, new, d) for ((n, cap), old, new), d in zip(changed, directions)),
            blocked,
        )
    if added:
        lines += ["", "## Added", ""]
        lines += _table(
            ("Subnet", "Capability", "Status"),
            ((f"SN{n}", cap, rows[(n, cap)]["status"]) for n, cap in added),
            blocked,
        )
    if removed:
        lines += ["", "## Removed", ""]
        lines += _table(
            ("Subnet", "Capability", "Last status"),
            ((f"SN{n}", cap, before[(n, cap)]["status"]) for n, cap in removed),
            blocked,
        )
    return "\n".join(lines) + "\n"
