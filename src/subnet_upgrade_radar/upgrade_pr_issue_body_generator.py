"""Upgrade-PR issue body generator for external maintainers (stdlib only).

:func:`render_issue_body` renders a Markdown issue body with the sections
Summary, Breaking changes, Additive changes and Verification checklist, and
:func:`render_issue_title` renders a single-line title. Output is
deterministic: it does not depend on input order, the clock or the environment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

__all__ = ["ChangeItem", "render_issue_body", "render_issue_title"]

BREAKING = "breaking"
ADDITIVE = "additive"
NONE_ITEM = "- _none_"

_CHECKLIST: tuple[str, ...] = (
    "Pin the new version and refresh the lock file",
    "Run the full test suite",
    "Address every breaking change listed above",
    "Review additive changes for adoption",
)


@dataclass(frozen=True)
class ChangeItem:
    call_name: str
    kind: str
    summary: str


def _text(value: object) -> str:
    """Collapse whitespace (including newlines) so values cannot break the layout."""
    return " ".join(str(value).split())


def _require(value: object, name: str) -> str:
    if not isinstance(value, str) or not _text(value):
        raise ValueError(f"{name} must be a non-empty string")
    return _text(value)


def _sorted(changes: Iterable[ChangeItem]) -> list[ChangeItem]:
    items = list(changes)
    for item in items:
        if not isinstance(item, ChangeItem):
            raise TypeError("changes must contain ChangeItem instances")
        if _text(item.kind).lower() not in (BREAKING, ADDITIVE):
            raise ValueError(f"unknown change kind: {item.kind!r}")
    return sorted(items, key=lambda c: (_text(c.kind).lower(), _text(c.call_name), _text(c.summary)))


def _bullets(items: list[ChangeItem]) -> list[str]:
    if not items:
        return [NONE_ITEM]
    return [
        f"- `{_text(c.call_name)}`: {_text(c.summary)}" if _text(c.summary) else f"- `{_text(c.call_name)}`"
        for c in items
    ]


def render_issue_title(repo: str, from_spec: str, to_spec: str) -> str:
    repo, from_spec, to_spec = _require(repo, "repo"), _require(from_spec, "from_spec"), _require(to_spec, "to_spec")
    return f"Upgrade {repo}: {from_spec} -> {to_spec}"


def render_issue_body(repo: str, from_spec: str, to_spec: str, changes: Iterable[ChangeItem]) -> str:
    repo, from_spec, to_spec = _require(repo, "repo"), _require(from_spec, "from_spec"), _require(to_spec, "to_spec")
    items = _sorted(changes)
    breaking = [c for c in items if _text(c.kind).lower() == BREAKING]
    additive = [c for c in items if _text(c.kind).lower() == ADDITIVE]
    lines = [
        "## Summary",
        "",
        f"Upgrade `{repo}` from `{from_spec}` to `{to_spec}`.",
        "",
        f"- Total changes: {len(items)}",
        f"- Breaking changes: {len(breaking)}",
        f"- Additive changes: {len(additive)}",
        "",
        "## Breaking changes",
        "",
        *_bullets(breaking),
        "",
        "## Additive changes",
        "",
        *_bullets(additive),
        "",
        "## Verification checklist",
        "",
        *(f"- [ ] {step}" for step in _CHECKLIST),
    ]
    return "\n".join(lines) + "\n"
