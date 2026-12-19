"""Deterministic Finney runtime-upgrade release notes and migration checklists.

Two normalized metadata snapshots (``{"spec_version": int, "pallets": {...}}``)
are compared: breaking changes come from :func:`diff_runtime_metadata`, while
additions (new pallets, calls and storage items) are detected here.  Output
ordering is fixed (pallet, then item, alphabetically) so identical inputs always
render byte-identical Markdown.  Only the standard library is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .diff import MetadataChange, diff_runtime_metadata

__all__ = ["Changelog", "render_release_notes", "synthesize_changelog"]

# Breaking change kind -> migration checklist template.
_CHECKLIST_TEMPLATES: dict[str, str] = {
    "pallet_removed": "Remove every extrinsic and storage query that targets pallet {target}.",
    "call_removed": "Replace submissions of extrinsic {target} with its supported successor.",
    "storage_removed": "Stop querying storage {target} and switch to its replacement.",
    "storage_type_changed": "Update decoders and encoders for storage {target} to its new type.",
}
_UNKNOWN_CHECKLIST_TEMPLATE = "Review the {kind} change to {target} and plan a migration."


@dataclass(frozen=True)
class Changelog:
    from_spec: int | None
    to_spec: int | None
    breaking: tuple[MetadataChange, ...]
    additions: tuple[MetadataChange, ...]
    checklist: tuple[str, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return bool(self.breaking)


def _pallets(snapshot: Mapping[str, Any]) -> Mapping[str, Any]:
    return snapshot.get("pallets") or {}


def _additions(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[MetadataChange]:
    additions: list[MetadataChange] = []
    before_pallets = _pallets(before)
    after_pallets = _pallets(after)
    for pallet in sorted(after_pallets):
        if pallet not in before_pallets:
            additions.append(MetadataChange(
                kind="pallet_added", pallet=pallet, item=None,
                severity="info", detail=f"Pallet {pallet} added in target runtime.",
            ))
            continue
        b_body = before_pallets[pallet] or {}
        a_body = after_pallets[pallet] or {}
        b_calls = set(b_body.get("calls") or [])
        for call in sorted(set(a_body.get("calls") or []) - b_calls):
            additions.append(MetadataChange(
                kind="call_added", pallet=pallet, item=call,
                severity="info", detail=f"Extrinsic {pallet}.{call} added.",
            ))
        b_storage = b_body.get("storage") or {}
        a_storage = a_body.get("storage") or {}
        for item in sorted(set(a_storage) - set(b_storage)):
            additions.append(MetadataChange(
                kind="storage_added", pallet=pallet, item=item,
                severity="info", detail=f"Storage item {pallet}.{item} added with type {a_storage[item]}.",
            ))
    return additions


def _checklist_entry(change: MetadataChange) -> str:
    target = change.pallet if change.item is None else f"{change.pallet}.{change.item}"
    template = _CHECKLIST_TEMPLATES.get(change.kind, _UNKNOWN_CHECKLIST_TEMPLATE)
    return template.format(target=target, kind=change.kind)


def _spec_version(snapshot: Mapping[str, Any], label: str) -> int | None:
    spec = snapshot.get("spec_version")
    if spec is not None and (isinstance(spec, bool) or not isinstance(spec, int)):
        raise ValueError(f"{label} spec_version must be an integer")
    return spec


def synthesize_changelog(before: Mapping[str, Any], after: Mapping[str, Any]) -> Changelog:
    """Summarize the upgrade from ``before`` to ``after`` as a :class:`Changelog`."""
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        raise TypeError("metadata snapshots must be mappings")
    from_spec = _spec_version(before, "before")
    to_spec = _spec_version(after, "after")
    breaking = tuple(diff_runtime_metadata(before, after))
    return Changelog(
        from_spec=from_spec,
        to_spec=to_spec,
        breaking=breaking,
        additions=tuple(_additions(before, after)),
        checklist=tuple(_checklist_entry(change) for change in breaking),
    )


def _format_spec(spec: int | None) -> str:
    return "unknown" if spec is None else str(spec)


def render_release_notes(changelog: Changelog) -> str:
    """Render ``changelog`` as Markdown release notes with a migration checklist."""
    lines = [
        f"# Finney runtime upgrade {_format_spec(changelog.from_spec)} -> {_format_spec(changelog.to_spec)}",
        "",
        "## Summary",
        f"- Breaking changes: {len(changelog.breaking)}",
        f"- Additions: {len(changelog.additions)}",
        "",
        "## Breaking changes",
    ]
    lines.extend(f"- {change.detail}" for change in changelog.breaking)
    if not changelog.breaking:
        lines.append("- None.")
    lines += ["", "## Additions"]
    lines.extend(f"- {change.detail}" for change in changelog.additions)
    if not changelog.additions:
        lines.append("- None.")
    lines += ["", "## Migration checklist"]
    lines.extend(f"- [ ] {entry}" for entry in changelog.checklist)
    if not changelog.checklist:
        lines.append("- No migration steps required.")
    return "\n".join(lines) + "\n"
