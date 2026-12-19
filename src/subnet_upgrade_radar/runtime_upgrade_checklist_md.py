"""Actionable Markdown upgrade checklist for subnet validators and miners (stdlib only).

:func:`render_upgrade_checklist_md` turns a classified Subtensor runtime diff into
a Markdown checklist with four sections:

* **Breaking extrinsics** -- removed calls and pallets that validators and miners
  must stop submitting.
* **Storage layout migrations** -- removed or retyped storage items whose
  decoders must be updated.
* **SDK version pins** -- ``pip install`` commands for every pinned package.
* **Rollback verification** -- commands and checks that confirm the pre-upgrade
  client build is restored.

``release_info`` is a mapping with these optional keys:

* ``network`` -- chain name (default ``"finney"``).
* ``before_spec`` / ``after_spec`` -- runtime ``spec_version`` integers or ``None``.
* ``sdk_pins`` -- mapping of package name to either a target version string or a
  mapping ``{"current": str | None, "target": str}``.
* ``rollback_commands`` -- extra single-line shell commands that verify a rollback.

``changes`` are ``MetadataChange`` objects (or mappings with the same keys).
Output is deterministic: it does not depend on input order, the clock or the
environment. Shell arguments derived from inputs are quoted with :func:`shlex.quote`.
"""
from __future__ import annotations

import re
import shlex
from typing import Any, Iterable, Mapping

from .diff import MetadataChange

__all__ = ["render_upgrade_checklist_md"]

DEFAULT_NETWORK = "finney"

_NETWORK_RE = re.compile(r"[a-z][a-z0-9_-]*")
_PACKAGE_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_VERSION_RE = re.compile(r"[0-9][0-9A-Za-z.+!-]*")

_EXTRINSIC_KINDS = ("pallet_removed", "call_removed")
_STORAGE_KINDS = ("storage_removed", "storage_type_changed")

# Change kind -> checklist actions for validators and miners.
_ACTIONS: dict[str, str] = {
    "pallet_removed": "Remove every extrinsic submission and storage query that targets pallet {target}.",
    "call_removed": "Stop submitting extrinsic {target}; switch validator and miner code to its successor.",
    "storage_removed": "Stop querying storage {target} and read its replacement instead.",
    "storage_type_changed": "Update decoders and encoders for storage {target} to its new type.",
}
_UNKNOWN_ACTION = "Review the {kind} change to {target} and adapt validator and miner code."


def _text(value: Any) -> str:
    """Collapse whitespace (including newlines) so values cannot break the Markdown layout."""
    return " ".join(str(value).split())


def _code(value: str) -> str:
    """Wrap ``value`` in inline code, dropping backticks that would end the span early."""
    return f"`{value.replace('`', '')}`"


def _spec(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


def _matching(value: Any, pattern: re.Pattern[str], name: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value.strip()):
        raise ValueError(f"{name} is malformed")
    return value.strip()


def _sdk_pins(values: Any) -> list[tuple[str, str | None, str]]:
    """Return ``(package, current, target)`` triples sorted by package name."""
    if values is None:
        return []
    if not isinstance(values, Mapping):
        raise ValueError("sdk_pins must be a mapping")
    pins = []
    for raw_package, spec in values.items():
        package = _matching(raw_package, _PACKAGE_RE, "sdk_pins package")
        if isinstance(spec, Mapping):
            current = spec.get("current")
            target = spec.get("target")
        else:
            current, target = None, spec
        target = _matching(target, _VERSION_RE, f"sdk_pins[{package}] target")
        if current is not None:
            current = _matching(current, _VERSION_RE, f"sdk_pins[{package}] current")
        pins.append((package, current, target))
    return sorted(pins)


def _rollback_commands(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("rollback_commands must be a sequence of strings")
    commands = []
    for index, value in enumerate(values):
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError(f"rollback_commands[{index}] must be a non-empty single-line string")
        commands.append(value.strip())
    return list(dict.fromkeys(commands))


def _coerce_change(raw: Any, index: int) -> dict[str, Any]:
    context = f"changes[{index}]"
    names = ("kind", "pallet", "item", "severity", "detail")
    if isinstance(raw, MetadataChange):
        fields = {name: getattr(raw, name) for name in names}
    elif isinstance(raw, Mapping):
        fields = {name: raw.get(name) for name in names}
    else:
        raise ValueError(f"{context} must be a MetadataChange or mapping")
    for name in ("kind", "pallet", "severity"):
        if not isinstance(fields[name], str) or not fields[name].strip():
            raise ValueError(f"{context} must have a non-empty string {name}")
    for name in ("item", "detail"):
        if fields[name] is not None and not isinstance(fields[name], str):
            raise ValueError(f"{context} {name} must be a string or None")
    return {name: _text(value) if value else None for name, value in fields.items()}


def _changes(values: Any) -> list[dict[str, Any]]:
    if values is None:
        return []
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("changes must be a sequence")
    parsed = [_coerce_change(raw, index) for index, raw in enumerate(values)]
    unique = {tuple(change.values()): change for change in parsed}
    return sorted(
        unique.values(),
        key=lambda c: (c["pallet"], c["item"] or "", c["kind"], c["severity"], c["detail"] or ""),
    )


def _change_lines(changes: list[dict[str, Any]], empty: str) -> list[str]:
    if not changes:
        return [empty]
    lines = []
    for change in changes:
        target = f"{change['pallet']}.{change['item']}" if change["item"] else change["pallet"]
        action = _ACTIONS.get(change["kind"], _UNKNOWN_ACTION)
        lines.append(f"- [ ] **{change['severity']}** {action.format(target=_code(target), kind=change['kind'])}")
        if change["detail"]:
            lines.append(f"  - {change['detail']}")
    return lines


def _code_block(commands: list[str]) -> list[str]:
    return ["```sh", *commands, "```"] if commands else []


def render_upgrade_checklist_md(
    release_info: Mapping[str, Any] | None,
    changes: Iterable[MetadataChange | Mapping[str, Any]] | None,
) -> str:
    """Render a Markdown upgrade checklist for validators and miners.

    Raises ``ValueError`` for malformed inputs; messages name the offending
    argument but never echo its value.
    """
    if release_info is None:
        release_info = {}
    if not isinstance(release_info, Mapping):
        raise ValueError("release_info must be a mapping")
    network = _matching(release_info.get("network", DEFAULT_NETWORK), _NETWORK_RE, "network")
    before = _spec(release_info.get("before_spec"), "before_spec")
    after = _spec(release_info.get("after_spec"), "after_spec")
    pins = _sdk_pins(release_info.get("sdk_pins"))
    extra_rollback = _rollback_commands(release_info.get("rollback_commands"))
    parsed = _changes(changes)
    before_label = "unknown" if before is None else str(before)
    after_label = "unknown" if after is None else str(after)

    extrinsics = [c for c in parsed if c["kind"] in _EXTRINSIC_KINDS]
    storage = [c for c in parsed if c["kind"] in _STORAGE_KINDS]
    other = [c for c in parsed if c["kind"] not in _EXTRINSIC_KINDS + _STORAGE_KINDS]
    breaking = sum(1 for c in parsed if c["severity"] == "breaking")

    lines = [
        f"# Subtensor runtime upgrade checklist: spec {before_label} -> {after_label}",
        "",
        f"- Network: {network}",
        f"- Changes: {len(parsed)} ({breaking} breaking)",
        f"- Action required: {'yes' if breaking or pins else 'no'}",
        "",
        "## Breaking extrinsics",
        "",
        *_change_lines(extrinsics, "No extrinsic changes."),
        "",
        "## Storage layout migrations",
        "",
        *_change_lines(storage, "No storage layout changes."),
    ]
    if other:
        lines += ["", "## Other runtime changes", "", *_change_lines(other, "")]

    lines += ["", "## SDK version pins", ""]
    if pins:
        lines += _code_block([f"python -m pip install {shlex.quote(f'{p}=={t}')}" for p, _, t in pins])
        lines.append("")
        for package, current, target in pins:
            source = "unpinned" if current is None else current
            lines.append(f"- [ ] Pin {_code(package)} {source} -> {target} on every validator and miner host.")
    else:
        lines.append("No SDK version pins changed.")

    rollback_commands = [f"python -m pip install {shlex.quote(f'{p}=={c}')}" for p, c, _ in pins if c is not None]
    rollback_commands += [f"python -m pip show {p}" for p, _, _ in pins]
    rollback_commands += extra_rollback
    lines += ["", "## Rollback verification", ""]
    if rollback_commands:
        lines += [*_code_block(rollback_commands), ""]
    lines += [f"- [ ] pip reports Version: {c} for {_code(p)}." for p, c, _ in pins if c is not None]
    lines += [
        f"- [ ] The on-chain runtime cannot be rolled back; the restored build must still work "
        f"against spec {after_label} on {network}.",
        "- [ ] Validators resume set_weights and miners keep serving requests on the restored build.",
    ]
    return "\n".join(lines) + "\n"
