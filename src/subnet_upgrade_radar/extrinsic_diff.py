"""Deterministic extrinsic argument signature diffing across runtime spec versions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

ARG_ADDED = "arg_added"
ARG_REMOVED = "arg_removed"
ARG_REORDERED = "arg_reordered"
ARG_RETYPED = "arg_retyped"

Signature = list[tuple[str, str]]


@dataclass(frozen=True)
class ArgChange:
    """A single argument-level difference for an extrinsic present in both runtimes.

    ``before``/``after`` hold the argument type for added/removed/retyped changes
    and the zero-based argument position for reordered changes; ``None`` marks
    the side on which the argument does not exist.
    """

    kind: str  # "arg_added" | "arg_removed" | "arg_reordered" | "arg_retyped"
    call: str
    arg: str
    before: str | None
    after: str | None
    detail: str


def _parse_arg(arg: Any, context: str) -> tuple[str, str]:
    """Accept an argument as {"name": N, "type": T} or a (name, type) pair."""
    if isinstance(arg, Mapping):
        name, type_name = arg.get("name"), arg.get("type")
    elif isinstance(arg, (list, tuple)) and len(arg) == 2:
        name, type_name = arg
    else:
        raise ValueError(f"{context}: argument must be a mapping or a (name, type) pair")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{context}: argument must have a non-empty string name")
    if not isinstance(type_name, str) or not type_name.strip():
        raise ValueError(f"{context}: argument {name.strip()} must have a non-empty string type")
    return name.strip(), type_name.strip()


def _parse_calls(calls: Any, side: str) -> dict[str, Signature]:
    """Validate a {call_name: [args...]} mapping into ordered (name, type) signatures."""
    if calls is None:
        return {}
    if not isinstance(calls, Mapping):
        raise ValueError(f"{side} calls must be a mapping of call name to argument list")
    parsed: dict[str, Signature] = {}
    for call, args in calls.items():
        if not isinstance(call, str) or not call.strip():
            raise ValueError(f"{side} calls must be keyed by non-empty string names")
        call = call.strip()
        if call in parsed:
            raise ValueError(f"{side} call {call} is defined more than once")
        if args is None:
            args = []
        if not isinstance(args, (list, tuple)):
            raise ValueError(f"{side} call {call}: arguments must be a list")
        signature = [_parse_arg(arg, f"{side} call {call}") for arg in args]
        names = [name for name, _ in signature]
        if len(set(names)) != len(names):
            raise ValueError(f"{side} call {call}: duplicate argument names")
        parsed[call] = signature
    return parsed


def _diff_call(call: str, before: Signature, after: Signature) -> list[ArgChange]:
    """List argument changes for one call whose signature exists on both sides."""
    before_types, after_types = dict(before), dict(after)
    changes: list[ArgChange] = []
    for name, type_name in before:
        if name not in after_types:
            changes.append(ArgChange(
                kind=ARG_REMOVED, call=call, arg=name, before=type_name, after=None,
                detail=f"Argument {name}: {type_name} removed from {call}.",
            ))
        elif after_types[name] != type_name:
            changes.append(ArgChange(
                kind=ARG_RETYPED, call=call, arg=name, before=type_name, after=after_types[name],
                detail=f"Argument {name} of {call} changed from {type_name} to {after_types[name]}.",
            ))
    for name, type_name in after:
        if name not in before_types:
            changes.append(ArgChange(
                kind=ARG_ADDED, call=call, arg=name, before=None, after=type_name,
                detail=f"Argument {name}: {type_name} added to {call}.",
            ))
    # Reordering is judged among arguments present on both sides, so a pure
    # insertion or removal does not flag every following argument as moved.
    before_common = [name for name, _ in before if name in after_types]
    after_common = [name for name, _ in after if name in before_types]
    after_position = {name: index for index, (name, _) in enumerate(after)}
    before_position = {name: index for index, (name, _) in enumerate(before)}
    for name, after_name in zip(before_common, after_common):
        if name != after_name:
            changes.append(ArgChange(
                kind=ARG_REORDERED, call=call, arg=name,
                before=str(before_position[name]), after=str(after_position[name]),
                detail=(
                    f"Argument {name} of {call} moved from position "
                    f"{before_position[name]} to {after_position[name]}."
                ),
            ))
    return changes


def diff_extrinsic_signatures(
    before_calls: Mapping[str, Any] | None,
    after_calls: Mapping[str, Any] | None,
) -> list[ArgChange]:
    """Compare extrinsic argument signatures between two runtime spec versions.

    Each input maps a call name (e.g. ``"SubtensorModule.add_stake"``) to its
    ordered argument list, where every argument is ``{"name": N, "type": T}``
    or a ``(name, type)`` pair. ``None`` is treated as no calls. Only calls
    present in both runtimes are compared; whole-call removal is reported by
    :func:`subnet_upgrade_radar.diff.diff_runtime_metadata`.

    Returns changes sorted by ``(call, kind, arg)`` so output is independent of
    input mapping order. Raises ``ValueError`` for malformed input.
    """
    before = _parse_calls(before_calls, "before")
    after = _parse_calls(after_calls, "after")
    changes: list[ArgChange] = []
    for call in sorted(before.keys() & after.keys()):
        changes.extend(_diff_call(call, before[call], after[call]))
    return sorted(changes, key=lambda change: (change.call, change.kind, change.arg))
