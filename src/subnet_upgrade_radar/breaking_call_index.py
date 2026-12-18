"""Detect pallet/call index shifts that break SCALE-encoded extrinsics (stdlib only).

A Substrate extrinsic encodes its call as two leading bytes: the pallet index and
the call index within that pallet. Reordering pallets in ``construct_runtime!`` or
calls in a ``#[pallet::call]`` block without pinning indices changes those bytes,
so extrinsics signed or encoded against the old runtime fail to decode or, worse,
dispatch a different call.

Metadata uses the normalized snapshot shape ``{"pallets": {name: body}}``. Each
pallet body may carry an explicit ``"index"``; otherwise it takes the previous
pallet's index plus one (starting at 0), mirroring ``construct_runtime!``. Its
``"calls"`` are a list of call names, or of ``{"name": ..., "index": ...}``
mappings; a call without an explicit index likewise follows the previous one.
"""
from __future__ import annotations

from typing import Any, Mapping

MAX_INDEX = 255  # pallet and call indices are encoded as a single u8

PALLET_INDEX_SHIFTED = "pallet_index_shifted"
CALL_INDEX_SHIFTED = "call_index_shifted"
PALLET_AND_CALL_INDEX_SHIFTED = "pallet_and_call_index_shifted"
INDEX_REUSED = "index_reused"

CallIndex = tuple[int, int]  # (pallet_index, call_index)


def _explicit_index(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_INDEX:
        raise ValueError(f"{context} index must be an integer in 0..{MAX_INDEX}")
    return value


def _next_index(previous: int | None, context: str) -> int:
    index = 0 if previous is None else previous + 1
    if index > MAX_INDEX:
        raise ValueError(f"{context} implicit index exceeds {MAX_INDEX}")
    return index


def _call_indices(pallet: str, calls: Any) -> dict[str, int]:
    """Resolve one pallet's calls to their in-pallet call indices."""
    if calls is None:
        return {}
    if not isinstance(calls, (list, tuple)):
        raise ValueError(f"pallet {pallet} calls must be a list")
    resolved: dict[str, int] = {}
    owners: dict[int, str] = {}
    previous: int | None = None
    for call in calls:
        explicit = None
        if isinstance(call, Mapping):
            name = call.get("name")
            explicit = call.get("index")
        else:
            name = call
        if not isinstance(name, str) or not name:
            raise ValueError(f"pallet {pallet} call names must be non-empty strings")
        context = f"call {pallet}.{name}"
        if name in resolved:
            raise ValueError(f"{context} is defined more than once")
        if explicit is None:
            index = _next_index(previous, context)
        else:
            index = _explicit_index(explicit, context)
        if index in owners:
            raise ValueError(f"{context} reuses call index {index} of {pallet}.{owners[index]}")
        resolved[name] = index
        owners[index] = name
        previous = index
    return resolved


def index_extrinsic_calls(metadata: Mapping[str, Any]) -> dict[str, CallIndex]:
    """Map every ``"Pallet.call"`` to its encoded ``(pallet_index, call_index)``.

    Keys are sorted. Raises ``ValueError`` on malformed metadata, duplicate names,
    out-of-range indices, or two pallets (or two calls in a pallet) sharing an index.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    pallets = metadata.get("pallets") or {}
    if not isinstance(pallets, Mapping):
        raise ValueError("metadata pallets must be a mapping")
    index: dict[str, CallIndex] = {}
    owners: dict[int, str] = {}
    previous: int | None = None
    for pallet, body in pallets.items():
        if not isinstance(pallet, str) or not pallet:
            raise ValueError("pallet names must be non-empty strings")
        body = body or {}
        if not isinstance(body, Mapping):
            raise ValueError(f"pallet {pallet} must be a mapping")
        context = f"pallet {pallet}"
        if body.get("index") is None:
            pallet_index = _next_index(previous, context)
        else:
            pallet_index = _explicit_index(body["index"], context)
        if pallet_index in owners:
            raise ValueError(f"{context} reuses pallet index {pallet_index} of {owners[pallet_index]}")
        owners[pallet_index] = pallet
        previous = pallet_index
        for call, call_index in _call_indices(pallet, body.get("calls")).items():
            index[f"{pallet}.{call}"] = (pallet_index, call_index)
    return dict(sorted(index.items()))


def _shift_kind(before: CallIndex, after: CallIndex) -> str:
    if before[0] != after[0] and before[1] != after[1]:
        return PALLET_AND_CALL_INDEX_SHIFTED
    if before[0] != after[0]:
        return PALLET_INDEX_SHIFTED
    return CALL_INDEX_SHIFTED


def find_call_index_shifts(
    before_meta: Mapping[str, Any], after_meta: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Flag calls whose encoded index changed, or whose old index now names another call.

    Each finding is ``{"kind", "pallet", "call", "before", "after", "reused_by",
    "severity", "detail"}`` where ``before``/``after`` are ``(pallet_index,
    call_index)`` pairs (``after`` is ``None`` for a removed call) and
    ``reused_by`` is the ``"Pallet.call"`` now occupying the old index, if any.
    Calls only added in ``after_meta`` are not flagged. Findings are sorted by
    pallet then call name.
    """
    before = index_extrinsic_calls(before_meta)
    after = index_extrinsic_calls(after_meta)
    after_owner = {position: name for name, position in after.items()}
    findings: list[dict[str, Any]] = []
    for name, old in before.items():
        new = after.get(name)
        if new == old:
            continue
        reused_by = after_owner.get(old)
        if new is None and reused_by is None:
            continue  # plain removals are reported by diff_runtime_metadata
        pallet, call = name.split(".", 1)
        if new is None:
            kind = INDEX_REUSED
            detail = (
                f"Extrinsic {name} was removed and its call index {old} now encodes {reused_by}; "
                "previously encoded extrinsics will dispatch the wrong call."
            )
        else:
            kind = _shift_kind(old, new)
            detail = f"Extrinsic {name} moved from call index {old} to {new}; "
            if reused_by is None:
                detail += "previously encoded extrinsics will fail to decode."
            else:
                detail += f"previously encoded extrinsics will dispatch {reused_by} instead."
        findings.append({
            "kind": kind,
            "pallet": pallet,
            "call": call,
            "before": old,
            "after": new,
            "reused_by": reused_by,
            "severity": "breaking",
            "detail": detail,
        })
    return sorted(findings, key=lambda finding: (finding["pallet"], finding["call"]))
