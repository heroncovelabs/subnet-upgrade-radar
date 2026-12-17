"""Deterministic verification of multi-subnet workflow receipt chains.

A receipt chain is an ordered sequence of step receipts. Each step is a mapping:

* ``step_id`` (non-empty ``str``): unique identifier of the step.
* ``subnet`` (non-negative ``int``): netuid of the subnet that executed the step.
* ``parent`` (``str`` or ``None``): ``step_id`` of an earlier step, ``None`` for a root.
* ``input_digest`` / ``output_digest`` (64-char lowercase hex): SHA-256 of the
  canonical JSON encoding of the step input / output.
* ``timestamp`` (finite ``int``/``float``): must never decrease along the chain.
* ``cost`` (finite, non-negative ``int``/``float``).
* ``input`` / ``output`` (optional): payloads; when present, their canonical JSON
  digest must equal the declared digest.

A child step's ``input_digest`` must equal its parent's ``output_digest``.
Error messages reference only step positions, ids and field names, never payload
contents, so secrets carried in payloads are not echoed back.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ReceiptChainResult:
    """Outcome of :func:`verify_receipt_chain`.

    ``chain_digest`` is the SHA-256 of the canonical JSON of every step's
    ``[step_id, subnet, parent, input_digest, output_digest]`` and is only set
    when the chain is valid.
    """

    valid: bool
    errors: tuple[str, ...]
    step_count: int
    total_cost: float
    subnets: tuple[int, ...]
    chain_digest: str | None


def canonical_json_digest(value: Any) -> str:
    """Return the SHA-256 hex digest of ``value`` encoded as canonical JSON.

    Canonical JSON uses sorted keys, no insignificant whitespace, ASCII-only
    output and rejects NaN/Infinity. Raises ``TypeError``/``ValueError`` for
    values that are not JSON-serializable.
    """
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and _HEX_DIGEST.fullmatch(value) is not None


def verify_receipt_chain(steps: Any) -> ReceiptChainResult:
    """Verify a receipt chain and return a :class:`ReceiptChainResult`.

    Never raises: malformed input (non-sequence, non-mapping steps, missing or
    mistyped fields) is reported through ``errors``. Errors are listed in step
    order, so identical input always yields an identical result.
    """
    if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
        return ReceiptChainResult(False, ("steps must be a sequence of mappings",), 0, 0.0, (), None)
    if not steps:
        return ReceiptChainResult(False, ("receipt chain is empty",), 0, 0.0, (), None)

    errors: list[str] = []
    output_by_id: dict[str, str | None] = {}
    subnets: set[int] = set()
    total_cost = 0.0
    last_timestamp: float | None = None
    links: list[list[Any]] = []

    for index, step in enumerate(steps):
        where = f"step[{index}]"
        if not isinstance(step, Mapping):
            errors.append(f"{where}: step must be a mapping")
            continue

        step_id = step.get("step_id")
        if not isinstance(step_id, str) or not step_id:
            errors.append(f"{where}: step_id must be a non-empty string")
            step_id = None
        else:
            where = f"step[{index}] ({step_id!r})"
            if step_id in output_by_id:
                errors.append(f"{where}: duplicate step_id")

        subnet = step.get("subnet")
        if isinstance(subnet, int) and not isinstance(subnet, bool) and subnet >= 0:
            subnets.add(subnet)
        else:
            errors.append(f"{where}: subnet must be a non-negative integer")

        digests: dict[str, str | None] = {}
        for kind in ("input", "output"):
            field = f"{kind}_digest"
            declared = step.get(field)
            if not _is_digest(declared):
                errors.append(f"{where}: {field} must be a 64-char lowercase hex SHA-256")
                digests[kind] = None
                continue
            digests[kind] = declared
            if kind in step:
                try:
                    actual = canonical_json_digest(step[kind])
                except (TypeError, ValueError):
                    errors.append(f"{where}: {kind} payload is not canonical-JSON serializable")
                    continue
                if actual != declared:
                    errors.append(f"{where}: {field} does not match canonical JSON of {kind}")

        parent = step.get("parent")
        if parent is not None:
            if not isinstance(parent, str) or parent not in output_by_id:
                errors.append(f"{where}: parent must reference an earlier step_id")
            else:
                parent_output = output_by_id[parent]
                if (
                    parent_output is not None
                    and digests["input"] is not None
                    and digests["input"] != parent_output
                ):
                    errors.append(f"{where}: input_digest does not match parent output_digest")

        timestamp = step.get("timestamp")
        if not _is_number(timestamp):
            errors.append(f"{where}: timestamp must be a finite number")
        else:
            if last_timestamp is not None and timestamp < last_timestamp:
                errors.append(f"{where}: timestamp decreases from previous step")
            last_timestamp = timestamp

        cost = step.get("cost")
        if not _is_number(cost) or cost < 0:
            errors.append(f"{where}: cost must be a finite non-negative number")
        else:
            total_cost += cost

        if step_id is not None and step_id not in output_by_id:
            output_by_id[step_id] = digests["output"]
        links.append([step_id, subnet, parent, digests["input"], digests["output"]])

    valid = not errors
    return ReceiptChainResult(
        valid=valid,
        errors=tuple(errors),
        step_count=len(steps),
        total_cost=float(total_cost),
        subnets=tuple(sorted(subnets)),
        chain_digest=canonical_json_digest(links) if valid else None,
    )
