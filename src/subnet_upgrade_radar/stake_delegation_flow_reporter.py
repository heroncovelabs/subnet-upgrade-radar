"""Summarize stake delegation inflow and outflow per hotkey (stdlib only).

A *transfer record* is one move of stake onto (``inflow``) or off
(``outflow``) a delegating hotkey::

    {"hotkey": "5Fh...", "direction": "inflow", "amount": 12.5}

``hotkey``
    Required non-empty string, stripped of surrounding whitespace.  The
    key ``"validator"`` is accepted as an alternative name.
``direction``
    Required: ``"inflow"`` (stake delegated to the hotkey) or ``"outflow"``
    (stake undelegated from the hotkey).  Case and surrounding whitespace
    are ignored, as is a ``"stake_"`` prefix.  Besides ``"inflow"`` /
    ``"outflow"`` the spellings ``"in"``, ``"out"`` and ``"unstake"`` are
    accepted.  ``"direction"`` may be replaced by ``"kind"``, ``"type"`` or
    ``"action"``.
``amount``
    Required finite non-negative ``int``, ``float``, ``Decimal`` or decimal
    ``str`` (``bool`` is rejected, as are NaN and infinities).  Zero is
    accepted and counted as a no-op.  The key ``"stake"`` is accepted as an
    alternative name.
``netuid`` (optional)
    A non-negative ``int``.  It is validated and otherwise ignored: every
    subnet rolls up into the same per-hotkey totals.
``block`` (optional)
    A non-negative ``int``.  Validated and ignored: the report never depends
    on the order of the records.
``coldkey`` (optional)
    A non-empty string.  Validated and ignored.

Other keys are ignored, so raw chain records can be passed through with
their transaction hashes and the like intact.  A :class:`DelegationFlow`
instance -- or a mapping with its ``inflow`` and ``outflow`` totals, such as
one produced by ``dataclasses.asdict`` or parsed from JSON -- is accepted in
place of records and folded in with its counts (optional ``inflow_count`` /
``outflow_count``, defaulting to ``0``; ``net_flow`` and ``net_flow_count``
are checked against the totals when given).  A flow whose counts are both
zero stands for one record on each non-zero side.

:func:`report_stake_delegation_flows` (also exported as
:func:`reportStakeDelegationFlows`) folds the records into one
:class:`DelegationFlow` per hotkey, ordered by ascending hotkey:

* ``inflow`` / ``outflow`` -- the amounts delegated to and undelegated from
  the hotkey, summed with exact :class:`~decimal.Decimal` arithmetic so that
  decimal terms such as ``Decimal("0.1")`` and ``Decimal("0.2")`` total
  exactly ``Decimal("0.3")``;
* ``net_flow`` -- ``inflow - outflow``: positive when the hotkey gained
  delegated stake overall, negative when it lost delegated stake overall;
* ``inflow_count`` / ``outflow_count`` -- the number of records in each
  direction (zero-amount records included);
* ``net_flow_count`` -- ``inflow_count - outflow_count``.

A hotkey seen only in zero-amount records is reported with zero totals.  An
empty transfer sequence yields an empty list.  Records are never mutated and
the input order does not affect the result.

Everything here is pure: standard library only, no I/O, no clocks, no
randomness.  Equal inputs always produce equal reports.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

__all__ = [
    "DIRECTION_INFLOW",
    "DIRECTION_OUTFLOW",
    "FLOW_DIRECTIONS",
    "DelegationFlow",
    "reportStakeDelegationFlows",
    "report_stake_delegation_flows",
]

DIRECTION_INFLOW = "inflow"
"""Canonical name of an inflow (stake delegated to the hotkey)."""
DIRECTION_OUTFLOW = "outflow"
"""Canonical name of an outflow (stake undelegated from the hotkey)."""
FLOW_DIRECTIONS = (DIRECTION_INFLOW, DIRECTION_OUTFLOW)
"""Every canonical direction, in report order."""

_HOTKEY_KEYS = ("hotkey", "validator")
_AMOUNT_KEYS = ("amount", "stake")
_DIRECTION_KEYS = ("direction", "kind", "type", "action")
_DIRECTION_ALIASES = {
    "inflow": DIRECTION_INFLOW,
    "in": DIRECTION_INFLOW,
    "outflow": DIRECTION_OUTFLOW,
    "out": DIRECTION_OUTFLOW,
    "unstake": DIRECTION_OUTFLOW,
}


@dataclass(frozen=True)
class DelegationFlow:
    """Delegation inflow and outflow totals for one hotkey.

    Attributes:
        hotkey: Hotkey the flow belongs to.
        inflow: Total stake delegated to the hotkey (non-negative).
        outflow: Total stake undelegated from the hotkey (non-negative).
        net_flow: ``inflow - outflow``.
        inflow_count: Number of inflow transfer records.
        outflow_count: Number of outflow transfer records.
        net_flow_count: ``inflow_count - outflow_count``.
    """

    hotkey: str
    inflow: Decimal
    outflow: Decimal
    net_flow: Decimal
    inflow_count: int
    outflow_count: int
    net_flow_count: int


def _hotkey(value: Any, where: str) -> str:
    """Return ``value`` as a stripped, non-empty hotkey."""
    if not isinstance(value, str):
        raise TypeError(f"{where}: hotkey must be a string, got {type(value).__name__}")
    hotkey = value.strip()
    if not hotkey:
        raise ValueError(f"{where}: hotkey must not be empty")
    return hotkey


def _to_decimal(value: Any, where: str) -> Decimal:
    """Return ``value`` as an exact, finite Decimal."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"{where} must be an int, float, Decimal or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{where} is not a number: {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{where} must be finite, got {value!r}")
    return Decimal(value)


def _amount(value: Any, where: str) -> Decimal:
    """Return ``value`` as an exact, finite, non-negative Decimal."""
    amount = _to_decimal(value, where)
    if amount < 0:
        raise ValueError(f"{where} must be non-negative, got {value!r}")
    return amount


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where} must be non-negative, got {value!r}")
    return value


def _direction(value: Any, where: str) -> str:
    """Return the canonical direction for ``value``."""
    if not isinstance(value, str):
        raise TypeError(f"{where} must be a string, got {type(value).__name__}")
    label = value.strip().lower()
    if label.startswith("stake_"):
        label = label[len("stake_"):].strip()
    if label in _DIRECTION_ALIASES:
        return _DIRECTION_ALIASES[label]
    raise ValueError(
        f"{where} must be '{DIRECTION_INFLOW}' or '{DIRECTION_OUTFLOW}', got {value!r}"
    )


def _non_negative_int(record: Mapping[str, Any], name: str, where: str) -> None:
    """Validate ``record[name]`` as a non-negative integer when present."""
    if name not in record or record[name] is None:
        return
    value = record[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: {name} must be a non-negative integer, got {value!r}")


def _optional_coldkey(record: Mapping[str, Any], where: str) -> None:
    if "coldkey" not in record or record["coldkey"] is None:
        return
    coldkey = record["coldkey"]
    if not isinstance(coldkey, str):
        raise TypeError(f"{where}: coldkey must be a string, got {type(coldkey).__name__}")
    if not coldkey.strip():
        raise ValueError(f"{where}: coldkey must not be empty")


def _pick(record: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    """Return the first ``(key, value)`` of ``record`` whose key is in ``keys``."""
    for key in keys:
        if key in record:
            return key, record[key]
    return None


def _check_net_flow(
    net_flow: Any, inflow: Decimal, outflow: Decimal, net_flow_count: Any,
    inflow_count: int, outflow_count: int, where: str,
) -> None:
    """Validate the derived ``net_flow`` / ``net_flow_count`` fields of a flow."""
    if net_flow is not None:
        value = _to_decimal(net_flow, f"{where}.net_flow")
        if value != inflow - outflow:
            raise ValueError(f"{where}.net_flow must equal inflow - outflow, got {net_flow!r}")
    if net_flow_count is not None:
        if isinstance(net_flow_count, bool) or not isinstance(net_flow_count, int):
            raise TypeError(
                f"{where}.net_flow_count must be an integer, "
                f"got {type(net_flow_count).__name__}"
            )
        if net_flow_count != inflow_count - outflow_count:
            raise ValueError(
                f"{where}.net_flow_count must equal inflow_count - outflow_count, "
                f"got {net_flow_count}"
            )


def _normalize_flow_mapping(
    record: Mapping[str, Any], where: str
) -> list[tuple[str, str, Decimal, int]]:
    """Return the transfer totals of a mapping shaped like a :class:`DelegationFlow`."""
    _non_negative_int(record, "netuid", where)
    _non_negative_int(record, "block", where)
    _optional_coldkey(record, where)

    hotkey_field = _pick(record, _HOTKEY_KEYS)
    if hotkey_field is None:
        raise ValueError(f"{where} is missing 'hotkey'")
    key, raw_hotkey = hotkey_field
    hotkey = _hotkey(raw_hotkey, f"{where}.{key}")

    inflow = _amount(record["inflow"], f"{where}.inflow")
    outflow = _amount(record["outflow"], f"{where}.outflow")
    inflow_count = _count(record.get("inflow_count", 0), f"{where}.inflow_count")
    outflow_count = _count(record.get("outflow_count", 0), f"{where}.outflow_count")
    _check_net_flow(
        record.get("net_flow"), inflow, outflow,
        record.get("net_flow_count"), inflow_count, outflow_count, where,
    )
    inflow_slots, outflow_slots = _flow_slots(inflow, outflow, inflow_count, outflow_count)
    return [
        (hotkey, DIRECTION_INFLOW, inflow, inflow_slots),
        (hotkey, DIRECTION_OUTFLOW, outflow, outflow_slots),
    ]


def _flow_slots(
    inflow: Decimal, outflow: Decimal, inflow_count: int, outflow_count: int
) -> tuple[int, int]:
    """Return the record counts a flow's totals stand for."""
    if inflow_count == 0 and outflow_count == 0:
        # A flow with no record counts stands for a single record per non-zero
        # side, so folding a report built from single records reproduces it.
        return (1 if inflow else 0), (1 if outflow else 0)
    return inflow_count, outflow_count


def _normalize_transfer(record: Mapping[str, Any], where: str) -> tuple[str, str, Decimal]:
    """Validate one transfer record and return ``(hotkey, direction, amount)``."""
    _non_negative_int(record, "netuid", where)
    _non_negative_int(record, "block", where)
    _optional_coldkey(record, where)

    hotkey_field = _pick(record, _HOTKEY_KEYS)
    if hotkey_field is None:
        raise ValueError(f"{where} is missing 'hotkey'")
    key, raw_hotkey = hotkey_field
    hotkey = _hotkey(raw_hotkey, f"{where}.{key}")

    direction_field = _pick(record, _DIRECTION_KEYS)
    if direction_field is None:
        raise ValueError(f"{where} is missing 'direction'")
    key, raw_direction = direction_field
    direction = _direction(raw_direction, f"{where}.{key}")

    amount_field = _pick(record, _AMOUNT_KEYS)
    if amount_field is None:
        raise ValueError(f"{where} is missing 'amount'")
    key, raw_amount = amount_field
    amount = _amount(raw_amount, f"{where}.{key}")

    return hotkey, direction, amount


def _expand_flow(flow: DelegationFlow, where: str) -> list[tuple[str, str, Decimal, int]]:
    """Return the transfer totals a :class:`DelegationFlow` stands for."""
    hotkey = _hotkey(flow.hotkey, f"{where}.hotkey")
    inflow = _amount(flow.inflow, f"{where}.inflow")
    outflow = _amount(flow.outflow, f"{where}.outflow")
    inflow_count = _count(flow.inflow_count, f"{where}.inflow_count")
    outflow_count = _count(flow.outflow_count, f"{where}.outflow_count")
    _check_net_flow(
        flow.net_flow, inflow, outflow, flow.net_flow_count,
        inflow_count, outflow_count, where,
    )
    inflow_slots, outflow_slots = _flow_slots(inflow, outflow, inflow_count, outflow_count)
    return [
        (hotkey, DIRECTION_INFLOW, inflow, inflow_slots),
        (hotkey, DIRECTION_OUTFLOW, outflow, outflow_slots),
    ]


def _is_flow_mapping(record: Mapping[str, Any]) -> bool:
    """Whether ``record`` carries a flow's totals instead of a single transfer."""
    return "inflow" in record or "outflow" in record


def _records(transfers: Any) -> list[tuple[str, str, Decimal, int]]:
    """Return ``(hotkey, direction, amount, count)`` for every record in ``transfers``."""
    if isinstance(transfers, (str, bytes, bytearray, Mapping)):
        raise TypeError("transfers must be an iterable of transfer records")
    try:
        iterator = iter(transfers)
    except TypeError:
        raise TypeError(
            f"transfers must be an iterable of transfer records, got {type(transfers).__name__}"
        ) from None
    records: list[tuple[str, str, Decimal, int]] = []
    for index, record in enumerate(iterator):
        where = f"transfer {index}"
        if isinstance(record, DelegationFlow):
            records.extend(_expand_flow(record, where))
            continue
        if not isinstance(record, Mapping):
            raise TypeError(f"{where} must be a mapping, got {type(record).__name__}")
        if _is_flow_mapping(record):
            if "inflow" not in record or "outflow" not in record:
                raise ValueError(f"{where} must give both 'inflow' and 'outflow'")
            records.extend(_normalize_flow_mapping(record, where))
            continue
        hotkey, direction, amount = _normalize_transfer(record, where)
        records.append((hotkey, direction, amount, 1))
    return records


def report_stake_delegation_flows(transfers: Iterable[Any]) -> list[DelegationFlow]:
    """Summarize delegation inflow and outflow per hotkey.

    ``transfers`` is an iterable of transfer records, or of
    :class:`DelegationFlow` values; see the module docstring for the record
    shape.

    Returns one :class:`DelegationFlow` per hotkey, ordered by ascending
    hotkey, and an empty list for an empty sequence.

    Raises:
        TypeError: if ``transfers`` is not an iterable of records (a string
            or mapping is rejected), or a record has a non-string hotkey, a
            non-string direction or an amount that is not a number.
        ValueError: if a record is missing a required field, names an unknown
            direction, has an empty hotkey, carries a negative, NaN, infinite
            or unparsable amount, or has a negative or non-integer ``netuid``
            / ``block``.
    """
    totals: dict[str, tuple[Decimal, Decimal, int, int]] = {}
    for hotkey, direction, amount, count in _records(transfers):
        inflow, outflow, inflow_count, outflow_count = totals.get(
            hotkey, (Decimal(0), Decimal(0), 0, 0)
        )
        if direction == DIRECTION_INFLOW:
            totals[hotkey] = (inflow + amount, outflow, inflow_count + count, outflow_count)
        else:
            totals[hotkey] = (inflow, outflow + amount, inflow_count, outflow_count + count)
    return [
        DelegationFlow(
            hotkey=hotkey,
            inflow=inflow,
            outflow=outflow,
            net_flow=inflow - outflow,
            inflow_count=inflow_count,
            outflow_count=outflow_count,
            net_flow_count=inflow_count - outflow_count,
        )
        for hotkey, (inflow, outflow, inflow_count, outflow_count) in sorted(totals.items())
    ]


reportStakeDelegationFlows = report_stake_delegation_flows
"""Camel-case alias of :func:`report_stake_delegation_flows` (same function object)."""
