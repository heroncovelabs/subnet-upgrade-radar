"""Track subnet registration and deregistration churn across snapshots.

A *snapshot* is one observation of the registered neurons on each subnet: a
mapping of ``netuid`` to an iterable of registrant hotkeys, for example
``{1: ["5Fa", "5Fb"], 3: ["5Fc"]}``.  A snapshot may also be an envelope that
carries that mapping under ``"subnets"`` (other envelope keys such as
``"block"`` are ignored).  Netuids are non-negative integers (decimal digit
strings are accepted); hotkeys are non-empty strings and are stripped of
surrounding whitespace.  A subnet missing from a snapshot has no registrants
in that snapshot.

:func:`trackSubnetRegistrationChurn` walks the snapshots in the order given --
that order is the timeline and is never re-sorted -- and compares each
snapshot with the one before it.  For every subnet seen in any snapshot it
reports:

* ``registrations`` -- hotkeys present in a snapshot but not in the one
  before it, summed over every transition;
* ``deregistrations`` -- hotkeys present in a snapshot but gone in the next;
* ``net_change`` -- ``final_count - initial_count``, which always equals
  ``registrations - deregistrations``;
* ``churn_rate`` -- ``(registrations + deregistrations)`` divided by the sum,
  over every transition, of the hotkeys present on either side of it.  The
  rate lies in ``[0, 1]``: ``0`` when membership never changes and ``1`` when
  every transition fully replaces the registrants.  It is ``0`` when there is
  nothing to compare, and is quantized half-to-even to :data:`RATE_QUANTUM`.

The :class:`RegistrationChurnReport` lists subnets in ascending netuid order
and carries the same totals and rate for all subnets combined.

Everything here is pure: standard library only, no I/O, no clocks, no
randomness.  Equal inputs always produce equal reports.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any

__all__ = [
    "RATE_QUANTUM",
    "RegistrationChurnReport",
    "SubnetChurn",
    "trackSubnetRegistrationChurn",
    "track_subnet_registration_churn",
]

#: Precision of every reported churn rate (six decimal places).
RATE_QUANTUM = Decimal("0.000001")

_ENVELOPE_KEY = "subnets"
_RATE_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)


def _netuid(key: Any, index: int) -> int:
    """Return ``key`` as a non-negative integer netuid."""
    if isinstance(key, bool):
        raise TypeError(f"snapshot {index}: netuid must be an int, got bool")
    if isinstance(key, str) and key.strip().isdecimal():
        key = int(key.strip())
    if not isinstance(key, int):
        raise TypeError(f"snapshot {index}: netuid must be an int, got {key!r}")
    if key < 0:
        raise ValueError(f"snapshot {index}: netuid must be non-negative, got {key}")
    return key


def _hotkeys(raw: Any, index: int, netuid: int) -> frozenset[str]:
    """Return the registrant hotkeys of one subnet in one snapshot."""
    where = f"snapshot {index} subnet {netuid}"
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError(f"{where}: registrants must be an iterable of hotkey strings")
    hotkeys: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"{where}: hotkeys must be strings, got {type(item).__name__}")
        hotkey = item.strip()
        if not hotkey:
            raise ValueError(f"{where}: hotkeys must not be empty")
        if hotkey in hotkeys:
            raise ValueError(f"{where}: hotkey {hotkey!r} is registered more than once")
        hotkeys.add(hotkey)
    return frozenset(hotkeys)


def _normalize_snapshot(snapshot: Any, index: int) -> dict[int, frozenset[str]]:
    """Return ``{netuid: hotkeys}`` for one raw snapshot."""
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"snapshot {index} must be a mapping of netuid to hotkeys")
    if _ENVELOPE_KEY in snapshot:
        snapshot = snapshot[_ENVELOPE_KEY]
        if not isinstance(snapshot, Mapping):
            raise TypeError(f"snapshot {index}: {_ENVELOPE_KEY!r} must be a mapping")
    result: dict[int, frozenset[str]] = {}
    for key, registrants in snapshot.items():
        netuid = _netuid(key, index)
        if netuid in result:
            raise ValueError(f"snapshot {index} lists netuid {netuid} more than once")
        result[netuid] = _hotkeys(registrants, index, netuid)
    return result


def _rate(events: int, exposure: int) -> Decimal:
    """Return ``events / exposure`` quantized to :data:`RATE_QUANTUM` (``0`` if empty)."""
    # A private context keeps the caller's Decimal precision from changing results.
    with localcontext(_RATE_CONTEXT):
        if exposure == 0:
            return Decimal(0).quantize(RATE_QUANTUM)
        return (Decimal(events) / Decimal(exposure)).quantize(RATE_QUANTUM)


@dataclass(frozen=True)
class SubnetChurn:
    """Registration churn statistics for one subnet across all snapshots.

    Attributes:
        netuid: Subnet identifier.
        initial_count: Registrants in the first snapshot.
        final_count: Registrants in the last snapshot.
        registrations: Hotkeys that appeared, summed over every transition.
        deregistrations: Hotkeys that disappeared, summed over every transition.
        net_change: ``final_count - initial_count``.
        churn_rate: ``(registrations + deregistrations)`` over the hotkeys
            present on either side of each transition, in ``[0, 1]``.
    """

    netuid: int
    initial_count: int
    final_count: int
    registrations: int
    deregistrations: int
    net_change: int
    churn_rate: Decimal

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary view of the subnet statistics."""
        return {
            "netuid": self.netuid,
            "initial_count": self.initial_count,
            "final_count": self.final_count,
            "registrations": self.registrations,
            "deregistrations": self.deregistrations,
            "net_change": self.net_change,
            "churn_rate": str(self.churn_rate),
        }


@dataclass(frozen=True)
class RegistrationChurnReport:
    """Result of :func:`trackSubnetRegistrationChurn`.

    Attributes:
        snapshot_count: Number of snapshots compared.
        transition_count: Number of adjacent snapshot pairs.
        subnets: One :class:`SubnetChurn` per subnet, in ascending netuid order.
        total_registrations: Sum of ``registrations`` over every subnet.
        total_deregistrations: Sum of ``deregistrations`` over every subnet.
        net_change: Sum of ``net_change`` over every subnet.
        churn_rate: Churn rate of all subnets combined.
    """

    snapshot_count: int
    transition_count: int
    subnets: tuple[SubnetChurn, ...]
    total_registrations: int
    total_deregistrations: int
    net_change: int
    churn_rate: Decimal

    def subnet(self, netuid: int) -> SubnetChurn | None:
        """Return the statistics for ``netuid``, or ``None`` if never seen."""
        for entry in self.subnets:
            if entry.netuid == netuid:
                return entry
        return None

    @property
    def churn_rates(self) -> dict[int, Decimal]:
        """``{netuid: churn_rate}`` in netuid order."""
        return {entry.netuid: entry.churn_rate for entry in self.subnets}

    @property
    def net_changes(self) -> dict[int, int]:
        """``{netuid: net_change}`` in netuid order."""
        return {entry.netuid: entry.net_change for entry in self.subnets}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary view of the report."""
        return {
            "snapshot_count": self.snapshot_count,
            "transition_count": self.transition_count,
            "subnets": [entry.to_dict() for entry in self.subnets],
            "total_registrations": self.total_registrations,
            "total_deregistrations": self.total_deregistrations,
            "net_change": self.net_change,
            "churn_rate": str(self.churn_rate),
        }


def _subnet_churn(netuid: int, history: list[frozenset[str]]) -> tuple[SubnetChurn, int]:
    """Return the churn statistics of one subnet and its transition exposure."""
    registrations = 0
    deregistrations = 0
    exposure = 0
    for before, after in zip(history, history[1:]):
        registrations += len(after - before)
        deregistrations += len(before - after)
        exposure += len(before | after)
    initial_count = len(history[0])
    final_count = len(history[-1])
    entry = SubnetChurn(
        netuid=netuid,
        initial_count=initial_count,
        final_count=final_count,
        registrations=registrations,
        deregistrations=deregistrations,
        net_change=final_count - initial_count,
        churn_rate=_rate(registrations + deregistrations, exposure),
    )
    return entry, exposure


def trackSubnetRegistrationChurn(snapshots: Iterable[Any]) -> RegistrationChurnReport:
    """Track registration churn per subnet across an ordered sequence of snapshots.

    ``snapshots`` is an iterable of snapshots in timeline order; see the module
    docstring for the accepted snapshot shape.

    Raises:
        TypeError: if ``snapshots`` is not an iterable of mappings, a netuid is
            not an integer, or registrants are not an iterable of strings.
        ValueError: if a netuid is negative or repeated within a snapshot, or a
            hotkey is empty or repeated within one subnet of a snapshot.
    """
    if isinstance(snapshots, (str, bytes, bytearray, Mapping)) or not isinstance(snapshots, Iterable):
        raise TypeError("snapshots must be an iterable of snapshot mappings")
    normalized = [_normalize_snapshot(snapshot, index) for index, snapshot in enumerate(snapshots)]
    netuids = sorted({netuid for snapshot in normalized for netuid in snapshot})

    entries: list[SubnetChurn] = []
    total_exposure = 0
    for netuid in netuids:
        history = [snapshot.get(netuid, frozenset()) for snapshot in normalized]
        entry, exposure = _subnet_churn(netuid, history)
        entries.append(entry)
        total_exposure += exposure

    total_registrations = sum(entry.registrations for entry in entries)
    total_deregistrations = sum(entry.deregistrations for entry in entries)
    return RegistrationChurnReport(
        snapshot_count=len(normalized),
        transition_count=max(len(normalized) - 1, 0),
        subnets=tuple(entries),
        total_registrations=total_registrations,
        total_deregistrations=total_deregistrations,
        net_change=sum(entry.net_change for entry in entries),
        churn_rate=_rate(total_registrations + total_deregistrations, total_exposure),
    )


#: Snake-case alias for :func:`trackSubnetRegistrationChurn`.
track_subnet_registration_churn = trackSubnetRegistrationChurn
