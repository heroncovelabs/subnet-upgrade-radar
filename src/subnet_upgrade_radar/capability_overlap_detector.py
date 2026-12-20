"""Detect overlapping capability sets across Bittensor subnets (stdlib only).

A subnet advertises the set of capability ids it offers (for example
``"inference"`` or ``"agents"``). When several subnets claim the same
capability they compete on the same layer of the stack; this module measures
how much any pair of subnets overlaps so the densest overlap can be reviewed
first.

:func:`detect_capability_overlaps` takes any iterable of ``(netuid,
capabilities)`` pairs, normalises the capability ids and returns a
:class:`CapabilityOverlapReport` containing:

* ``subnets`` -- the normalised :class:`SubnetCapabilities` sorted by netuid;
* ``overlaps`` -- one :class:`CapabilityOverlap` per unordered pair of subnets
  whose capability sets intersect, with the shared capability names, the
  intersection and union counts, and the Jaccard overlap coefficient
  ``|A & B| / |A | B|`` rounded to four decimals;
* ``ranked`` -- the same overlaps in report order: highest coefficient first,
  then more shared capabilities, then the lower ``(netuid_a, netuid_b)`` pair.

The analysis is deliberately pure and deterministic: the standard library is
the only dependency, the clock and hash seed are never consulted, subnets are
ordered by ascending netuid and shared capabilities are sorted lexically, so
the report is identical regardless of input order or re-run.

Malformed input raises ``TypeError`` or ``ValueError`` with a clear message.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "MAX_NETUID",
    "OVERLAP_PRECISION",
    "CapabilityOverlap",
    "CapabilityOverlapReport",
    "SubnetCapabilities",
    "detectCapabilityOverlaps",
    "detect_capability_overlaps",
]

#: Largest netuid representable on-chain (u16).
MAX_NETUID = 65535
#: Decimal digits kept for overlap coefficients.
OVERLAP_PRECISION = 4


def _require_netuid(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: netuid must be an integer, got {type(value).__name__}")
    if value < 0 or value > MAX_NETUID:
        raise ValueError(f"{where}: netuid must be between 0 and {MAX_NETUID}, got {value}")
    return value


def _normalize_capability(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where}: capability must be a string, got {type(value).__name__}")
    text = value.strip().lower()
    if not text:
        raise ValueError(f"{where}: capability must be a non-empty string")
    return text


def _normalize_capabilities(value: object, where: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated, lower-cased capability ids."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{where}: capabilities must be an iterable of strings")
    return tuple(sorted({_normalize_capability(item, where) for item in value}))


@dataclass(frozen=True)
class SubnetCapabilities:
    """One subnet and the normalised capability ids it advertises."""

    netuid: int
    capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        netuid = _require_netuid(self.netuid, "SubnetCapabilities")
        object.__setattr__(self, "netuid", netuid)
        normalized = _normalize_capabilities(self.capabilities, f"subnet {netuid}")
        object.__setattr__(self, "capabilities", normalized)


@dataclass(frozen=True)
class CapabilityOverlap:
    """Pairwise overlap between two subnets' capability sets.

    Attributes:
        netuid_a: Lower netuid of the pair.
        netuid_b: Higher netuid of the pair.
        shared: Capability ids offered by both subnets, in lexical order.
        intersection_size: ``len(shared)``.
        union_size: Number of distinct capability ids offered by either subnet.
        coefficient: Jaccard overlap coefficient ``intersection_size / union_size``
            rounded to :data:`OVERLAP_PRECISION` decimals.
    """

    netuid_a: int
    netuid_b: int
    shared: tuple[str, ...] = ()
    intersection_size: int = 0
    union_size: int = 0
    coefficient: float = 0.0

    def to_dict(self) -> dict:
        return {
            "netuid_a": self.netuid_a,
            "netuid_b": self.netuid_b,
            "shared": list(self.shared),
            "intersection_size": self.intersection_size,
            "union_size": self.union_size,
            "coefficient": self.coefficient,
        }


@dataclass(frozen=True)
class CapabilityOverlapReport:
    """Deterministic ranked report of overlapping subnet capability sets."""

    subnets: tuple[SubnetCapabilities, ...] = ()
    overlaps: tuple[CapabilityOverlap, ...] = ()
    ranked: tuple[CapabilityOverlap, ...] = field(default_factory=tuple)

    @property
    def pairs_checked(self) -> int:
        """Number of unordered subnet pairs examined."""
        count = len(self.subnets)
        return count * (count - 1) // 2

    @property
    def has_overlaps(self) -> bool:
        return bool(self.overlaps)

    @property
    def top_overlap(self) -> CapabilityOverlap | None:
        """Highest-ranked overlap, or ``None`` when no pair overlaps."""
        return self.ranked[0] if self.ranked else None

    def overlap_for(self, netuid_a: int, netuid_b: int) -> CapabilityOverlap | None:
        """Return the overlap for an unordered pair of netuids, or ``None``."""
        if netuid_a == netuid_b:
            return None
        low, high = (netuid_a, netuid_b) if netuid_a < netuid_b else (netuid_b, netuid_a)
        for overlap in self.overlaps:
            if overlap.netuid_a == low and overlap.netuid_b == high:
                return overlap
        return None

    def to_dict(self) -> dict:
        return {
            "subnets": [
                {"netuid": subnet.netuid, "capabilities": list(subnet.capabilities)}
                for subnet in self.subnets
            ],
            "overlaps": [overlap.to_dict() for overlap in self.overlaps],
            "ranked": [overlap.to_dict() for overlap in self.ranked],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def _coerce_subnets(capabilities: Iterable[object]) -> tuple[SubnetCapabilities, ...]:
    """Validate ``capabilities`` and return subnets sorted by netuid.

    Each item is either a :class:`SubnetCapabilities`, a ``(netuid,
    capabilities)`` pair, or a mapping with ``netuid`` and ``capabilities``
    keys. Duplicate netuids are rejected.
    """
    if isinstance(capabilities, (str, bytes, Mapping)):
        raise TypeError("capabilities must be an iterable of subnets")
    try:
        items = list(capabilities)
    except TypeError as exc:
        raise TypeError("capabilities must be an iterable of subnets") from exc

    parsed: list[SubnetCapabilities] = []
    seen: set[int] = set()
    for position, item in enumerate(items):
        where = f"subnet[{position}]"
        if isinstance(item, SubnetCapabilities):
            subnet = item
        elif isinstance(item, Mapping):
            missing = [key for key in ("netuid", "capabilities") if key not in item]
            if missing:
                raise ValueError(f"{where}: missing required key {missing[0]!r}")
            netuid = _require_netuid(item["netuid"], where)
            subnet = SubnetCapabilities(netuid, _normalize_capabilities(item["capabilities"], where))
        elif isinstance(item, tuple) and len(item) == 2:
            netuid = _require_netuid(item[0], where)
            subnet = SubnetCapabilities(netuid, _normalize_capabilities(item[1], where))
        else:
            raise TypeError(
                f"{where}: expected (netuid, capabilities) pair or mapping, "
                f"got {type(item).__name__}"
            )
        if subnet.netuid in seen:
            raise ValueError(f"duplicate netuid {subnet.netuid}")
        seen.add(subnet.netuid)
        parsed.append(subnet)
    return tuple(sorted(parsed, key=lambda subnet: subnet.netuid))


def _pair_overlap(left: SubnetCapabilities, right: SubnetCapabilities) -> CapabilityOverlap | None:
    shared = tuple(sorted(set(left.capabilities) & set(right.capabilities)))
    if not shared:
        return None
    union_size = len(set(left.capabilities) | set(right.capabilities))
    coefficient = round(len(shared) / union_size, OVERLAP_PRECISION)
    return CapabilityOverlap(
        netuid_a=left.netuid,
        netuid_b=right.netuid,
        shared=shared,
        intersection_size=len(shared),
        union_size=union_size,
        coefficient=coefficient,
    )


def _rank_key(overlap: CapabilityOverlap) -> tuple:
    return (-overlap.coefficient, -overlap.intersection_size, overlap.netuid_a, overlap.netuid_b)


def detect_capability_overlaps(
    capabilities: Iterable[object],
) -> CapabilityOverlapReport:
    """Detect overlapping capability sets across subnets.

    ``capabilities`` is an iterable of :class:`SubnetCapabilities`, ``(netuid,
    capabilities)`` pairs or mappings with ``netuid`` and ``capabilities`` keys.
    Subnets that share no capability with any other subnet do not appear in the
    overlaps; they are still listed in ``report.subnets``.

    Raises ``TypeError`` for values of the wrong type and ``ValueError`` for
    out-of-range netuids, blank capability ids, missing keys or duplicate
    netuids.
    """
    subnets = _coerce_subnets(capabilities)
    overlaps: list[CapabilityOverlap] = []
    for index, left in enumerate(subnets):
        for right in subnets[index + 1 :]:
            overlap = _pair_overlap(left, right)
            if overlap is not None:
                overlaps.append(overlap)
    ranked = tuple(sorted(overlaps, key=_rank_key))
    return CapabilityOverlapReport(
        subnets=subnets,
        overlaps=tuple(overlaps),
        ranked=ranked,
    )


#: Camel-case alias of :func:`detect_capability_overlaps`.
detectCapabilityOverlaps = detect_capability_overlaps
