"""Track per-subnet churn velocity from registration/deregistration snapshots.

A *snapshot* is one mapping describing the churn a subnet saw up to a given
epoch::

    {"netuid": 3, "epoch": 120, "registrations": 4, "deregistrations": 2}

``netuid`` and ``epoch`` are non-negative integers; ``registrations`` and
``deregistrations`` are non-negative integer counts of the events observed
since the subnet's previous snapshot (``bool`` is never accepted as an
integer).  Each ``(netuid, epoch)`` pair may appear only once.  Snapshots may
be supplied in any order; each subnet's snapshots are ordered by epoch.

For every snapshot the *velocity* is the churn per epoch over the window it
covers::

    (registrations + deregistrations) / (epoch - previous_epoch)

A subnet's first snapshot has no previous epoch and covers a single epoch.
The *trend* is the exact least-squares slope of velocity against epoch:
``"up"`` when positive, ``"down"`` when negative and ``"flat"`` when zero or
when there are fewer than two snapshots.

All arithmetic uses :class:`~fractions.Fraction`; reported numbers are
quantized half-to-even to :data:`VELOCITY_QUANTUM`.  Everything here is pure:
standard library only, no I/O, no clocks, no randomness.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from typing import Any

__all__ = [
    "TREND_DOWN",
    "TREND_FLAT",
    "TREND_UP",
    "VELOCITY_QUANTUM",
    "ChurnVelocity",
    "trackSubnetChurnVelocity",
    "track_subnet_churn_velocity",
]

TREND_UP = "up"
TREND_FLAT = "flat"
TREND_DOWN = "down"

#: Precision of every reported velocity and slope (six decimal places).
VELOCITY_QUANTUM = Decimal("0.000001")

_CONTEXT = Context(prec=60, rounding=ROUND_HALF_EVEN)
_FIELDS = ("netuid", "epoch", "registrations", "deregistrations")


def _quantize(value: Fraction) -> Decimal:
    """Return ``value`` as a Decimal rounded half-to-even to :data:`VELOCITY_QUANTUM`."""
    # A private context keeps the caller's Decimal precision from changing results.
    with localcontext(_CONTEXT):
        return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(VELOCITY_QUANTUM)


def _non_negative_int(snapshot: Mapping[str, Any], field: str, index: int) -> int:
    """Return ``snapshot[field]`` validated as a non-negative integer."""
    if field not in snapshot:
        raise ValueError(f"snapshot {index}: missing {field!r}")
    value = snapshot[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"snapshot {index}: {field} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"snapshot {index}: {field} must be non-negative, got {value}")
    return value


def _slope(points: list[tuple[int, Fraction]]) -> Fraction:
    """Return the exact least-squares slope of ``points`` (``0`` if undefined)."""
    count = len(points)
    if count < 2:
        return Fraction(0)
    mean_x = Fraction(sum(x for x, _ in points), count)
    mean_y = sum((y for _, y in points), Fraction(0)) / count
    covariance = sum(((x - mean_x) * (y - mean_y) for x, y in points), Fraction(0))
    variance = sum(((x - mean_x) ** 2 for x, _ in points), Fraction(0))
    return covariance / variance


@dataclass(frozen=True)
class ChurnVelocity:
    """Churn velocity of one subnet across its snapshots.

    Attributes:
        netuid: Subnet identifier.
        epochs: Snapshot epochs in ascending order.
        velocities: Churn per epoch for each snapshot, aligned with ``epochs``.
        registrations: Registrations summed over every snapshot.
        deregistrations: Deregistrations summed over every snapshot.
        mean_velocity: Unweighted mean of ``velocities``.
        slope: Least-squares change in velocity per epoch.
        trend: ``"up"``, ``"down"`` or ``"flat"``, from the sign of the exact slope.
    """

    netuid: int
    epochs: tuple[int, ...]
    velocities: tuple[Decimal, ...]
    registrations: int
    deregistrations: int
    mean_velocity: Decimal
    slope: Decimal
    trend: str

    @property
    def velocity_by_epoch(self) -> dict[int, Decimal]:
        """``{epoch: velocity}`` in epoch order."""
        return dict(zip(self.epochs, self.velocities))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary view of the subnet velocity."""
        return {
            "netuid": self.netuid,
            "epochs": list(self.epochs),
            "velocities": [str(velocity) for velocity in self.velocities],
            "registrations": self.registrations,
            "deregistrations": self.deregistrations,
            "mean_velocity": str(self.mean_velocity),
            "slope": str(self.slope),
            "trend": self.trend,
        }


def _subnet_velocity(netuid: int, rows: list[tuple[int, int, int]]) -> ChurnVelocity:
    """Return the :class:`ChurnVelocity` of one subnet from ``(epoch, reg, dereg)`` rows."""
    rows = sorted(rows)
    points: list[tuple[int, Fraction]] = []
    previous_epoch: int | None = None
    for epoch, registrations, deregistrations in rows:
        span = 1 if previous_epoch is None else epoch - previous_epoch
        points.append((epoch, Fraction(registrations + deregistrations, span)))
        previous_epoch = epoch
    slope = _slope(points)
    mean = sum((velocity for _, velocity in points), Fraction(0)) / len(points)
    trend = TREND_UP if slope > 0 else TREND_DOWN if slope < 0 else TREND_FLAT
    return ChurnVelocity(
        netuid=netuid,
        epochs=tuple(epoch for epoch, _ in points),
        velocities=tuple(_quantize(velocity) for _, velocity in points),
        registrations=sum(row[1] for row in rows),
        deregistrations=sum(row[2] for row in rows),
        mean_velocity=_quantize(mean),
        slope=_quantize(slope),
        trend=trend,
    )


def trackSubnetChurnVelocity(snapshots: Iterable[Mapping[str, Any]]) -> tuple[ChurnVelocity, ...]:
    """Return one :class:`ChurnVelocity` per subnet, in ascending netuid order.

    See the module docstring for the snapshot shape and the velocity and trend
    definitions.  An empty iterable yields an empty tuple.

    Raises:
        TypeError: if ``snapshots`` is not an iterable of mappings or a field
            is not an integer.
        ValueError: if a field is missing or negative, or a ``(netuid, epoch)``
            pair appears more than once.
    """
    if isinstance(snapshots, (str, bytes, bytearray, Mapping)) or not isinstance(snapshots, Iterable):
        raise TypeError("snapshots must be an iterable of snapshot mappings")
    by_subnet: dict[int, dict[int, tuple[int, int, int]]] = {}
    for index, snapshot in enumerate(snapshots):
        if not isinstance(snapshot, Mapping):
            raise TypeError(f"snapshot {index} must be a mapping")
        netuid, epoch, registrations, deregistrations = (
            _non_negative_int(snapshot, field, index) for field in _FIELDS
        )
        rows = by_subnet.setdefault(netuid, {})
        if epoch in rows:
            raise ValueError(f"snapshot {index}: netuid {netuid} epoch {epoch} appears more than once")
        rows[epoch] = (epoch, registrations, deregistrations)
    return tuple(
        _subnet_velocity(netuid, list(by_subnet[netuid].values())) for netuid in sorted(by_subnet)
    )


#: Snake-case alias for :func:`trackSubnetChurnVelocity`.
track_subnet_churn_velocity = trackSubnetChurnVelocity
