"""Epoch-level subnet alpha flow reconciliation (pure Python stdlib, rao ints only).

One *epoch record* describes the alpha flow of a single subnet in a single
epoch::

    {
        "netuid": 1,
        "epoch": 42,
        "alpha_out": 1000,        # alpha emitted by the subnet this epoch
        "alpha_in": 400,          # alpha recycled into this epoch's dividends
        "burned": 0,              # optional: alpha burned (removed from circulation)
        "owner_cut": 0.18,        # optional: share kept for the owner lock (0..1]
    }

All amounts are non-negative integer rao (``bool`` is rejected, as are floats
and strings) so no precision is lost in the split arithmetic.  The key
``alpha_recycled`` is accepted as an alternative name for ``alpha_in`` and
``owner_share`` for ``owner_cut``.  The owner cut is a fraction (``int``,
``float``, ``Decimal`` or decimal ``str``) within ``(0, 1]`` and defaults to
:data:`DEFAULT_OWNER_CUT`; zero is rejected.

The reconciliation of one epoch follows the flow of alpha through the subnet::

    raw_owner_cut      = floor(alpha_out * owner_cut)
    gamma_split        = floor(raw_owner_cut / 2)              # Gamma split
    owner_lock_accrual = raw_owner_cut - gamma_split           # to the owner lock
    dividends_pool     = alpha_out + alpha_in - raw_owner_cut  # to validators

The raw owner cut is withheld at the source; the Gamma split takes floor half of
it (``raw_owner_cut // 2``) and the owner lock accrual keeps the remainder, so
``gamma_split + owner_lock_accrual == raw_owner_cut`` and
``owner_lock_accrual + gamma_split + dividends_pool == alpha_out + alpha_in``.

Miners are paid from the dividends pool in proportion to their weights::

    miner_payout_i = floor(dividends_pool * weight_i / sum(weights))

The remainder ``pool - sum(miner_payouts)`` bypasses the miners and is
recycled back into subnet alpha, together with the explicit ``burned``
amount.  A caller may then route that recycled alpha into ``alpha_in`` of the
next epoch record; the audit trail is the sum of both components.

Every result is frozen and carries rao integer fields only:

* ``raw_owner_cut`` / ``owner_lock_accrual`` / ``gamma_split`` -- the owner
  lock accrual and its Gamma split;
* ``dividends_pool`` / ``miner_payouts`` / ``miner_total`` -- the validator
  dividends pool and the miner payouts paid from it;
* ``miner_recycled`` / ``burned`` / ``recycled_alpha`` -- the unconsumed
  remainder, the explicit burn and their sum;
* ``total_in`` / ``total_out`` -- ``alpha_out + alpha_in`` and the sum of the
  three destinations (owner lock accrual, Gamma split, dividends pool), always
  equal.  ``recycled_alpha = miner_recycled + burned`` is the recycled-and-
  burned audit trail and ``circulating_alpha = total_in - recycled_alpha``;
* ``locked_alpha`` / ``circulating_alpha`` -- running owner lock accrual
  (carried across a subnet's epochs in ascending epoch order) and
  ``alpha_out + alpha_in - recycled_alpha``: every unit of alpha that stayed
  in circulation because it either sits in a destination (owner lock accrual,
  Gamma split or a miner payout) or was kept in the validator dividends pool.

``weights`` defaults to an even split across :data:`DEFAULT_SLOT_COUNT`
(5) miners; a sequence of non-negative integers of any length (including an
empty or all-zero vector, which pays every miner zero) is accepted.

:func:`reconcile_epoch` reconciles one epoch, :func:`reconcile_treasury`
reconciles every record and orders the results by ascending
``(netuid, epoch)``, and :func:`summarize_recycled_alpha` returns the
per-subnet recycled and owner-lock totals.  Records are never mutated and
input order does not affect the result.  Duplicate ``(netuid, epoch)`` pairs
are rejected.

Malformed input raises ``TypeError`` (wrong container or value type, including
``bool`` amounts) or ``ValueError`` (missing keys, negative integers, an owner
cut outside ``(0, 1]``, duplicate epoch records).  Everything here is pure
standard-library arithmetic: no I/O, no clocks, no randomness.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_OWNER_CUT",
    "DEFAULT_SLOT_COUNT",
    "EpochTreasuryReconciliation",
    "RecycledAlphaSummary",
    "SubnetTreasurySummary",
    "reconcile_epoch",
    "reconcile_treasury",
    "summarize_recycled_alpha",
]

#: Share of ``alpha_out`` kept for the owner lock when a record omits ``owner_cut``.
DEFAULT_OWNER_CUT = Fraction(18, 100)

#: Number of equal miner slots used when a record omits ``weights``.
DEFAULT_SLOT_COUNT = 5

_NETUID_KEYS = ("netuid",)
_EPOCH_KEYS = ("epoch",)
_ALPHA_OUT_KEYS = ("alpha_out",)
_ALPHA_IN_KEYS = ("alpha_in", "alpha_recycled")
_BURNED_KEYS = ("burned",)
_OWNER_CUT_KEYS = ("owner_cut", "owner_share")
_WEIGHT_KEYS = ("weights", "miner_weights")
_EVEN_SLOTS = (1,) * DEFAULT_SLOT_COUNT


@dataclass(frozen=True)
class _ParsedRecord:
    """Validated scalar fields of one epoch record."""

    netuid: int
    epoch: int
    alpha_out: int
    alpha_in: int
    burned: int
    owner_cut: Fraction
    weights: tuple[int, ...]


@dataclass(frozen=True)
class EpochTreasuryReconciliation:
    """Reconciled alpha flow of one subnet for one epoch (rao integers).

    See the module docstring for the meaning of every field.
    """

    netuid: int
    epoch: int
    alpha_out: int
    alpha_in: int
    burned: int
    raw_owner_cut: int
    owner_lock_accrual: int
    gamma_split: int
    dividends_pool: int
    miner_payouts: tuple[int, ...]
    miner_total: int
    miner_recycled: int
    recycled_alpha: int
    total_in: int
    total_out: int
    locked_alpha: int
    circulating_alpha: int


@dataclass(frozen=True)
class SubnetTreasurySummary:
    """Per-subnet totals of the reconciled epochs.

    Attributes:
        netuid: Subnet identifier.
        epoch_count: Number of reconciled epochs.
        first_epoch: Smallest reconciled epoch.
        last_epoch: Largest reconciled epoch.
        alpha_out: Alpha emitted across the reconciled epochs.
        alpha_in: Alpha recycled into the reconciled epochs.
        owner_lock_accrual: Owner lock alpha accrued across the epochs.
        gamma_split: Gamma split alpha withheld across the epochs.
        dividends_pool: Validator dividends paid out across the epochs.
        miner_total: Miner payouts across the epochs.
        burned: Alpha burned across the epochs.
        recycled_alpha: Recycled alpha (miner remainder plus burn).
        circulating_alpha: Alpha still circulating, summed over the epochs:
            emitted plus recycled-in, minus recycled and burned alpha.
        locked_alpha: Owner lock accrued by the last reconciled epoch (the end
            of the window).
    """

    netuid: int
    epoch_count: int
    first_epoch: int
    last_epoch: int
    alpha_out: int
    alpha_in: int
    owner_lock_accrual: int
    gamma_split: int
    dividends_pool: int
    miner_total: int
    burned: int
    recycled_alpha: int
    circulating_alpha: int
    locked_alpha: int


@dataclass(frozen=True)
class RecycledAlphaSummary:
    """Reconciled epochs together with their per-subnet recycled-alpha totals."""

    reconciliations: tuple[EpochTreasuryReconciliation, ...]
    subnets: tuple[SubnetTreasurySummary, ...]

    @property
    def total_recycled_alpha(self) -> int:
        """Recycled alpha summed over every subnet and epoch."""
        return sum(subnet.recycled_alpha for subnet in self.subnets)

    @property
    def total_owner_lock_accrual(self) -> int:
        """Owner lock accrual summed over every subnet and epoch."""
        return sum(subnet.owner_lock_accrual for subnet in self.subnets)

    @property
    def total_gamma_split(self) -> int:
        """Gamma split summed over every subnet and epoch."""
        return sum(subnet.gamma_split for subnet in self.subnets)


def _require_int(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` if it is a plain int (not bool) >= ``minimum``, else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _owner_cut(value: Any, where: str) -> Fraction:
    """Return ``value`` as an exact Fraction within ``(0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise TypeError(
            f"{where} must be an int, float, Decimal or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{where} must be within (0, 1], got {value!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number within (0, 1], got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{where} must be a finite number within (0, 1], got {value!r}")
    share = Fraction(value)
    if not 0 < share <= 1:
        raise ValueError(f"{where} must be within (0, 1], got {value!r}")
    return share


def _parse_weights(value: Any, where: str) -> tuple[int, ...]:
    """Return ``value`` as a tuple of non-negative integer weights."""
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Sequence
    ):
        raise TypeError(
            f"{where} must be a sequence of non-negative ints, got {type(value).__name__}"
        )
    return tuple(
        _require_int(weight, f"{where}[{index}]", 0)
        for index, weight in enumerate(value)
    )


def _pick(record: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    """Return the first ``(key, value)`` of ``record`` whose key is in ``keys``."""
    for key in keys:
        if key in record:
            return key, record[key]
    return None


def _required(
    record: Mapping[str, Any], keys: tuple[str, ...], label: str, where: str
) -> tuple[str, Any]:
    field = _pick(record, keys)
    if field is None:
        raise ValueError(f"{where} is missing {label} ({' / '.join(keys)})")
    return field


def _optional(record: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    """Return the first present alias of an optional field, even when its value is ``None``."""
    return _pick(record, keys)


def _parse_record(record: Any, where: str) -> _ParsedRecord:
    """Validate one epoch record and return its normalized scalars."""
    if not isinstance(record, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(record).__name__}")

    key, raw_netuid = _required(record, _NETUID_KEYS, "netuid", where)
    netuid = _require_int(raw_netuid, f"{where}.{key}", 0)

    key, raw_epoch = _required(record, _EPOCH_KEYS, "epoch", where)
    epoch = _require_int(raw_epoch, f"{where}.{key}", 0)

    key, raw_alpha_out = _required(record, _ALPHA_OUT_KEYS, "alpha_out", where)
    alpha_out = _require_int(raw_alpha_out, f"{where}.{key}", 0)

    field = _optional(record, _ALPHA_IN_KEYS)
    if field is None:
        alpha_in = 0
    else:
        alpha_in = _require_int(field[1], f"{where}.{field[0]}", 0)

    field = _optional(record, _BURNED_KEYS)
    if field is None:
        burned = 0
    else:
        burned = _require_int(field[1], f"{where}.{field[0]}", 0)

    field = _optional(record, _OWNER_CUT_KEYS)
    if field is None:
        owner_cut = DEFAULT_OWNER_CUT
    else:
        owner_cut = _owner_cut(field[1], f"{where}.{field[0]}")

    field = _optional(record, _WEIGHT_KEYS)
    weights = _EVEN_SLOTS if field is None else _parse_weights(field[1], f"{where}.{field[0]}")

    return _ParsedRecord(
        netuid=netuid,
        epoch=epoch,
        alpha_out=alpha_out,
        alpha_in=alpha_in,
        burned=burned,
        owner_cut=owner_cut,
        weights=weights,
    )


def _miner_payouts(dividends_pool: int, weights: tuple[int, ...]) -> tuple[int, ...]:
    """Split ``dividends_pool`` over ``weights`` rounding each payout down."""
    weight_sum = sum(weights)
    if weight_sum == 0:
        return (0,) * len(weights)
    return tuple(dividends_pool * weight // weight_sum for weight in weights)


def _reconcile(record: _ParsedRecord, running_lock: int) -> EpochTreasuryReconciliation:
    """Build the reconciliation of one validated epoch.

    ``running_lock`` is the owner lock accrued before this epoch; it seeds the
    ``locked_alpha`` running total.
    """
    alpha_out = record.alpha_out
    alpha_in = record.alpha_in
    owner_cut = record.owner_cut
    raw_owner_cut = (alpha_out * owner_cut.numerator) // owner_cut.denominator
    gamma_split = raw_owner_cut // 2
    owner_lock_accrual = raw_owner_cut - gamma_split
    dividends_pool = alpha_out + alpha_in - raw_owner_cut

    payouts = _miner_payouts(dividends_pool, record.weights)
    miner_total = sum(payouts)
    miner_recycled = dividends_pool - miner_total
    recycled_alpha = miner_recycled + record.burned

    total_in = alpha_out + alpha_in
    total_out = owner_lock_accrual + gamma_split + dividends_pool
    return EpochTreasuryReconciliation(
        netuid=record.netuid,
        epoch=record.epoch,
        alpha_out=alpha_out,
        alpha_in=alpha_in,
        burned=record.burned,
        raw_owner_cut=raw_owner_cut,
        owner_lock_accrual=owner_lock_accrual,
        gamma_split=gamma_split,
        dividends_pool=dividends_pool,
        miner_payouts=payouts,
        miner_total=miner_total,
        miner_recycled=miner_recycled,
        recycled_alpha=recycled_alpha,
        total_in=total_in,
        total_out=total_out,
        locked_alpha=running_lock + owner_lock_accrual,
        circulating_alpha=total_in - recycled_alpha,
    )


def reconcile_epoch(
    record: Mapping[str, Any],
    *,
    prior_locked_alpha: int = 0,
) -> EpochTreasuryReconciliation:
    """Reconcile the alpha flow of one epoch record.

    Returns an :class:`EpochTreasuryReconciliation` whose ``locked_alpha``
    starts from ``prior_locked_alpha`` (the owner lock accrued before this
    epoch, default ``0``) and whose ``circulating_alpha`` is the alpha the
    epoch keeps circulating.  The record is never mutated.
    """
    _require_int(prior_locked_alpha, "prior_locked_alpha", 0)
    return _reconcile(_parse_record(record, "record"), running_lock=prior_locked_alpha)


def _indexed(records: Iterable[Any]) -> list[_ParsedRecord]:
    """Validate every record and return them ordered by ``(netuid, epoch)``.

    Every problem across the records is reported together: type errors, value
    errors and duplicates all surface as one ``ValueError`` listing the
    offending record indexes.
    """
    if isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError("records must be an iterable of epoch record mappings")
    try:
        iterator = iter(records)
    except TypeError:
        raise TypeError(
            f"records must be an iterable of epoch record mappings, got {type(records).__name__}"
        ) from None

    parsed: list[_ParsedRecord] = []
    problems: list[str] = []
    seen: set[tuple[int, int]] = set()
    for index, record in enumerate(iterator):
        where = f"record {index}"
        try:
            item = _parse_record(record, where)
        except (TypeError, ValueError) as error:
            problems.append(str(error))
            continue
        key = (item.netuid, item.epoch)
        if key in seen:
            problems.append(f"{where} duplicates subnet {key[0]} epoch {key[1]}")
            continue
        seen.add(key)
        parsed.append(item)

    if problems:
        raise ValueError(f"invalid epoch records: {'; '.join(problems)}")
    return sorted(parsed, key=lambda item: (item.netuid, item.epoch))


def reconcile_treasury(records: Iterable[Mapping[str, Any]]) -> list[EpochTreasuryReconciliation]:
    """Reconcile every epoch record, ordered by ascending ``(netuid, epoch)``.

    ``locked_alpha`` is a running total carried across a subnet's epochs in
    ascending epoch order; ``circulating_alpha`` is reported per epoch.

    Raises:
        TypeError: if ``records`` is not an iterable of mappings (a string or
            mapping is rejected), a record is not a mapping, a netuid / epoch
            / amount is not an int, ``owner_cut`` is not a number, or
            ``weights`` is not a sequence of ints.
        ValueError: if a record is missing ``netuid``, ``epoch`` or
            ``alpha_out``, an integer is negative, ``owner_cut`` is outside
            ``(0, 1]`` or non-finite, or two records share ``(netuid, epoch)``.
    """
    indexed = _indexed(records)

    reconciliations: list[EpochTreasuryReconciliation] = []
    running: dict[int, int] = {}
    for item in indexed:
        result = _reconcile(item, running_lock=running.get(item.netuid, 0))
        running[item.netuid] = result.locked_alpha
        reconciliations.append(result)
    return reconciliations


def _subnet_summary(
    netuid: int, reconciliations: list[EpochTreasuryReconciliation]
) -> SubnetTreasurySummary:
    """Aggregate one subnet's reconciliations into a :class:`SubnetTreasurySummary`."""
    return SubnetTreasurySummary(
        netuid=netuid,
        epoch_count=len(reconciliations),
        first_epoch=reconciliations[0].epoch,
        last_epoch=reconciliations[-1].epoch,
        alpha_out=sum(item.alpha_out for item in reconciliations),
        alpha_in=sum(item.alpha_in for item in reconciliations),
        owner_lock_accrual=sum(item.owner_lock_accrual for item in reconciliations),
        gamma_split=sum(item.gamma_split for item in reconciliations),
        dividends_pool=sum(item.dividends_pool for item in reconciliations),
        miner_total=sum(item.miner_total for item in reconciliations),
        burned=sum(item.burned for item in reconciliations),
        recycled_alpha=sum(item.recycled_alpha for item in reconciliations),
        circulating_alpha=sum(item.circulating_alpha for item in reconciliations),
        locked_alpha=reconciliations[-1].locked_alpha,
    )


def summarize_recycled_alpha(
    records: Iterable[Mapping[str, Any]],
) -> RecycledAlphaSummary:
    """Return the reconciled epochs with per-subnet recycled-alpha totals.

    ``reconciliations`` is :func:`reconcile_treasury` output; ``subnets`` holds
    one :class:`SubnetTreasurySummary` per subnet, ordered by ascending
    ``netuid``.  An empty iterable yields an empty summary.
    """
    reconciliations = reconcile_treasury(records)
    grouped: dict[int, list[EpochTreasuryReconciliation]] = {}
    for item in reconciliations:
        grouped.setdefault(item.netuid, []).append(item)
    return RecycledAlphaSummary(
        reconciliations=tuple(reconciliations),
        subnets=tuple(
            _subnet_summary(netuid, grouped[netuid]) for netuid in sorted(grouped)
        ),
    )
