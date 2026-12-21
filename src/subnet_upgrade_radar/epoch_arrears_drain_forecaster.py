"""Per-UID miner arrears-drain forecasting across subnet epochs (stdlib only).

Each miner UID carries an *arrears* balance: alpha it is currently owed.
Every epoch the miner pool pays ``pool_alpha_per_epoch`` towards that balance
while the miner keeps earning ``accrual_alpha_per_epoch`` of new alpha that is
added to it.  The balance therefore changes by the *net drain*
``pool_alpha_per_epoch - accrual_alpha_per_epoch`` per epoch, and the number
of whole epochs until it reaches zero is ``ceil(owed_alpha / net_drain)``.

Each forecast is classified with one of these statuses:

* ``"settled"`` -- nothing is owed; zero epochs to go, ETA is now;
* ``"draining"`` -- the net drain is positive, so the balance reaches zero;
* ``"stalled"`` -- the pool exactly matches accrual, so the balance never moves;
* ``"growing"`` -- accrual outpaces the pool, so the balance only grows.

Only ``"settled"`` and ``"draining"`` forecasts carry ``epochs_to_zero`` and
ETA values; the others report ``None`` for them.

Alpha amounts are ``int``, ``Decimal`` or decimal ``str`` values that must be
finite and non-negative; ``float`` is rejected because its binary form is not
exact and ``bool`` is never accepted as a number.  Epoch counts are computed
with exact :class:`~fractions.Fraction` arithmetic, so neither float rounding
nor the caller's Decimal context can change a result.  The input is never
mutated and output is ordered by increasing UID.

The Ormas team.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_BLOCKS_PER_EPOCH",
    "DEFAULT_BLOCK_TIME_S",
    "STATUSES",
    "STATUS_DRAINING",
    "STATUS_GROWING",
    "STATUS_SETTLED",
    "STATUS_STALLED",
    "DrainForecast",
    "MinerArrears",
    "forecast_arrears_drain",
    "forecast_uid_drain",
]

STATUS_SETTLED = "settled"
STATUS_DRAINING = "draining"
STATUS_STALLED = "stalled"
STATUS_GROWING = "growing"

STATUSES = (STATUS_SETTLED, STATUS_DRAINING, STATUS_STALLED, STATUS_GROWING)
"""Every forecast status, from best to worst outlook."""

DEFAULT_BLOCKS_PER_EPOCH = 360
"""Default epoch length in blocks (the common subnet tempo)."""

DEFAULT_BLOCK_TIME_S = 12
"""Default seconds per block."""

_MINER_KEYS = ("uid", "owed_alpha", "pool_alpha_per_epoch", "accrual_alpha_per_epoch")


def _non_negative_int(value: Any, field: str) -> int:
    """Return ``value`` as a non-negative int, rejecting ``bool``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _positive_int(value: Any, field: str) -> int:
    """Return ``value`` as a strictly positive int, rejecting ``bool``."""
    result = _non_negative_int(value, field)
    if result == 0:
        raise ValueError(f"{field} must be > 0, got 0")
    return result


def _alpha(value: Any, field: str) -> Decimal:
    """Coerce ``int``, ``Decimal`` or decimal ``str`` to a finite, non-negative Decimal."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an int, Decimal or str, got bool")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        raise TypeError(f"{field} must be an int, Decimal or str, got {type(value).__name__}")
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return result


def _utc(value: Any) -> datetime:
    """Return a timezone-aware ``datetime`` converted to UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"now_utc must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class MinerArrears:
    """Current arrears position of one miner UID.

    Attributes:
        uid: Miner UID on the subnet (non-negative int).
        owed_alpha: Alpha currently owed to the miner.
        pool_alpha_per_epoch: Alpha the miner pool pays towards the arrears
            each epoch.
        accrual_alpha_per_epoch: Newly earned alpha added to the arrears each
            epoch.

    Alpha amounts accept ``int``, ``Decimal`` or decimal ``str`` and are
    stored as non-negative finite Decimals.
    """

    uid: int
    owed_alpha: Decimal
    pool_alpha_per_epoch: Decimal
    accrual_alpha_per_epoch: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "uid", _non_negative_int(self.uid, "uid"))
        for name in _MINER_KEYS[1:]:
            object.__setattr__(self, name, _alpha(getattr(self, name), name))

    @property
    def net_drain_per_epoch(self) -> Decimal:
        """Alpha removed from the arrears per epoch (negative when growing)."""
        return self.pool_alpha_per_epoch - self.accrual_alpha_per_epoch


@dataclass(frozen=True)
class DrainForecast:
    """Arrears-drain forecast for one miner UID.

    Attributes:
        uid: Miner UID on the subnet.
        status: One of :data:`STATUSES`.
        owed_alpha: Alpha owed at forecast time.
        net_drain_per_epoch: ``pool - accrual`` alpha per epoch.
        epochs_to_zero: Whole epochs until the arrears reach zero, or ``None``
            when they never do.
        eta_blocks: Blocks until the arrears reach zero, or ``None``.
        eta_block: Block height at which the arrears reach zero, or ``None``.
        eta_seconds: Seconds until the arrears reach zero, or ``None``.
        eta_utc: ISO-8601 UTC time the arrears reach zero; ``None`` when they
            never do or no ``now_utc`` was supplied.
    """

    uid: int
    status: str
    owed_alpha: Decimal
    net_drain_per_epoch: Decimal
    epochs_to_zero: int | None
    eta_blocks: int | None
    eta_block: int | None
    eta_seconds: int | None
    eta_utc: str | None

    @property
    def drains(self) -> bool:
        """``True`` when the arrears reach zero in finite time."""
        return self.epochs_to_zero is not None


def _epochs_to_zero(miner: MinerArrears) -> tuple[str, int | None]:
    """Return ``(status, epochs_to_zero)`` using exact rational arithmetic."""
    if miner.owed_alpha == 0:
        return STATUS_SETTLED, 0
    net_drain = Fraction(miner.pool_alpha_per_epoch) - Fraction(miner.accrual_alpha_per_epoch)
    if net_drain > 0:
        return STATUS_DRAINING, math.ceil(Fraction(miner.owed_alpha) / net_drain)
    if net_drain == 0:
        return STATUS_STALLED, None
    return STATUS_GROWING, None


def forecast_uid_drain(
    miner: MinerArrears,
    *,
    current_block: int,
    blocks_per_epoch: int = DEFAULT_BLOCKS_PER_EPOCH,
    block_time_s: int = DEFAULT_BLOCK_TIME_S,
    now_utc: datetime | None = None,
) -> DrainForecast:
    """Forecast when one miner's arrears drain to zero.

    Args:
        miner: The UID's arrears position.
        current_block: Current block height (non-negative int).
        blocks_per_epoch: Epoch length in blocks (positive int).
        block_time_s: Seconds per block (positive int).
        now_utc: Optional timezone-aware time of ``current_block``; when
            given, ``eta_utc`` is filled in for draining or settled UIDs.

    Raises:
        TypeError: for a non-:class:`MinerArrears` miner or badly typed options.
        ValueError: for negative or zero options or a naive ``now_utc``.
    """
    if not isinstance(miner, MinerArrears):
        raise TypeError(f"miner must be a MinerArrears, got {type(miner).__name__}")
    block = _non_negative_int(current_block, "current_block")
    epoch_blocks = _positive_int(blocks_per_epoch, "blocks_per_epoch")
    seconds_per_block = _positive_int(block_time_s, "block_time_s")
    now = None if now_utc is None else _utc(now_utc)
    return _forecast(miner, block, epoch_blocks, seconds_per_block, now)


def _forecast(
    miner: MinerArrears,
    current_block: int,
    blocks_per_epoch: int,
    block_time_s: int,
    now: datetime | None,
) -> DrainForecast:
    """Build a :class:`DrainForecast` from already validated options."""
    status, epochs = _epochs_to_zero(miner)
    eta_blocks = eta_block = eta_seconds = None
    eta_utc = None
    if epochs is not None:
        eta_blocks = epochs * blocks_per_epoch
        eta_block = current_block + eta_blocks
        eta_seconds = eta_blocks * block_time_s
        if now is not None:
            eta_utc = (now + timedelta(seconds=eta_seconds)).isoformat()
    return DrainForecast(
        uid=miner.uid,
        status=status,
        owed_alpha=miner.owed_alpha,
        net_drain_per_epoch=miner.net_drain_per_epoch,
        epochs_to_zero=epochs,
        eta_blocks=eta_blocks,
        eta_block=eta_block,
        eta_seconds=eta_seconds,
        eta_utc=eta_utc,
    )


def _coerce_miner(item: Any, index: int) -> MinerArrears:
    """Return ``item`` as a :class:`MinerArrears` (instances or mappings)."""
    if isinstance(item, MinerArrears):
        return item
    if isinstance(item, Mapping):
        missing = [key for key in _MINER_KEYS[:3] if key not in item]
        if missing:
            raise ValueError(f"miners[{index}] is missing key(s): {', '.join(missing)}")
        unknown = sorted(str(key) for key in item if key not in _MINER_KEYS)
        if unknown:
            raise ValueError(f"miners[{index}] has unknown key(s): {', '.join(unknown)}")
        return MinerArrears(**item)
    raise TypeError(
        f"miners[{index}] must be a MinerArrears or mapping, got {type(item).__name__}"
    )


def forecast_arrears_drain(
    miners: Iterable[MinerArrears | Mapping[str, Any]],
    *,
    current_block: int,
    blocks_per_epoch: int = DEFAULT_BLOCKS_PER_EPOCH,
    block_time_s: int = DEFAULT_BLOCK_TIME_S,
    now_utc: datetime | None = None,
) -> list[DrainForecast]:
    """Forecast epochs-to-zero and ETA for every miner UID, ordered by UID.

    ``miners`` is an iterable of :class:`MinerArrears` records or mappings
    with the keys ``uid``, ``owed_alpha``, ``pool_alpha_per_epoch`` and an
    optional ``accrual_alpha_per_epoch`` (default ``0``).  The remaining
    options are the same as for :func:`forecast_uid_drain`.

    Raises:
        TypeError: for a non-iterable ``miners`` or badly typed items/options.
        ValueError: for duplicate UIDs, malformed mappings, invalid amounts
            or invalid options.
    """
    if isinstance(miners, (str, bytes, bytearray, Mapping)) or not isinstance(miners, Iterable):
        raise TypeError(f"miners must be an iterable of records, got {type(miners).__name__}")
    block = _non_negative_int(current_block, "current_block")
    epoch_blocks = _positive_int(blocks_per_epoch, "blocks_per_epoch")
    seconds_per_block = _positive_int(block_time_s, "block_time_s")
    now = None if now_utc is None else _utc(now_utc)

    by_uid: dict[int, MinerArrears] = {}
    for index, item in enumerate(miners):
        miner = _coerce_miner(item, index)
        if miner.uid in by_uid:
            raise ValueError(f"duplicate uid {miner.uid} in miners")
        by_uid[miner.uid] = miner
    return [
        _forecast(by_uid[uid], block, epoch_blocks, seconds_per_block, now)
        for uid in sorted(by_uid)
    ]
