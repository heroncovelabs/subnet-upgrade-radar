"""SN76 miner arrears catch-up ETA calculator (stdlib only).

A miner on SN76 may carry *arrears*: alpha it still owes.  Each epoch the
Schedule A pool repays a fixed amount of alpha (``pool_rate``) towards the
arrears, while the miner's *net accrual* (``net_accrual``) adds new owed alpha
over the same epoch.  A negative net accrual means the miner's own flows
already shrink the arrears on top of the pool repayment.

The per-epoch reduction of the arrears is therefore::

    net_paydown = pool_rate - net_accrual

and the number of whole epochs needed to reach zero owed alpha is::

    epochs = ceil(owed_alpha / net_paydown)

Epochs are converted to wall-clock hours with the subnet tempo (blocks per
epoch, default :data:`DEFAULT_TEMPO_BLOCKS`) and the block time in seconds
(default :data:`DEFAULT_BLOCK_SECONDS`)::

    hours = epochs * tempo_blocks * block_seconds / 3600

The result :class:`ArrearsEta` carries one of three statuses:

* ``"settled"`` -- ``owed_alpha`` is already zero; ``epochs`` and ``hours``
  are ``0``;
* ``"catching_up"`` -- ``net_paydown`` is positive; ``epochs`` and ``hours``
  give the ETA to zero owed alpha;
* ``"stalled"`` -- ``net_paydown`` is zero or negative, so the arrears never
  shrink; ``epochs`` and ``hours`` are ``None``.

Alpha amounts are ``int``, :class:`~decimal.Decimal` or decimal ``str``
values.  ``float`` is rejected because its binary representation is not
exact, and ``bool`` is never accepted as a number.  All arithmetic is exact
(:class:`~fractions.Fraction`), so the caller's Decimal context never changes
a result; ``hours`` is quantized half-to-even to :data:`HOURS_QUANTUM`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation
from fractions import Fraction
from typing import Literal, Union

__all__ = [
    "DEFAULT_BLOCK_SECONDS",
    "DEFAULT_TEMPO_BLOCKS",
    "HOURS_QUANTUM",
    "SN76_NETUID",
    "AlphaAmount",
    "ArrearsEta",
    "ArrearsStatus",
    "estimate_arrears_eta",
]

SN76_NETUID = 76
DEFAULT_TEMPO_BLOCKS = 360
DEFAULT_BLOCK_SECONDS = 12
HOURS_QUANTUM = Decimal("0.0001")

_SECONDS_PER_HOUR = 3600
_CONTEXT = Context(prec=60, rounding=ROUND_HALF_EVEN)

AlphaAmount = Union[int, Decimal, str]
ArrearsStatus = Literal["settled", "catching_up", "stalled"]


@dataclass(frozen=True)
class ArrearsEta:
    """Projected catch-up of one miner's SN76 arrears."""

    owed_alpha: Decimal
    pool_rate: Decimal
    net_accrual: Decimal
    net_paydown: Decimal
    status: ArrearsStatus
    epochs: int | None
    hours: Decimal | None


def _to_fraction(value: object, name: str) -> Fraction:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be an int, Decimal or decimal str, not {type(value).__name__}")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{name} is not a decimal number: {value!r}") from None
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be an int, Decimal or decimal str, not {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value}")
    return Fraction(value)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _to_decimal(value: Fraction) -> Decimal:
    return _CONTEXT.divide(Decimal(value.numerator), Decimal(value.denominator))


def estimate_arrears_eta(
    owed_alpha: AlphaAmount,
    pool_rate: AlphaAmount,
    net_accrual: AlphaAmount = 0,
    *,
    tempo_blocks: int = DEFAULT_TEMPO_BLOCKS,
    block_seconds: int = DEFAULT_BLOCK_SECONDS,
) -> ArrearsEta:
    """Project epochs and hours until ``owed_alpha`` reaches zero.

    ``owed_alpha`` and ``pool_rate`` (alpha repaid per epoch by Schedule A)
    must be non-negative; ``net_accrual`` (alpha added per epoch) may take
    any sign.  ``tempo_blocks`` and ``block_seconds`` must be positive ints.
    Raises :class:`TypeError` for unsupported types and :class:`ValueError`
    for out-of-range or non-finite values.
    """
    owed = _to_fraction(owed_alpha, "owed_alpha")
    rate = _to_fraction(pool_rate, "pool_rate")
    accrual = _to_fraction(net_accrual, "net_accrual")
    tempo = _positive_int(tempo_blocks, "tempo_blocks")
    seconds = _positive_int(block_seconds, "block_seconds")
    if owed < 0:
        raise ValueError(f"owed_alpha must be non-negative, got {owed_alpha}")
    if rate < 0:
        raise ValueError(f"pool_rate must be non-negative, got {pool_rate}")

    paydown = rate - accrual
    epochs: int | None
    if owed == 0:
        status: ArrearsStatus = "settled"
        epochs = 0
    elif paydown > 0:
        status = "catching_up"
        epochs = math.ceil(owed / paydown)
    else:
        status = "stalled"
        epochs = None

    hours: Decimal | None = None
    if epochs is not None:
        exact_hours = Fraction(epochs * tempo * seconds, _SECONDS_PER_HOUR)
        hours = _to_decimal(exact_hours).quantize(HOURS_QUANTUM, context=_CONTEXT)

    return ArrearsEta(
        owed_alpha=_to_decimal(owed),
        pool_rate=_to_decimal(rate),
        net_accrual=_to_decimal(accrual),
        net_paydown=_to_decimal(paydown),
        status=status,
        epochs=epochs,
        hours=hours,
    )
