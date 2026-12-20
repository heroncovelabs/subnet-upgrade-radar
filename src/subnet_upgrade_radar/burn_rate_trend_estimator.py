"""Per-subnet burn-rate trend estimation across Finney blocks (stdlib only).

A *burn-rate series* is a collection of block samples.  Each sample is a
:class:`BurnRateSample` (or an equivalent mapping, pair or named tuple) naming
the block it was taken at and the burn rate observed there:

* ``BurnRateSample(block=..., burn_rate=...)`` -- keywords ``block`` and
  ``burn_rate``;
* a mapping with the keys ``"block"`` and ``"burn_rate"`` (an optional
  ``"netuid"`` key is used only by :func:`estimate_burn_rate_trends`);
* a two-item sequence ``(block, burn_rate)``;
* a named tuple carrying ``block`` and ``burn_rate`` fields.

Blocks are non-negative ``int`` values, burn rates are finite non-negative
``int``, ``Decimal`` or decimal ``str`` values (``float`` is rejected because
its binary representation is not exact, and ``bool`` is never accepted as a
number).  :class:`BurnRateSample` coerces its burn rate to a
:class:`~decimal.Decimal` and is immutable, so a sample can be reused freely.

The estimator fits an unweighted least-squares line ``burn_rate = slope *
block + intercept`` through the samples with exact
:class:`~fractions.Fraction` arithmetic; no float division, clock or
randomness is involved and the caller's active Decimal context can never
change a result.  Every reported number is quantized half-to-even:

* ``slope`` -- burn-rate units per block (:data:`RATE_QUANTUM`);
* ``intercept`` -- fitted burn rate at block 0 (:data:`RATE_QUANTUM`);
* ``mean_burn_rate`` -- unweighted mean of the samples (:data:`RATE_QUANTUM`);
* ``predicted_change`` -- ``slope * (last_block - first_block)``, the change
  the fitted line predicts over the sample's block span
  (:data:`RATE_QUANTUM`), also available as :attr:`BurnRateTrend.delta`;
* ``relative_slope_pct`` -- ``100 * slope / mean_burn_rate`` when the mean is
  non-zero, else ``None`` (:data:`PERCENT_QUANTUM`).

Classification is based on the *exact* fitted slope, before rounding, so a
trend is never mislabelled because of quantization:

* ``"up"`` -- slope > ``rise_threshold``;
* ``"down"`` -- slope < -``rise_threshold``;
* ``"flat"`` -- otherwise, i.e. ``|slope| <= rise_threshold``.

``rise_threshold`` is the smallest slope magnitude (burn-rate units per
block) that counts as a trend.  The default :data:`DEFAULT_RISE_THRESHOLD` is
``0``, so a strictly positive slope rises, a strictly negative slope falls
and only a slope of exactly zero is flat; the test is inclusive, so a slope
equal to the threshold is flat.  Alternatively ``rise_pct_threshold`` may be
given: a slope counts as a trend when its magnitude exceeds
``rise_pct_threshold`` percent of the mean burn rate.  When the mean is zero
there is no relative scale, so the absolute ``rise_threshold`` rule applies.
The two options are mutually exclusive.

:func:`estimate_burn_rate_trend` estimates one :class:`BurnRateTrend` for a
single series.  :func:`estimateBurnRateTrend` is an exported alias of the
same function under the camel-case name.

:func:`estimate_burn_rate_trends` groups samples per netuid and returns one
:class:`BurnRateTrend` per subnet, ordered by increasing netuid.  Samples
carry an optional ``netuid``; samples that omit it are grouped under ``0``.

A series with fewer than two samples, or with all samples at the same block
(no block span to measure a slope over), is *degenerate*: it yields a
:class:`BurnRateTrend` with ``direction="flat"`` and ``slope``,
``intercept``, ``predicted_change`` and ``relative_slope_pct`` all ``None``,
while ``sample_count``, ``first_block``, ``last_block`` and
``mean_burn_rate`` are still filled in.

Samples may be supplied in any order and duplicate blocks are allowed; the
block span uses the smallest and largest block.  The input is never mutated.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_RISE_THRESHOLD",
    "DIRECTIONS",
    "DIRECTION_DOWN",
    "DIRECTION_FLAT",
    "DIRECTION_UP",
    "PERCENT_DECIMALS",
    "PERCENT_QUANTUM",
    "RATE_DECIMALS",
    "RATE_QUANTUM",
    "BurnRateSample",
    "BurnRateTrend",
    "estimateBurnRateTrend",
    "estimate_burn_rate_trend",
    "estimate_burn_rate_trends",
]

DIRECTION_UP = "up"
DIRECTION_FLAT = "flat"
DIRECTION_DOWN = "down"

DIRECTIONS = (DIRECTION_UP, DIRECTION_FLAT, DIRECTION_DOWN)
"""Trend directions, from rising to falling."""

DEFAULT_RISE_THRESHOLD = Decimal(0)
"""Default smallest slope magnitude counted as a trend: burn rate per block."""

RATE_DECIMALS = 6
"""Decimal places kept on reported burn rates, slopes and intercepts."""

RATE_QUANTUM = Decimal(1).scaleb(-RATE_DECIMALS)
"""Quantum used to round burn rates, slopes, intercepts and predicted changes."""

PERCENT_DECIMALS = 4
"""Decimal places kept on ``BurnRateTrend.relative_slope_pct``."""

PERCENT_QUANTUM = Decimal(1).scaleb(-PERCENT_DECIMALS)
"""Quantum used to round relative slope percentages."""

_MAX_EXPONENT = 999_999
# Caller context precision and exponent limits (for example a low Emax) must
# not make valid inputs fail or change results, so every Decimal is built and
# evaluated under the module's own wide, permissive context.  Values whose
# adjusted exponent falls outside the supported range are rejected as
# ValueError; the broad Emin/Emax keep intermediate products exact.
_PRECISION = 60
_WIDE = Context(
    prec=_PRECISION,
    rounding=ROUND_HALF_EVEN,
    Emin=-2 * _MAX_EXPONENT,
    Emax=2 * _MAX_EXPONENT,
    traps=[],
)
# Decimal signals re-reported as ValueError; they are raised by the operations
# under _WIDE when a trap is enabled, never by the module's own contexts.
_DECIMAL_ERRORS = (InvalidOperation, DivisionByZero, Overflow)

# Keyword aliases accepted by _pick() for the rise threshold options.
_ABS_THRESHOLD_ALIASES = ("rise_threshold", "min_slope", "slope_threshold")
_PCT_THRESHOLD_ALIASES = ("rise_pct_threshold", "pct_threshold", "percent_threshold")
_SAMPLE_KEYS = ("block", "burn_rate")
_MISSING = object()


class _DefaultThreshold:
    """Sentinel for the default ``rise_threshold`` argument.

    A plain ``None`` or any other value can then be rejected as a mistyped
    option instead of silently standing in for the default, while leaving the
    argument out (or passing it positionally as the default) selects the
    default threshold without conflicting with an absolute alias.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "DEFAULT_RISE_THRESHOLD"


_DEFAULT_ARG = _DefaultThreshold()


def _netuid(value: Any) -> int:
    """Return ``value`` as a non-negative int netuid."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"netuid must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"netuid must be >= 0, got {value}")
    return value


def _block(value: Any, field: str = "block") -> int:
    """Return ``value`` as a non-negative int block number."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _fits(value: Decimal) -> bool:
    """Return whether a finite Decimal's exponent is within the supported range."""
    return -_MAX_EXPONENT <= value.adjusted() <= _MAX_EXPONENT


def _decimal(value: Any, field: str, *, allow_float: bool = False) -> Decimal:
    """Coerce ``int``, ``Decimal`` or decimal ``str`` to a finite Decimal.

    ``float`` is accepted only when ``allow_float`` is set (for thresholds),
    because burn-rate amounts must be exact.  Creation runs under a wide,
    permissive local context so a caller's precision, traps or exponent
    limits cannot change how inputs are read.
    """
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an int, Decimal or str, got bool")
    if isinstance(value, Decimal):
        with localcontext(_WIDE):
            try:
                result = +value
            except _DECIMAL_ERRORS:
                raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str) or (allow_float and isinstance(value, float)):
        source = value if isinstance(value, str) else repr(value)
        with localcontext(_WIDE):
            try:
                result = Decimal(source)
            except _DECIMAL_ERRORS:
                raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        expected = "Decimal, int, float or str" if allow_float else "Decimal, int or str"
        raise TypeError(f"{field} must be {expected}, got {type(value).__name__}")
    if not result.is_finite():
        raise ValueError(f"{field} must be a finite decimal, got {value!r}")
    if result != 0 and not _fits(result):
        raise ValueError(f"{field} is out of the supported range: {value!r}")
    return result


def _rate(value: Any, field: str) -> Decimal:
    """Coerce ``value`` to a finite non-negative Decimal burn rate."""
    result = _decimal(value, field)
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return result


def _threshold(value: Any, name: str) -> Decimal:
    """Coerce a non-negative threshold option (int, float, Decimal or str)."""
    result = _decimal(value, name, allow_float=True)
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return result


def _quantize(value: Fraction, quantum: Decimal) -> Decimal:
    """Round the exact rational ``value`` to ``quantum`` places, half-to-even.

    The rounding itself is done in exact integer arithmetic on the numerator
    and denominator of ``value``, so neither float division nor the caller's
    Decimal context can influence the result.  Only the final conversion of
    the rounded integer to a :class:`~decimal.Decimal` runs inside the
    module's private context.
    """
    places = -quantum.as_tuple().exponent
    scale = 10**places
    numerator = value.numerator * scale
    denominator = value.denominator
    sign = -1 if numerator < 0 else 1
    whole, remainder = divmod(abs(numerator), denominator)
    twice = 2 * remainder
    if twice > denominator or (twice == denominator and whole % 2 == 1):
        whole += 1
    rounded = sign * whole
    with localcontext(_WIDE):
        return Decimal(rounded).scaleb(-places)


@dataclass(frozen=True)
class BurnRateSample:
    """Burn rate observed for one subnet at one Finney block.

    Attributes:
        block: Block number the sample was taken at (non-negative int).
        burn_rate: Burn rate at that block, as a finite non-negative Decimal
            (``int``, decimal ``str`` and ``Decimal`` inputs are coerced).
        netuid: Subnet identifier (non-negative int, default ``0``).  Used only
            by :func:`estimate_burn_rate_trends` to group samples.
    """

    block: int
    burn_rate: Decimal
    netuid: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "block", _block(self.block))
        object.__setattr__(self, "burn_rate", _rate(self.burn_rate, "burn_rate"))
        object.__setattr__(self, "netuid", _netuid(self.netuid))


@dataclass(frozen=True)
class BurnRateTrend:
    """Summary of a subnet burn-rate trend fitted across block samples.

    Attributes:
        netuid: Subnet identifier (``0`` when the series is unlabelled).
        direction: ``"up"``, ``"down"`` or ``"flat"``.
        slope: Fitted burn-rate change per block quantized to
            :data:`RATE_QUANTUM`, or ``None`` for a degenerate series.
        intercept: Fitted burn rate at block 0 quantized to
            :data:`RATE_QUANTUM`, or ``None`` for a degenerate series.
        predicted_change: Change predicted by the fitted line between the
            first and the last block (:data:`RATE_QUANTUM`), or ``None`` for
            a degenerate series.
        mean_burn_rate: Unweighted mean burn rate of the samples
            (:data:`RATE_QUANTUM`), or ``None`` when there are no samples.
        relative_slope_pct: Slope as a percentage of the mean burn rate per
            block (:data:`PERCENT_QUANTUM`), or ``None`` when the series is
            degenerate or the mean burn rate is zero.
        sample_count: Number of samples in the series.
        first_block: Smallest block in the series, or ``None`` when empty.
        last_block: Largest block in the series, or ``None`` when empty.
        rise_threshold: Absolute slope magnitude that was required to classify
            the trend as ``"up"`` or ``"down"``; ``0`` when the relative
            ``rise_pct_threshold`` rule was configured instead.
    """

    netuid: int
    direction: str
    slope: Decimal | None
    intercept: Decimal | None
    predicted_change: Decimal | None
    mean_burn_rate: Decimal | None
    relative_slope_pct: Decimal | None
    sample_count: int
    first_block: int | None
    last_block: int | None
    rise_threshold: Decimal

    @property
    def delta(self) -> Decimal | None:
        """Alias of :attr:`predicted_change`."""
        return self.predicted_change

    @property
    def is_degenerate(self) -> bool:
        """``True`` when the series had too few distinct blocks to fit a line."""
        return self.slope is None


def _parse_sample(item: Any, index: int) -> tuple[int, Decimal, int]:
    """Return ``(netuid, block, burn_rate)`` for one sample of a series."""
    where = f"series[{index}]"
    if isinstance(item, BurnRateSample):
        return item.netuid, item.block, item.burn_rate
    if isinstance(item, Mapping):
        missing = [key for key in _SAMPLE_KEYS if key not in item]
        if missing:
            raise ValueError(f"{where} is missing key(s): {', '.join(missing)}")
        netuid = 0
        if item.get("netuid") is not None:
            netuid = _netuid(item["netuid"])
        return netuid, _block(item["block"], f"{where} block"), _rate(
            item["burn_rate"], f"{where} burn_rate"
        )
    if isinstance(item, (str, bytes, bytearray)):
        raise TypeError(
            f"{where} must be a BurnRateSample, mapping or (block, burn_rate) pair, "
            f"got {type(item).__name__}"
        )
    if isinstance(item, tuple) and hasattr(item, "_fields"):
        # Named tuple such as a collections.namedtuple("Sample", "block burn_rate").
        fields = item._fields
        if all(key in fields for key in _SAMPLE_KEYS):
            if len(item) != len(fields):
                raise ValueError(f"{where} is missing values")
            netuid = 0
            data = item._asdict()
            if "netuid" in data and data["netuid"] is not None:
                netuid = _netuid(data["netuid"])
            return netuid, _block(data["block"], f"{where} block"), _rate(
                data["burn_rate"], f"{where} burn_rate"
            )
    if isinstance(item, (tuple, list)):
        if len(item) != 2:
            raise ValueError(f"{where} must be a (block, burn_rate) pair of length 2")
        return 0, _block(item[0], f"{where} block"), _rate(item[1], f"{where} burn_rate")
    raise TypeError(
        f"{where} must be a BurnRateSample, mapping or (block, burn_rate) pair, "
        f"got {type(item).__name__}"
    )


def _normalize_series(series: Any) -> list[tuple[int, int, Decimal]]:
    """Validate ``series`` and return ``[(netuid, block, burn_rate), ...]``.

    ``series`` may be a :class:`BurnRateTrendSeries` instance or any iterable
    of samples; strings, bytes and mappings are rejected because they are not
    sample collections.
    """
    if isinstance(series, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"series must be an iterable of samples, got {type(series).__name__}")
    iterate: Any = getattr(series, "samples", series)
    if isinstance(iterate, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"series must be an iterable of samples, got {type(series).__name__}")
    try:
        items = list(iterate)
    except TypeError:
        raise TypeError(
            f"series must be an iterable of samples, got {type(series).__name__}"
        ) from None
    return [_parse_sample(item, index) for index, item in enumerate(items)]


def _fraction(value: Decimal) -> Fraction:
    """Convert a Decimal to an exact Fraction under the module's wide context."""
    with localcontext(_WIDE):
        return Fraction(value)


def _pick(options: Mapping[str, Any], aliases: tuple[str, ...], function: str) -> Any:
    """Return the single supplied value among ``aliases`` (or ``_MISSING``)."""
    found = [(name, options[name]) for name in aliases if name in options]
    if len(found) > 1:
        names = ", ".join(name for name, _ in found)
        raise TypeError(f"{function}() got conflicting arguments: {names}")
    return found[0][1] if found else _MISSING


def _check_no_extra(options: Mapping[str, Any], allowed: tuple[str, ...], function: str) -> None:
    extra = sorted(name for name in options if name not in allowed)
    if extra:
        raise TypeError(f"{function}() got unexpected keyword argument(s): {', '.join(extra)}")


def _resolve_thresholds(
    rise_threshold: Any,
    rise_pct_threshold: Any,
    extra_options: Mapping[str, Any],
    function: str,
) -> tuple[Decimal, Decimal | None]:
    """Return ``(rise_threshold, rise_pct_threshold or None)`` from options.

    ``rise_threshold`` is the named argument; a value left at its default
    sentinel does not conflict with an absolute alias such as ``min_slope``.
    Passing an absolute threshold in any form together with
    ``rise_pct_threshold`` (or one of its aliases) is rejected.
    """
    options: dict[str, Any] = dict(extra_options)
    if rise_threshold is not _DEFAULT_ARG:
        options["rise_threshold"] = rise_threshold
    if rise_pct_threshold is not _MISSING:
        options["rise_pct_threshold"] = rise_pct_threshold
    _check_no_extra(options, _ABS_THRESHOLD_ALIASES + _PCT_THRESHOLD_ALIASES, function)
    raw_abs = _pick(options, _ABS_THRESHOLD_ALIASES, function)
    raw_pct = _pick(options, _PCT_THRESHOLD_ALIASES, function)
    if raw_abs is not _MISSING and raw_pct is not _MISSING:
        raise TypeError(
            f"{function}() takes either rise_threshold or rise_pct_threshold, not both"
        )
    absolute = (
        DEFAULT_RISE_THRESHOLD
        if raw_abs is _MISSING
        else _threshold(raw_abs, "rise_threshold")
    )
    percent = (
        None if raw_pct is _MISSING else _threshold(raw_pct, "rise_pct_threshold")
    )
    return absolute, percent


def _classify(
    slope: Fraction,
    mean_fraction: Fraction | None,
    rise_threshold: Decimal,
    rise_pct_threshold: Decimal | None,
) -> str:
    """Classify an exact slope as ``up``, ``down`` or ``flat``."""
    magnitude = abs(slope)
    if rise_pct_threshold is not None and mean_fraction is not None and mean_fraction != 0:
        # Relative rule: |slope| * 100 > threshold * |mean|, in exact Fractions.
        limit = _fraction(rise_pct_threshold) * abs(mean_fraction)
        if magnitude * 100 > limit:
            return DIRECTION_UP if slope > 0 else DIRECTION_DOWN
        return DIRECTION_FLAT
    if magnitude > _fraction(rise_threshold):
        return DIRECTION_UP if slope > 0 else DIRECTION_DOWN
    return DIRECTION_FLAT


def _trend_for(
    netuid: int,
    samples: list[tuple[int, Decimal]],
    rise_threshold: Decimal,
    rise_pct_threshold: Decimal | None,
) -> BurnRateTrend:
    """Fit and classify one subnet's ``[(block, burn_rate), ...]`` samples."""
    count = len(samples)
    if count == 0:
        return BurnRateTrend(
            netuid=netuid,
            direction=DIRECTION_FLAT,
            slope=None,
            intercept=None,
            predicted_change=None,
            mean_burn_rate=None,
            relative_slope_pct=None,
            sample_count=0,
            first_block=None,
            last_block=None,
            rise_threshold=rise_threshold,
        )

    points = [(_fraction(rate), block) for block, rate in samples]
    blocks = [block for block, _ in samples]
    first_block = min(blocks)
    last_block = max(blocks)
    mean_fraction = sum((rate for rate, _ in points), Fraction(0)) / count
    mean_rate = _quantize(mean_fraction, RATE_QUANTUM)

    # The slope is only defined when the samples span at least two blocks.
    mean_block = Fraction(sum(blocks), count)
    denominator = sum(((block - mean_block) ** 2 for _, block in points), Fraction(0))
    if count < 2 or denominator == 0:
        return BurnRateTrend(
            netuid=netuid,
            direction=DIRECTION_FLAT,
            slope=None,
            intercept=None,
            predicted_change=None,
            mean_burn_rate=mean_rate,
            relative_slope_pct=None,
            sample_count=count,
            first_block=first_block,
            last_block=last_block,
            rise_threshold=rise_threshold,
        )

    slope = sum(
        ((block - mean_block) * (rate - mean_fraction) for rate, block in points), Fraction(0)
    ) / denominator
    intercept = mean_fraction - slope * mean_block
    predicted_change = slope * (last_block - first_block)
    direction = _classify(slope, mean_fraction, rise_threshold, rise_pct_threshold)
    relative_pct = (
        None if mean_fraction == 0 else _quantize(slope * 100 / mean_fraction, PERCENT_QUANTUM)
    )
    return BurnRateTrend(
        netuid=netuid,
        direction=direction,
        slope=_quantize(slope, RATE_QUANTUM),
        intercept=_quantize(intercept, RATE_QUANTUM),
        predicted_change=_quantize(predicted_change, RATE_QUANTUM),
        mean_burn_rate=mean_rate,
        relative_slope_pct=relative_pct,
        sample_count=count,
        first_block=first_block,
        last_block=last_block,
        rise_threshold=rise_threshold,
    )


def estimate_burn_rate_trend(
    series: Any,
    *,
    rise_threshold: Any = _DEFAULT_ARG,
    rise_pct_threshold: Any = _MISSING,
    **extra_options: Any,
) -> BurnRateTrend:
    """Estimate the burn-rate trend of one sample series.

    ``series`` is an iterable of :class:`BurnRateSample` records, mappings
    with ``"block"`` and ``"burn_rate"`` keys, ``(block, burn_rate)`` pairs or
    a :class:`BurnRateTrendSeries`.  Samples may be in any order and the
    input is never mutated.

    Keyword arguments:
        rise_threshold: Smallest slope magnitude, in burn-rate units per
            block, that is classified as ``"up"`` or ``"down"``.  Defaults to
            :data:`DEFAULT_RISE_THRESHOLD` (``0``).  Must be non-negative;
            accepts ``Decimal``, ``int``, ``float`` or ``str``.  Accepted
            aliases: ``min_slope``, ``slope_threshold``.
        rise_pct_threshold: Smallest slope magnitude as a percentage of the
            mean burn rate per block.  Cannot be combined with
            ``rise_threshold``.  Accepted aliases: ``pct_threshold``,
            ``percent_threshold``.

    Returns:
        A :class:`BurnRateTrend` for the series.  ``rise_threshold`` on the
        record is the validated absolute threshold; it is ``0`` when the
        relative rule was configured, in which case the classification used
        ``rise_pct_threshold``.  Series with fewer than two samples or a
        single distinct block are degenerate and classified ``"flat"``.

    Raises:
        TypeError: for a non-iterable series, sample items of the wrong type
            or with badly typed fields, or conflicting/unknown options.
        ValueError: for negative blocks or netuids, negative, NaN, infinite
            or out-of-range burn rates and thresholds, or malformed samples.
    """
    absolute, percent = _resolve_thresholds(
        rise_threshold, rise_pct_threshold, extra_options, "estimate_burn_rate_trend"
    )
    samples = _normalize_series(series)
    if not samples:
        return _trend_for(0, [], absolute, percent)
    netuid = samples[0][0]
    return _trend_for(
        netuid, [(block, rate) for _, block, rate in samples], absolute, percent
    )


estimateBurnRateTrend = estimate_burn_rate_trend
"""Camel-case alias of :func:`estimate_burn_rate_trend` (same function object)."""


def estimate_burn_rate_trends(
    series: Any,
    *,
    rise_threshold: Any = _DEFAULT_ARG,
    rise_pct_threshold: Any = _MISSING,
    **extra_options: Any,
) -> list[BurnRateTrend]:
    """Estimate one burn-rate trend per netuid, ordered by increasing netuid.

    ``series`` is an iterable of samples as accepted by
    :func:`estimate_burn_rate_trend`; each sample's ``netuid`` (default ``0``
    for tuples, pairs and mappings without one) selects the subnet it belongs
    to.  Samples of a subnet are fitted together, so interspersed samples
    from several subnets are handled.  The threshold options are the same as
    for :func:`estimate_burn_rate_trend`.

    Returns:
        A list with exactly one :class:`BurnRateTrend` per netuid present in
        ``series``, sorted by ``netuid``.  An empty input returns an empty
        list.
    """
    absolute, percent = _resolve_thresholds(
        rise_threshold, rise_pct_threshold, extra_options, "estimate_burn_rate_trends"
    )
    samples = _normalize_series(series)
    grouped: dict[int, list[tuple[int, Decimal]]] = {}
    for netuid, block, rate in samples:
        grouped.setdefault(netuid, []).append((block, rate))
    return [
        _trend_for(netuid, grouped[netuid], absolute, percent) for netuid in sorted(grouped)
    ]


class BurnRateTrendSeries:
    """Immutable, validated collection of :class:`BurnRateSample` records.

    Samples may be given positionally or with the ``samples=`` keyword; each
    item is coerced to a :class:`BurnRateSample`.  The series keeps the given
    order, iterates over its samples, supports ``len()`` and indexing, and is
    accepted anywhere a sample iterable is (for example by
    :func:`estimate_burn_rate_trend` and :func:`estimate_burn_rate_trends`).
    """

    __slots__ = ("_samples",)

    def __init__(self, samples: Any = ()) -> None:
        records: list[BurnRateSample] = []
        for index, item in enumerate(_iter_items(samples)):
            if isinstance(item, BurnRateSample):
                records.append(item)
            else:
                netuid, block, rate = _parse_sample(item, index)
                records.append(BurnRateSample(block=block, burn_rate=rate, netuid=netuid))
        object.__setattr__(self, "_samples", tuple(records))

    @property
    def samples(self) -> tuple[BurnRateSample, ...]:
        """Tuple of the series' samples in the order given."""
        return self._samples

    def __iter__(self):
        return iter(self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index):
        return self._samples[index]

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("BurnRateTrendSeries is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("BurnRateTrendSeries is immutable")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BurnRateTrendSeries):
            return self._samples == other._samples
        if isinstance(other, (tuple, list)):
            return list(self._samples) == list(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._samples)

    def __repr__(self) -> str:
        return f"BurnRateTrendSeries(samples={self._samples!r})"


def _iter_items(samples: Any) -> list[Any]:
    """Materialize a sample iterable for :class:`BurnRateTrendSeries`."""
    iterate: Any = getattr(samples, "samples", samples)
    if isinstance(iterate, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"samples must be an iterable of samples, got {type(samples).__name__}")
    try:
        return list(iterate)
    except TypeError:
        raise TypeError(
            f"samples must be an iterable of samples, got {type(samples).__name__}"
        ) from None
