"""Per-subnet emission delta detection between two epochs (stdlib only).

An emission vector maps netuids to the emission a subnet received in one
epoch.  Keys may be plain non-negative ``int`` values or digit strings such as
``"7"``.  Values may be non-negative ``int``, ``Decimal`` or decimal ``str``
amounts; floats and ``bool`` are rejected because their binary representation
is not exact.  Common option aliases are accepted, for example
``threshold`` / ``materiality_threshold``, ``pct_threshold`` /
``percent_threshold`` and ``rank_all`` / ``include_all_in_rank``.

All arithmetic is :class:`~decimal.Decimal` inside a local high-precision
context, so results never drift the way float division does and never depend
on the caller's active Decimal context, clocks or randomness.

For every netuid present in either epoch (the union of both vectors):

* ``before`` and ``after`` hold the epoch amounts; a subnet missing from one
  epoch counts as ``0``.
* ``abs_delta`` is ``after - before`` and ``percent_delta`` is the signed
  relative change ``100 * abs_delta / before`` rounded half-to-even to
  :data:`PERCENT_QUANTUM`.  When ``before`` is ``0`` the percent change is
  undefined and ``percent_delta`` is ``None``.
* ``material`` is ``True`` when the netuid is flagged by the materiality rule
  selected with :func:`detect_emission_deltas`.

Two materiality rules are available and can be combined; a netuid is flagged
when any configured rule matches:

1. **Materiality threshold** (``threshold``, the keyword-only argument of
   :func:`detect_emission_deltas`): ``|abs_delta| / before >= threshold`` in
   exact Decimal arithmetic, i.e. ``|abs_delta| >= threshold * before``.  The
   threshold is a fraction of the older emission: the default
   :data:`DEFAULT_THRESHOLD` of ``Decimal("0.05")`` means a 5 percent change.
   A netuid absent from the older epoch (``before == 0``) is material when
   ``|abs_delta| > 0``.  ``threshold == 0`` flags every netuid.
2. **Percent threshold** (``pct_threshold``, optional): the same relative test
   applied to ``percent_delta`` once it is rounded to two decimal places, so a
   display value such as ``12.34`` is the value that is compared.

The reported :class:`EmissionDelta` records keep the exact difference in
``abs_delta`` while ``percent_delta`` is rounded.

The rank list is deterministic.  Material subnets are ordered by decreasing
relative size of the change, ties broken by decreasing ``|abs_delta|`` and then
increasing netuid:

* a subnet with a non-zero ``before`` is compared by its exact percent change
  (``100 * |abs_delta| / before``); when a percent threshold is configured the
  rounded ``percent_delta`` that was compared is used instead so the rank
  order agrees with the displayed values;
* a subnet that is new in the newer epoch (``before == 0``) has an unbounded
  relative increase and ranks ahead of the others, ordered by ``|abs_delta|``.

With ``rank_all=True`` the subnets that were not flagged follow the material
ones, ordered the same way, so the material subnets are always at the front.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Any, Mapping

__all__ = [
    "DEFAULT_THRESHOLD",
    "PERCENT_DECIMALS",
    "PERCENT_QUANTUM",
    "EmissionDelta",
    "detect_emission_deltas",
]

DEFAULT_THRESHOLD = Decimal("0.05")
"""Default materiality threshold: a 5% relative change, as a Decimal fraction."""

PERCENT_DECIMALS = 2
"""Decimal places retained on ``EmissionDelta.percent_delta``."""

PERCENT_QUANTUM = Decimal(1).scaleb(-PERCENT_DECIMALS)
"""Quantum used to round ``percent_delta``."""

_HUNDRED = Decimal(100)
_ZERO = Decimal(0)
# Caller context precision and exponent limits (for example a low Emax) must
# not make valid inputs fail or change results, so every Decimal is built and
# evaluated under the module's own wide, permissive context.  Values whose
# adjusted exponent falls outside the supported range are rejected as
# ValueError; the broad Emin/Emax keep intermediate products exact.
_MAX_EXPONENT = 999_999
_WIDE = Context(
    prec=60,
    rounding=ROUND_HALF_EVEN,
    Emin=-2 * _MAX_EXPONENT,
    Emax=2 * _MAX_EXPONENT,
    traps=[],
)

# Decimal signals caught and re-reported as ValueError; they are raised by the
# operations above when a trap is enabled, never by the module's own contexts.
_DECIMAL_ERRORS = (InvalidOperation, DivisionByZero, Overflow)

_MISSING = object()
_ONE = Decimal(1)
_THRESHOLD_ALIASES = ("threshold", "materiality_threshold", "materiality")
_PCT_THRESHOLD_ALIASES = ("pct_threshold", "percent_threshold", "percent_materiality")
_RANK_ALL_ALIASES = ("rank_all", "include_all_in_rank")


def _netuid(key: Any) -> int:
    """Normalize an emission-vector key to a non-negative int netuid."""
    if isinstance(key, bool):
        raise TypeError("netuid must be an int or digit string, got bool")
    if isinstance(key, int):
        if key < 0:
            raise ValueError(f"netuid must be >= 0, got {key}")
        return key
    if isinstance(key, str):
        text = key.strip()
        if text.isascii() and text.isdigit():
            return int(text)
        raise ValueError(f"netuid {key!r} is not a digit string")
    raise TypeError(f"netuid must be an int or digit string, got {type(key).__name__}")


def _fits(value: Decimal) -> bool:
    """Return whether a finite Decimal's exponent is within the supported range.

    ``is_finite`` is checked first by the callers; NaN and infinities have no
    meaningful exponent and are treated as out of range here.
    """
    if not value.is_finite():
        return True  # reported by the caller's finiteness check
    return -_MAX_EXPONENT <= value.adjusted() <= _MAX_EXPONENT


def _emission(value: Any, field: str) -> Decimal:
    """Coerce ``int``, ``Decimal`` or ``str`` to a finite non-negative Decimal.

    Creation runs under a wide, permissive local context so a caller's
    precision, traps or exponent limits cannot change how inputs are read.
    """
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an int, Decimal or str, got bool")
    if not isinstance(value, (int, str, Decimal)):
        raise TypeError(
            f"{field} must be an int, Decimal or str, got {type(value).__name__}"
        )
    with localcontext(_WIDE):
        try:
            result = Decimal(value)
        except _DECIMAL_ERRORS:
            raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
        if not _fits(result):
            raise ValueError(f"{field} is out of the supported range: {value!r}")
        if not result.is_finite():
            raise ValueError(f"{field} must be finite, got {value!r}")
        if result < 0:
            raise ValueError(f"{field} must be non-negative, got {value!r}")
        return result


def _decimal_option(value: Any, name: str) -> Decimal:
    """Coerce a non-negative threshold (int, Decimal, float or str) to Decimal.

    Construction and evaluation run under a wide, permissive local context so
    a caller's precision or traps (for example a low ``Emax``) cannot make a
    valid threshold fail; values beyond the supported exponent range are
    reported as :class:`ValueError`.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a Decimal, int, float or str, got bool")
    with localcontext(_WIDE):
        if isinstance(value, Decimal):
            try:
                result = +value
            except _DECIMAL_ERRORS:
                raise ValueError(f"{name} is not a usable decimal number: {value!r}") from None
        elif isinstance(value, (int, float, str)):
            try:
                result = Decimal(str(value))
            except _DECIMAL_ERRORS:
                raise ValueError(f"{name} is not a valid decimal number: {value!r}") from None
        else:
            raise TypeError(
                f"{name} must be a Decimal, int, float or str, got {type(value).__name__}"
            )
        if not _fits(result):
            raise ValueError(f"{name} is out of the supported range: {value!r}")
        if not result.is_finite():
            raise ValueError(f"{name} must be finite, got {value!r}")
        if result < 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        return result


def _normalize_vector(value: Any, label: str) -> dict[int, Decimal]:
    """Return ``{netuid: Decimal amount}`` with validated keys and values."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    mapping = value
    result: dict[int, Decimal] = {}
    for key, raw in mapping.items():
        netuid = _netuid(key)
        if netuid in result:
            raise ValueError(f"{label} has duplicate netuid {netuid}")
        result[netuid] = _emission(raw, f"{label}[{key!r}]")
    return result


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


def _context(precision: int) -> Context:
    """Return the module-private working context with the given precision."""
    return Context(
        prec=max(precision, _WIDE.prec),
        rounding=ROUND_HALF_EVEN,
        Emin=_WIDE.Emin,
        Emax=_WIDE.Emax,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )


def _subtract(before: Decimal, after: Decimal) -> Decimal:
    """Return the exact ``after - before`` for validated in-range amounts.

    Parsed exponents are capped at ``_MAX_EXPONENT`` and the working context
    spans twice that, so aligning both operands never overflows.  Enough
    precision is requested for the full digit length of both operands plus
    the exponent gap between them, so the difference is exact.
    """
    before_exp = before.adjusted()
    after_exp = after.adjusted()
    precision = max(before_exp, after_exp) - min(before_exp, after_exp)
    precision += max(len(before.as_tuple().digits), len(after.as_tuple().digits))
    with localcontext(_context(precision)):
        return after - before


def _percent(before: Decimal, after: Decimal, change: Decimal) -> Decimal | None:
    """Return the signed relative change in percent rounded to the quantum.

    ``change`` is the precomputed ``after - before``.  ``None`` when
    ``before`` is zero because the relative change is undefined.
    """
    if before == 0:
        return None
    if change == 0:
        return _ZERO
    # Every operand exponent is bounded by _MAX_EXPONENT, so a precision of
    # four times that bound (plus the change's digit count) keeps the quotient
    # exact to far below the two displayed decimals before half-even rounding.
    precision = 4 * _MAX_EXPONENT + len(change.as_tuple().digits)
    with localcontext(_context(precision)):
        raw = (_HUNDRED * change) / before
        return raw.quantize(PERCENT_QUANTUM, rounding=ROUND_HALF_EVEN)


def _is_material(
    before: Decimal,
    delta: Decimal,
    rounded_percent: Decimal | None,
    threshold: Decimal,
    *,
    use_rounded: bool,
) -> bool:
    """Return whether a netuid meets the materiality ``threshold``.

    The relative test is exact: ``|delta| >= threshold * before`` (the
    threshold is a fraction, so ``Decimal("0.05")`` means 5 percent).  With
    ``use_rounded=True`` the threshold is a percentage and is compared with
    the already rounded ``percent_delta`` instead.  A netuid absent from the
    older epoch (``before == 0``) has no relative change; it is material
    whenever its emission changed, and any netuid is material under a zero
    threshold.
    """
    if threshold == 0:
        # Under the percent rule an unchanged netuid is reported with a zero
        # percent delta; with no prior emission there is nothing to compare.
        return True if not use_rounded else (before != 0 or delta != 0)
    if before == 0:
        return delta != 0
    if use_rounded:
        assert rounded_percent is not None
        return abs(rounded_percent) >= threshold
    # The products are exact integer comparisons: compare as fractions so no
    # context precision or exponent limit can round either side.
    with localcontext(_WIDE):
        delta_num, delta_den = abs(delta).as_integer_ratio()
        threshold_num, threshold_den = threshold.as_integer_ratio()
        before_num, before_den = before.as_integer_ratio()
    return delta_num * threshold_den * before_den >= threshold_num * before_num * delta_den


@dataclass(frozen=True)
class EmissionDelta:
    """Emission change of one subnet between two epochs.

    Attributes:
        netuid: Subnet identifier the delta belongs to.
        before: Emission in the older epoch (``Decimal``; zero if absent).
        after: Emission in the newer epoch (``Decimal``; zero if dissolved).
        abs_delta: ``after - before`` as a signed ``Decimal``, exact.
        percent_delta: Signed relative change in percent rounded half-to-even
            to :data:`PERCENT_QUANTUM`, or ``None`` when ``before`` is zero.
        material: ``True`` when the netuid is flagged as material.
    """

    netuid: int
    before: Decimal
    after: Decimal
    abs_delta: Decimal
    percent_delta: Decimal | None
    material: bool


def _ratio(numerator: Decimal, denominator: Decimal) -> Fraction:
    """Return the exact rational ``|numerator| / denominator``.

    Both operands are converted under the module's wide context so a caller's
    exponent limits cannot make the conversion fail.
    """
    with localcontext(_WIDE):
        top = Fraction(abs(numerator))
        bottom = Fraction(denominator)
    return top / bottom


def _exact_ratio(delta: EmissionDelta) -> tuple[int, Fraction]:
    """Exact ranking key for the relative size of a change.

    Netuids with a non-zero ``before`` are compared by the exact rational
    ``|abs_delta| / before`` (as a ``Fraction``, never rounded).  A netuid that
    is new in the newer epoch (``before == 0``) has an unbounded relative
    change and is ordered by ``|abs_delta|`` ahead of the others; one with
    both ``before == 0`` and ``abs_delta == 0`` ranks behind everything.
    """
    if delta.before > 0:
        return (0, _ratio(delta.abs_delta, delta.before))
    if delta.abs_delta != 0:
        return (-1, _ratio(delta.abs_delta, _ONE))
    return (1, Fraction(0))


def _rank_key(
    delta: EmissionDelta, use_rounded_percent: bool
) -> tuple[int, Fraction, Fraction, int]:
    """Sort key placing the biggest movers first, ties broken by netuid."""
    if use_rounded_percent:
        rounded = delta.percent_delta
        if rounded is None:
            group = 1 if delta.abs_delta != 0 else 2
            magnitude = _ratio(delta.abs_delta, _ONE)
        else:
            group, magnitude = 0, _ratio(rounded, _ONE)
    else:
        group, magnitude = _exact_ratio(delta)
    return (group, -magnitude, -_ratio(delta.abs_delta, _ONE), delta.netuid)


def detect_emission_deltas(
    before: Mapping[Any, Any],
    after: Mapping[Any, Any],
    *,
    threshold: Any = DEFAULT_THRESHOLD,
    pct_threshold: Any = _MISSING,
    rank_all: bool = False,
    **extra_options: Any,
) -> list[EmissionDelta]:
    """Compare two per-subnet epoch emission vectors and rank the movers.

    ``before`` and ``after`` map netuid (int or digit string) to the emission
    of that subnet in the older and newer epoch.  A netuid missing from one
    epoch is treated as emission ``0``, so subnet registrations and
    dissolutions are reported too.  Values must be finite non-negative
    ``int``, ``Decimal`` or decimal ``str`` amounts.

    Keyword arguments:
        threshold: Materiality threshold as a fraction, default
            :data:`DEFAULT_THRESHOLD` (``Decimal("0.05")``, i.e. 5 percent).  A
            netuid is material when its relative change is at least the
            threshold; one with ``before == 0`` is material when its delta is
            non-zero.  Accepts ``Decimal``, ``int``, ``float`` or ``str``;
            ``materiality_threshold`` is an accepted alias.
        pct_threshold: Optional percentage threshold compared with
            ``percent_delta`` after it is rounded to two decimals.  Combined
            with ``threshold`` (a netuid is material when either matches).
            Accepts ``percent_threshold``.
        rank_all: When ``True`` the returned rank list contains every netuid
            in either epoch, material subnets first; default ``False``
            returns only material subnets.

    The returned list is the rank list of biggest movers: material subnets
    sorted by decreasing relative size of the change, ties broken by
    decreasing ``|abs_delta|`` and then increasing netuid.  The relative size
    is the exact ``|abs_delta| / before``; when ``pct_threshold`` is given the
    rounded ``percent_delta`` that was compared is used instead.  A subnet
    that is new in the newer epoch ranks first (its relative increase is
    unbounded), ordered by ``|abs_delta|``.  The caller's mappings are never
    mutated.

    Raises:
        TypeError: for non-mapping vectors, bool/float/badly typed values or
            options, or conflicting alias arguments.
        ValueError: for negative or duplicate netuids, malformed netuid
            strings, negative, NaN or infinite emission amounts and
            thresholds.
    """
    all_options: dict[str, Any] = dict(extra_options)
    # A threshold left at its default does not conflict with an alias such as
    # materiality_threshold; passing threshold explicitly alongside an alias
    # is rejected as conflicting.
    if threshold is not DEFAULT_THRESHOLD:
        all_options["threshold"] = threshold
    if pct_threshold is not _MISSING:
        all_options["pct_threshold"] = pct_threshold
    if rank_all is not False:
        all_options["rank_all"] = rank_all
    allowed = _THRESHOLD_ALIASES + _PCT_THRESHOLD_ALIASES + _RANK_ALL_ALIASES
    _check_no_extra(all_options, allowed, "detect_emission_deltas")

    raw_threshold = _pick(all_options, _THRESHOLD_ALIASES, "detect_emission_deltas")
    materiality = (
        DEFAULT_THRESHOLD
        if raw_threshold is _MISSING
        else _decimal_option(raw_threshold, "threshold")
    )
    raw_pct = _pick(all_options, _PCT_THRESHOLD_ALIASES, "detect_emission_deltas")
    percent_materiality = None if raw_pct is _MISSING else _decimal_option(raw_pct, "pct_threshold")

    raw_rank_all = _pick(all_options, _RANK_ALL_ALIASES, "detect_emission_deltas")
    if raw_rank_all is _MISSING:
        include_unchanged = False
    elif isinstance(raw_rank_all, bool):
        include_unchanged = raw_rank_all
    else:
        raise TypeError(f"rank_all must be a bool, got {type(raw_rank_all).__name__}")

    before_values = _normalize_vector(before, "before")
    after_values = _normalize_vector(after, "after")

    deltas: list[EmissionDelta] = []
    for netuid in sorted(set(before_values) | set(after_values)):
        old = before_values.get(netuid, _ZERO)
        new = after_values.get(netuid, _ZERO)
        change = _subtract(old, new)
        rounded_percent = _percent(old, new, change)
        material = _is_material(old, change, rounded_percent, materiality, use_rounded=False)
        if percent_materiality is not None and _is_material(
            old, change, rounded_percent, percent_materiality, use_rounded=True
        ):
            material = True
        deltas.append(
            EmissionDelta(
                netuid=netuid,
                before=old,
                after=new,
                abs_delta=change,
                percent_delta=rounded_percent,
                material=material,
            )
        )

    flagged = [delta for delta in deltas if delta.material or include_unchanged]
    flagged.sort(key=lambda delta: _rank_key(delta, percent_materiality is not None))
    return flagged
