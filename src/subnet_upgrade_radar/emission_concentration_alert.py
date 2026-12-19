"""Emission concentration alerts for a per-subnet emission snapshot (stdlib only).

A snapshot is a mapping ``{netuid: emission}`` describing how much emission
each subnet received in one epoch.  Netuids may be plain non-negative ``int``
values or digit strings such as ``"7"``; amounts must be finite non-negative
``int``, ``Decimal`` or decimal ``str`` values.  Floats and ``bool`` are
rejected because their binary representation is not exact.

Each subnet's share is its emission as a fraction of the snapshot total
(``emission / total``).  Shares are worked out with :class:`fractions.Fraction`
and exact, context-independent ``Decimal`` division, so they never drift the
way float division does.  When the snapshot is empty or its total is zero,
every subnet holds share zero and no alert is raised.

:func:`build_emission_concentration_alerts` flags every subnet whose share is
at least the ``"warning"`` threshold.  Severity tiers *escalate* with share:

* ``"warning"`` -- share >= ``thresholds["warning"]``.
* ``"critical"`` -- share >= ``thresholds["critical"]``.
* ``"severe"`` (optional) -- share >= ``thresholds["severe"]``.

``thresholds`` is a mapping of tier name to the minimum share fraction that
triggers it (``Decimal("0.25")`` means a 25% share; the largest allowed value
is ``Decimal("1")``).  ``"warning"`` and ``"critical"`` are required, the only
other accepted key is the optional ``"severe"``, and the thresholds must
strictly increase in that severity order.  The test is inclusive: a subnet
whose share equals a threshold reaches that tier, and a subnet is reported
once, at its most severe reached tier.

Alerts are :class:`EmissionConcentrationAlert` records ordered
deterministically: most severe first, then by decreasing share, then by
increasing netuid.  The ``share`` and ``share_pct`` fields are quantized to
:data:`SHARE_DECIMALS` decimal places (half-to-even) for display, while tier
selection and ordering use the exact share.  ``EmissionShare`` records hold a
precomputed share fraction per subnet and are accepted in place of a mapping
by :func:`build_emission_concentration_alerts`.

Everything here is pure: no I/O, no clocks, no randomness, and the caller's
Decimal context cannot change a result.  Equal snapshots always produce equal
alerts.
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
from types import MappingProxyType
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLDS",
    "MAX_THRESHOLD",
    "SEVERITIES",
    "SEVERITY_CRITICAL",
    "SEVERITY_SEVERE",
    "SEVERITY_WARNING",
    "SHARE_DECIMALS",
    "SHARE_QUANTUM",
    "EmissionConcentrationAlert",
    "EmissionShare",
    "build_emission_concentration_alerts",
]

SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"
SEVERITY_SEVERE = "severe"

SEVERITIES = (SEVERITY_WARNING, SEVERITY_CRITICAL, SEVERITY_SEVERE)
"""Severity tiers from least to most severe."""

_SEVERITY_RANK = {severity: rank for rank, severity in enumerate(SEVERITIES)}

_DEFAULT_THRESHOLD_ITEMS = (
    (SEVERITY_WARNING, Decimal("0.10")),
    (SEVERITY_CRITICAL, Decimal("0.25")),
    (SEVERITY_SEVERE, Decimal("0.50")),
)
"""Default share thresholds: 10% warns, 25% is critical, 50% is severe."""

def _default_thresholds() -> Mapping[str, Decimal]:
    """Return a fresh read-only copy of the default thresholds.

    Returning a new mapping on each call keeps a caller from mutating the
    module's defaults through the value used for a default argument.
    """
    return MappingProxyType(dict(_DEFAULT_THRESHOLD_ITEMS))


DEFAULT_THRESHOLDS: Mapping[str, Decimal] = _default_thresholds()
"""Default share thresholds as a read-only mapping (see ``_DEFAULT_THRESHOLD_ITEMS``)."""

MAX_THRESHOLD = Decimal(1)
"""Largest valid threshold: a share can never exceed the whole emission total."""

SHARE_DECIMALS = 4
"""Decimal places kept on reported shares."""

SHARE_QUANTUM = Decimal(1).scaleb(-SHARE_DECIMALS)
"""Quantum used to round reported shares and percentages."""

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
# Ratios are evaluated with far more digits than are ever displayed; inputs
# are capped at _MAX_EXPONENT, so four times that bound (plus a few guard
# digits) keeps quotients exact to well below the four decimals reported.
_WORK = Context(
    prec=4 * _MAX_EXPONENT + 20,
    rounding=ROUND_HALF_EVEN,
    Emin=_WIDE.Emin,
    Emax=_WIDE.Emax,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)
# Decimal signals caught and re-reported as ValueError; they are raised by the
# operations above when a trap is enabled, never by the module's own contexts.
_DECIMAL_ERRORS = (InvalidOperation, DivisionByZero, Overflow)


def _netuid(key: Any) -> int:
    """Return ``key`` as a non-negative int netuid (plain int or digit string)."""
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
    """Return whether a finite Decimal's exponent is within the supported range."""
    return -_MAX_EXPONENT <= value.adjusted() <= _MAX_EXPONENT


def _decimal(value: Any, field: str, *, allow_float: bool = False) -> Decimal:
    """Coerce ``int``, ``Decimal`` or decimal ``str`` to a finite Decimal.

    ``float`` is accepted only when ``allow_float`` is set (for thresholds),
    because snapshot amounts must be exact.  Creation runs under a wide,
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
        source = value if isinstance(value, str) else str(value)
        with localcontext(_WIDE):
            try:
                result = Decimal(source)
            except _DECIMAL_ERRORS:
                raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        expected = "Decimal, int, float or str" if allow_float else "int, Decimal or str"
        raise TypeError(f"{field} must be a {expected}, got {type(value).__name__}")
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result != 0 and not _fits(result):
        raise ValueError(f"{field} is out of the supported range: {value!r}")
    return result


def _non_negative(value: Any, field: str, *, allow_float: bool = False) -> Decimal:
    """Coerce ``value`` to a finite non-negative Decimal."""
    result = _decimal(value, field, allow_float=allow_float)
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return result


def _rational(value: Decimal) -> Fraction:
    """Return ``value`` as an exact :class:`~fractions.Fraction`."""
    return Fraction(value)


def _ratio_decimal(numerator: Fraction, denominator: Fraction) -> Decimal:
    """Return ``numerator / denominator`` with far more digits than are shown."""
    if denominator == 0:
        return _ZERO
    with localcontext(_WIDE):
        top = Decimal(numerator.numerator) * Decimal(denominator.denominator)
        bottom = Decimal(numerator.denominator) * Decimal(denominator.numerator)
    with localcontext(_WORK):
        return top / bottom


@dataclass(frozen=True)
class EmissionShare:
    """Share of the total emission held by one subnet.

    A plain record: the builder validates every field it is given.
    ``share`` is a fraction of total emission (``Decimal("0.25")`` means a
    quarter of all emission) and ``emission`` is the subnet's raw emission
    amount, when known.  Both are reported on any alert built from the record.
    """

    netuid: int
    share: Decimal
    emission: Decimal | None = None


@dataclass(frozen=True)
class EmissionConcentrationAlert:
    """One subnet whose emission share reached a threshold tier.

    Attributes:
        netuid: Subnet identifier.
        severity: ``warning``, ``critical`` or ``severe``.
        share: Share of total emission that reached the tier, as a fraction
            (``0.25`` is a quarter), quantized to :data:`SHARE_QUANTUM`.
        share_pct: The same share in percent (``25``), quantized to
            :data:`SHARE_QUANTUM`.
        threshold: The fraction threshold of the reached tier.
        emission: The subnet's raw emission amount when known, else ``None``.
        detail: Human-readable one-line explanation.
    """

    netuid: int
    severity: str
    share: Decimal
    share_pct: Decimal
    threshold: Decimal
    emission: Decimal | None
    detail: str


def _normalize_snapshot(shares: Mapping[Any, Any]) -> dict[int, Decimal]:
    """Return ``{netuid: Decimal emission}`` with validated keys and values."""
    if not isinstance(shares, Mapping):
        raise TypeError(f"shares must be a mapping, got {type(shares).__name__}")
    result: dict[int, Decimal] = {}
    for key, raw in shares.items():
        netuid = _netuid(key)
        if netuid in result:
            raise ValueError(f"shares has duplicate netuid {netuid}")
        result[netuid] = _non_negative(raw, f"shares[{key!r}]")
    return result


def _normalize_shares(records: Any) -> dict[int, tuple[Decimal, Decimal | None]]:
    """Return ``{netuid: (share, emission)}`` from EmissionShare records."""
    if isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError("shares must be a mapping or an iterable of EmissionShare records")
    try:
        items = list(records)
    except TypeError:
        raise TypeError(
            f"shares must be a mapping or an iterable of EmissionShare records, got {type(records).__name__}"
        ) from None
    result: dict[int, tuple[Decimal, Decimal | None]] = {}
    for record in items:
        if isinstance(record, EmissionShare):
            netuid_value, share_value, emission_value = record.netuid, record.share, record.emission
        elif isinstance(record, Mapping):
            if "netuid" not in record or "share" not in record:
                raise ValueError("each share record needs 'netuid' and 'share'")
            netuid_value = record["netuid"]
            share_value = record["share"]
            emission_value = record.get("emission")
        else:
            raise TypeError(
                f"each share record must be an EmissionShare or a mapping, got {type(record).__name__}"
            )
        netuid = _netuid(netuid_value)
        if netuid in result:
            raise ValueError(f"shares has duplicate netuid {netuid}")
        share = _non_negative(share_value, f"share of subnet {netuid}")
        if share > MAX_THRESHOLD:
            raise ValueError(f"share of subnet {netuid} must be in [0, 1], got {share_value!r}")
        emission = (
            None
            if emission_value is None
            else _non_negative(emission_value, f"emission of subnet {netuid}")
        )
        result[netuid] = (share, emission)
    return result


def _normalize_thresholds(thresholds: Any) -> dict[str, Decimal]:
    """Validate ``thresholds`` and return it with canonical tier keys.

    ``warning`` and ``critical`` are required and ``severe`` is optional; all
    values must lie in ``(0, 1]`` and strictly increase with severity, since a
    tier whose threshold does not rise above the previous one is unreachable.
    """
    if not isinstance(thresholds, Mapping):
        raise TypeError(f"thresholds must be a mapping, got {type(thresholds).__name__}")
    canonical: dict[str, Decimal] = {}
    for key, raw in thresholds.items():
        if not isinstance(key, str):
            raise TypeError(f"threshold names must be strings, got {type(key).__name__}")
        name = key.strip().lower()
        if name not in _SEVERITY_RANK:
            raise ValueError(f"unknown threshold {key!r}; expected one of {', '.join(SEVERITIES)}")
        if name in canonical:
            raise ValueError(f"threshold {name!r} was given more than once")
        value = _non_negative(raw, f"thresholds[{name!r}]", allow_float=True)
        if not (_ZERO < value <= MAX_THRESHOLD):
            raise ValueError(f"thresholds[{name!r}] must be in (0, 1], got {raw!r}")
        canonical[name] = value

    missing = [name for name in (SEVERITY_WARNING, SEVERITY_CRITICAL) if name not in canonical]
    if missing:
        raise ValueError(f"thresholds is missing required tier(s): {', '.join(missing)}")

    previous: Decimal | None = None
    for name in SEVERITIES:
        if name not in canonical:
            continue
        value = canonical[name]
        if previous is not None and value <= previous:
            raise ValueError(
                "thresholds must increase with severity: "
                f"{name} ({value}) must be greater than the previous tier ({previous})"
            )
        previous = value
    return canonical


def _tier_for_share(share: Fraction, thresholds: Mapping[str, Decimal]) -> str | None:
    """Return the most severe tier whose threshold ``share`` reaches, else None."""
    chosen: str | None = None
    for name in SEVERITIES:
        if name in thresholds and share >= Fraction(thresholds[name]):
            chosen = name
    return chosen


def _alert_for(
    netuid: int,
    exact: Fraction,
    thresholds: Mapping[str, Decimal],
    emission: Decimal | None,
) -> EmissionConcentrationAlert | None:
    """Build the alert for one subnet, or ``None`` when no tier is reached."""
    severity = _tier_for_share(exact, thresholds)
    if severity is None:
        return None
    threshold = thresholds[severity]
    with localcontext(_WORK):
        share = _ratio_decimal(exact, Fraction(1)).quantize(SHARE_QUANTUM, rounding=ROUND_HALF_EVEN)
        share_pct = _ratio_decimal(exact * 100, Fraction(1)).quantize(
            SHARE_QUANTUM, rounding=ROUND_HALF_EVEN
        )
        threshold_pct = (threshold * _HUNDRED).quantize(SHARE_QUANTUM, rounding=ROUND_HALF_EVEN)
    return EmissionConcentrationAlert(
        netuid=netuid,
        severity=severity,
        share=share,
        share_pct=share_pct,
        threshold=threshold,
        emission=emission,
        detail=(
            f"Subnet {netuid} holds {share_pct}% of total emission "
            f"(at or above the {threshold_pct}% {severity} threshold)."
        ),
    )


def _collect(
    shares: Mapping[Any, Any],
    tier_thresholds: Mapping[str, Decimal],
) -> list[EmissionConcentrationAlert]:
    """Flag and order the subnets of a validated snapshot."""
    ranked: list[tuple[int, Fraction, int, EmissionConcentrationAlert]] = []
    if isinstance(shares, Mapping):
        amounts = _normalize_snapshot(shares)
        total = sum(amounts.values(), _ZERO)
        if total != 0:
            for netuid in sorted(amounts):
                exact = Fraction(amounts[netuid]) / Fraction(total)
                alert = _alert_for(netuid, exact, tier_thresholds, amounts[netuid])
                if alert is not None:
                    ranked.append((_SEVERITY_RANK[alert.severity], exact, netuid, alert))
    else:
        records = _normalize_shares(shares)
        total = sum((share for share, _ in records.values()), _ZERO)
        if total != 0:
            for netuid in sorted(records):
                share, emission = records[netuid]
                exact = Fraction(share) / Fraction(total)
                alert = _alert_for(netuid, exact, tier_thresholds, emission)
                if alert is not None:
                    ranked.append((_SEVERITY_RANK[alert.severity], exact, netuid, alert))
    ranked.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))
    return [entry[3] for entry in ranked]


def build_emission_concentration_alerts(
    shares: Any,
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> list[EmissionConcentrationAlert]:
    """Flag subnets whose share of total emission reaches a threshold tier.

    ``shares`` is either a mapping of netuid (int or digit string) to the
    non-negative emission that subnet received (``int``, ``Decimal`` or
    decimal ``str``), or an iterable of :class:`EmissionShare` records (or
    mappings with ``netuid``, ``share`` and optional ``emission``) holding a
    precomputed share fraction per subnet.  Mapping amounts are divided by the
    snapshot total and supplied shares by the sum of all supplied shares; a
    zero total yields no alerts.

    ``thresholds`` maps tier name to the minimum share fraction that triggers
    it; passing ``None`` (the default) selects :data:`DEFAULT_THRESHOLDS`.
    ``warning`` and ``critical`` are required, ``severe`` is optional, every
    value must lie in ``(0, 1]`` and the values must strictly increase with
    severity.  Shares at or above a threshold reach that tier (the test is
    inclusive) and a subnet is reported once, at its most severe tier.

    Returns alerts ordered most severe first, then by decreasing share, then
    by increasing netuid.  The caller's inputs are never mutated.

    Raises:
        TypeError: for a non-mapping/non-iterable snapshot, a non-mapping
            ``thresholds``, bool/float/badly typed emission or share values,
            or non-string tier names.
        ValueError: for negative netuids, duplicate netuids, malformed netuid
            strings, negative/NaN/infinite amounts or shares, shares above 1
            or thresholds outside ``(0, 1]``, unknown tier names, missing
            required tiers, or thresholds that do not strictly increase with
            severity.
    """
    if thresholds is None:
        thresholds = _default_thresholds()
    tier_thresholds = _normalize_thresholds(thresholds)
    return _collect(shares, tier_thresholds)
