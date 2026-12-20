"""Monitor subnet emission concentration across observation windows (stdlib only).

An *observation* records one subnet's emission with the observation window it
was taken in:

* ``netuid`` (required) -- subnet identifier, a non-negative ``int`` or a
  digit ``str`` such as ``"7"``.
* ``emission`` (required) -- emission the subnet received, a finite
  non-negative ``int``, ``Decimal`` or decimal ``str``.  ``float`` and ``bool``
  are rejected because their binary representation is not exact.
* ``window`` (optional) -- observation window label, a non-empty string such
  as ``"epoch-420"`` or a non-negative ``int`` (block, epoch or window
  number).  Labels are stripped; integer labels and their digit-string
  spellings name the same window.
* ``block`` (optional) -- block number as an alternative window label
  (non-negative ``int``).  Used only when ``window`` is absent.

An observation may be an :class:`EmissionObservation`, a mapping with those
keys, or an object exposing the same attributes.  Observations that name
neither ``window`` nor ``block`` -- and observations labelled with the text
``"default"`` -- form the single :data:`DEFAULT_WINDOW` window
(``"default"``); observations that carry any other label are never mixed
into it.

:func:`monitorEmissionConcentration` groups the observations by window and
totals each subnet's emission within the window.  For every window it then
flags the subnets whose share of the window's total emission reaches a
concentration threshold, using the exact :class:`fractions.Fraction` /
:class:`~decimal.Decimal` arithmetic of
:func:`subnet_upgrade_radar.emission_concentration_alert.build_emission_concentration_alerts`:

* ``"warning"`` -- share >= ``thresholds["warning"]``.
* ``"critical"`` -- share >= ``thresholds["critical"]``.
* ``"severe"`` (optional) -- share >= ``thresholds["severe"]``.

A subnet is reported once per window, at its most severe reached tier.  Shares
are fractions of the window total (``0.25`` is a quarter); the test is
inclusive and uses the exact share.  A window whose total emission is zero
(missing, empty or all-zero observations) yields no alerts.

Alerts are :class:`ConcentrationAlert` records ordered deterministically:
ascending window order, then most severe first, then by decreasing share, then
by increasing netuid -- so the result is independent of the order in which the
observations arrive.  Windows are ordered with :data:`DEFAULT_WINDOW` first,
then ascending numeric labels, then ascending text labels.

Options are passed either as an ``options`` mapping or as keyword arguments;
the keyword argument wins when both name the same option.  ``thresholds``
accepts a mapping of tier name to minimum share fraction (see
:func:`build_emission_concentration_alerts`), ``window`` limits the monitor to
one window, and ``include_windows`` / ``exclude_windows`` select windows by
label.  Unknown options and conflicting aliases raise ``TypeError``.

Everything here is pure: no I/O, no clocks, no randomness, and the caller's
Decimal context cannot change a result.  Equal inputs always produce equal
alerts.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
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
from typing import Any

from .emission_concentration_alert import (
    SHARE_QUANTUM,
    EmissionConcentrationAlert,
    build_emission_concentration_alerts,
)

__all__ = [
    "DEFAULT_WINDOW",
    "ConcentrationAlert",
    "EmissionObservation",
    "monitorEmissionConcentration",
    "monitor_emission_concentration",
]

DEFAULT_WINDOW = "default"
"""Window label for observations that name neither ``window`` nor ``block``."""

_MAX_EXPONENT = 999_999
_WIDE = Context(
    prec=60,
    rounding=ROUND_HALF_EVEN,
    Emin=-2 * _MAX_EXPONENT,
    Emax=2 * _MAX_EXPONENT,
    traps=[],
)
_DECIMAL_ERRORS = (InvalidOperation, DivisionByZero, Overflow)
_HUNDRED = Decimal(100)
_ZERO = Decimal(0)

_MISSING = object()
_THRESHOLD_ALIASES = ("thresholds",)
_WINDOW_ALIASES = ("window",)
_INCLUDE_ALIASES = ("include_windows", "windows")
_EXCLUDE_ALIASES = ("exclude_windows",)
_ALLOWED_OPTIONS = (
    _THRESHOLD_ALIASES + _WINDOW_ALIASES + _INCLUDE_ALIASES + _EXCLUDE_ALIASES
)

_OBSERVATION_FIELDS = ("netuid", "emission", "window", "block")
_REQUIRED_FIELDS = ("netuid", "emission")


def _netuid(value: Any, where: str) -> int:
    """Return ``value`` as a non-negative int netuid (plain int or digit string)."""
    if isinstance(value, bool):
        raise TypeError(f"{where}: netuid must be an int or digit string, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{where}: netuid must be >= 0, got {value}")
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit():
            return int(text)
        raise ValueError(f"{where}: netuid {value!r} is not a digit string")
    raise TypeError(
        f"{where}: netuid must be an int or digit string, got {type(value).__name__}"
    )


def _fits(value: Decimal) -> bool:
    """Return whether a finite Decimal's exponent is within the supported range."""
    return -_MAX_EXPONENT <= value.adjusted() <= _MAX_EXPONENT


def _emission(value: Any, where: str) -> Decimal:
    """Coerce ``int``, ``Decimal`` or decimal ``str`` to a finite non-negative Decimal."""
    if isinstance(value, bool):
        raise TypeError(f"{where}: emission must be an int, Decimal or str, got bool")
    if isinstance(value, Decimal):
        with localcontext(_WIDE):
            try:
                result = +value
            except _DECIMAL_ERRORS:
                raise ValueError(f"{where}: emission is not a valid decimal: {value!r}") from None
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        with localcontext(_WIDE):
            try:
                result = Decimal(value)
            except _DECIMAL_ERRORS:
                raise ValueError(f"{where}: emission is not a valid decimal: {value!r}") from None
    else:
        raise TypeError(
            f"{where}: emission must be an int, Decimal or str, got {type(value).__name__}"
        )
    if not result.is_finite():
        raise ValueError(f"{where}: emission must be finite, got {value!r}")
    if result != 0 and not _fits(result):
        raise ValueError(f"{where}: emission is out of the supported range: {value!r}")
    if result < 0:
        raise ValueError(f"{where}: emission must be non-negative, got {value!r}")
    return result


def _window_label(value: Any, where: str) -> tuple[int, Any]:
    """Return a normalized window key ``(kind, label)`` used for ordering.

    ``kind`` is ``0`` for the default window, ``1`` for numeric labels (int or
    digit string) and ``2`` for text labels, which keeps the ordering total and
    independent of the input order.
    """
    if isinstance(value, bool):
        raise TypeError(f"{where}: window label must be a str or int, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{where}: window label must be >= 0, got {value}")
        return (1, value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{where}: window label must not be empty")
        if text.isascii() and text.isdigit():
            return (1, int(text))
        if text == DEFAULT_WINDOW:
            # An explicit "default" label names the same bucket as observations
            # that carry no window at all.
            return (0, DEFAULT_WINDOW)
        return (2, text)
    raise TypeError(f"{where}: window label must be a str or int, got {type(value).__name__}")


def _has_field(source: Any, name: str) -> bool:
    """Return whether ``source`` defines ``name`` as a key or attribute."""
    if isinstance(source, Mapping):
        return name in source
    return hasattr(source, name)


@dataclass(frozen=True)
class EmissionObservation:
    """One subnet emission sample taken in one observation window.

    A plain record: :func:`monitorEmissionConcentration` validates every field
    it is given, so the constructor stores the values unchanged.

    Attributes:
        netuid: Subnet identifier (non-negative ``int`` or digit ``str``).
        emission: Emission the subnet received (``int``, ``Decimal`` or decimal
            ``str``, non-negative).
        window: Observation window label (non-empty ``str`` or non-negative
            ``int``); ``None`` falls back to :attr:`block` or, when that is
            also ``None``, to :data:`DEFAULT_WINDOW`.
        block: Optional block number used as the window label when ``window``
            is ``None``.
    """

    netuid: int
    emission: Decimal
    window: str | int | None = None
    block: int | None = None


@dataclass(frozen=True)
class ConcentrationAlert:
    """One subnet whose emission share reached a threshold tier in a window.

    Attributes:
        window: Observation window label the alert belongs to.
        netuid: Subnet identifier.
        severity: ``warning``, ``critical`` or ``severe``.
        share: Share of the window's total emission, as a fraction quantized to
            the sibling module's share quantum (``0.25`` is a quarter).
        share_pct: The same share in percent (``25``), quantized the same way.
        threshold: The fraction threshold of the reached tier.
        emission: The subnet's total emission in the window (``Decimal``).
        total_emission: Total emission of the window (``Decimal``).
        detail: Human-readable one-line explanation.
    """

    window: str
    netuid: int
    severity: str
    share: Decimal
    share_pct: Decimal
    threshold: Decimal
    emission: Decimal
    total_emission: Decimal
    detail: str


def _window_text(key: tuple[int, Any]) -> str:
    """Return the display label of a normalized window key."""
    kind, label = key
    if kind == 0:
        return DEFAULT_WINDOW
    return str(label)


def _normalize_observation(observation: Any, index: int) -> tuple[tuple[int, Any], int, Decimal]:
    """Return ``(window key, netuid, emission)`` for one observation."""
    where = f"observation {index}"
    if isinstance(observation, Mapping):
        missing = [name for name in _REQUIRED_FIELDS if name not in observation]
        if missing:
            raise ValueError(f"{where}: missing required field(s): {', '.join(missing)}")
        values = {name: observation[name] for name in _OBSERVATION_FIELDS if name in observation}
    elif isinstance(observation, EmissionObservation) or any(
        _has_field(observation, name) for name in _REQUIRED_FIELDS
    ):
        values = {
            name: getattr(observation, name)
            for name in _OBSERVATION_FIELDS
            if _has_field(observation, name)
        }
        missing = [name for name in _REQUIRED_FIELDS if name not in values]
        if missing:
            raise ValueError(f"{where}: missing required attribute(s): {', '.join(missing)}")
    else:
        raise TypeError(
            f"{where}: must be an EmissionObservation or a mapping, got {type(observation).__name__}"
        )

    netuid = _netuid(values["netuid"], where)
    emission = _emission(values["emission"], f"{where} subnet {netuid}")

    raw_window = values.get("window")
    raw_block = values.get("block")
    if raw_window is not None:
        key = _window_label(raw_window, f"{where} subnet {netuid}")
    elif raw_block is not None:
        if isinstance(raw_block, bool) or not isinstance(raw_block, int):
            raise TypeError(
                f"{where} subnet {netuid}: block must be an int, got {type(raw_block).__name__}"
            )
        if raw_block < 0:
            raise ValueError(f"{where} subnet {netuid}: block must be >= 0, got {raw_block}")
        key = (1, raw_block)
    else:
        key = (0, DEFAULT_WINDOW)
    return key, netuid, emission


def _as_observations(observations: Any) -> list[Any]:
    """Materialize and type-check the observation iterable."""
    if isinstance(observations, (str, bytes, bytearray, Mapping)):
        raise TypeError("observations must be an iterable of observations")
    try:
        return list(observations)
    except TypeError:
        raise TypeError(
            f"observations must be an iterable of observations, got {type(observations).__name__}"
        ) from None


def _collect_options(options: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the ``options`` mapping with keyword arguments (keywords win)."""
    merged: dict[str, Any] = {}
    if options is not None:
        if not isinstance(options, Mapping):
            raise TypeError(f"options must be a mapping, got {type(options).__name__}")
        for key, value in options.items():
            if not isinstance(key, str):
                raise TypeError(f"option names must be strings, got {type(key).__name__}")
            merged[key] = value
    for key, value in kwargs.items():
        merged[key] = value
    return merged


def _check_no_extra(options: Mapping[str, Any]) -> None:
    extra = sorted(name for name in options if name not in _ALLOWED_OPTIONS)
    if extra:
        raise TypeError(
            f"monitorEmissionConcentration() got unexpected keyword argument(s): {', '.join(extra)}"
        )


def _pick(options: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    """Return the single supplied value among ``aliases`` (or ``_MISSING``)."""
    found = [(name, options[name]) for name in aliases if name in options]
    if len(found) > 1:
        names = ", ".join(name for name, _ in found)
        raise TypeError(f"monitorEmissionConcentration() got conflicting arguments: {names}")
    return found[0][1] if found else _MISSING


def _window_filter(raw: Any, name: str) -> frozenset[tuple[int, Any]]:
    """Return the set of normalized window keys named by a filter option."""
    if isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be an iterable of window labels")
    try:
        items = list(raw)
    except TypeError:
        raise TypeError(
            f"{name} must be an iterable of window labels, got {type(raw).__name__}"
        ) from None
    return frozenset(_window_label(item, name) for item in items)


def _detail(
    window: str,
    netuid: int,
    share_pct: Decimal,
    threshold_pct: Decimal,
    severity: str,
) -> str:
    return (
        f"Subnet {netuid} holds {share_pct}% of emission in window {window!r} "
        f"(at or above the {threshold_pct}% {severity} threshold)."
    )


def _validate_thresholds(thresholds: Any) -> None:
    """Validate ``thresholds`` with the sibling builder before the observations.

    The shared builder validates its thresholds before it reads the snapshot,
    so an empty snapshot fails fast on bad thresholds without duplicating the
    tier rules here.
    """
    build_emission_concentration_alerts({}, thresholds=thresholds)


def _add_amounts(left: Decimal, right: Decimal) -> Decimal:
    """Return the exact ``left + right``, independent of the caller's context."""
    with localcontext(_WIDE):
        return left + right


def _sum_amounts(amounts: Iterable[Decimal]) -> Decimal:
    """Return the exact total of ``amounts``, independent of the caller's context."""
    with localcontext(_WIDE):
        total = _ZERO
        for amount in amounts:
            total += amount
        return total


def _alerts_for_window(
    window: tuple[int, Any],
    by_netuid: Mapping[int, Decimal],
    *,
    thresholds: Any,
) -> list[ConcentrationAlert]:
    """Flag and order the subnets of one window snapshot."""
    window_name = _window_text(window)
    base: list[EmissionConcentrationAlert] = build_emission_concentration_alerts(
        by_netuid, thresholds=thresholds
    )
    if not base:
        return []
    total = _sum_amounts(by_netuid.values())
    alerts: list[ConcentrationAlert] = []
    for alert in base:
        with localcontext(_WIDE):
            threshold_pct = (alert.threshold * _HUNDRED).quantize(
                SHARE_QUANTUM, rounding=ROUND_HALF_EVEN
            )
        alerts.append(
            ConcentrationAlert(
                window=window_name,
                netuid=alert.netuid,
                severity=alert.severity,
                share=alert.share,
                share_pct=alert.share_pct,
                threshold=alert.threshold,
                emission=alert.emission if alert.emission is not None else by_netuid[alert.netuid],
                total_emission=total,
                detail=_detail(
                    window_name, alert.netuid, alert.share_pct, threshold_pct, alert.severity
                ),
            )
        )
    return alerts


def monitorEmissionConcentration(
    observations: Iterable[Any],
    options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> list[ConcentrationAlert]:
    """Monitor subnet emission concentration across observation windows.

    ``observations`` is an iterable of :class:`EmissionObservation` records or
    mappings (see the module docstring for the accepted shape).  Observations
    are grouped by observation window, each subnet's emission is totalled
    inside the window, and every subnet whose share of the window total reaches
    a threshold tier is reported as a :class:`ConcentrationAlert`.  Several
    observations of the same subnet in the same window are added together, so
    repeated samples never look like separate subnets.

    ``options`` is an optional mapping of options, and keyword arguments name
    the same options (a keyword wins over the mapping):

    * ``thresholds`` -- mapping of tier name to minimum share fraction; ``None``
      (the default) selects the sibling module's default thresholds.  See
      :func:`build_emission_concentration_alerts` for validation rules.
    * ``window`` -- monitor only this single window label.
    * ``include_windows`` (alias ``windows``) -- iterable of window labels to
      monitor; other windows are ignored.
    * ``exclude_windows`` -- iterable of window labels to skip.

    Returns alerts ordered by ascending window, then most severe first, then by
    decreasing share, then by increasing netuid.  Windows whose total emission
    is zero yield no alerts.  The caller's inputs are never mutated.

    Raises:
        TypeError: for a non-iterable observations argument, malformed
            observations or window labels, a non-mapping ``options``, a
            non-mapping ``thresholds``, bool/float/badly typed emission values,
            or unknown or conflicting options.
        ValueError: for missing required fields, negative netuids or blocks,
            malformed netuid strings, negative/NaN/infinite/out-of-range
            emissions, empty window labels, or invalid thresholds.
    """
    merged = _collect_options(options, kwargs)
    _check_no_extra(merged)

    raw_thresholds = _pick(merged, _THRESHOLD_ALIASES)
    thresholds = None if raw_thresholds is _MISSING else raw_thresholds
    _validate_thresholds(thresholds)
    raw_window = _pick(merged, _WINDOW_ALIASES)
    selected_window: tuple[int, Any] | None = None
    if raw_window is not _MISSING:
        if raw_window is None:
            raise TypeError("window option must be a window label, not None")
        selected_window = _window_label(raw_window, "window option")
    raw_include = _pick(merged, _INCLUDE_ALIASES)
    include = None if raw_include is _MISSING else _window_filter(raw_include, "include_windows")
    raw_exclude = _pick(merged, _EXCLUDE_ALIASES)
    exclude = None if raw_exclude is _MISSING else _window_filter(raw_exclude, "exclude_windows")

    items = _as_observations(observations)
    windows: dict[tuple[int, Any], dict[int, Decimal]] = {}
    for index, observation in enumerate(items):
        key, netuid, emission = _normalize_observation(observation, index)
        amounts = windows.setdefault(key, {})
        amounts[netuid] = _add_amounts(amounts.get(netuid, _ZERO), emission)

    alerts: list[ConcentrationAlert] = []
    for key in sorted(windows):
        if selected_window is not None and key != selected_window:
            continue
        if include is not None and key not in include:
            continue
        if exclude is not None and key in exclude:
            continue
        alerts.extend(_alerts_for_window(key, windows[key], thresholds=thresholds))
    return alerts


#: Snake-case alias for :func:`monitorEmissionConcentration`.
monitor_emission_concentration = monitorEmissionConcentration
