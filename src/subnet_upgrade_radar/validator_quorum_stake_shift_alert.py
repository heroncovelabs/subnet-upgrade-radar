"""Epoch-over-epoch stake shift between aligned and holdout validators (stdlib only).

A *snapshot* maps validator hotkey to the stake it holds in one epoch.  The
caller names the *aligned* validators (for example the ones already running an
upgraded runtime); every other validator in either snapshot is a *holdout*.
:func:`detect_stake_shift` compares two epochs and reports how the aligned
group's share of total stake moved, whether that movement crosses the quorum
line, and which validators moved the most stake.

Stakes are finite non-negative ``int``, ``Decimal`` or decimal ``str``
values; ``float`` and ``bool`` are rejected because they are not exact.  A
validator missing from one snapshot holds zero stake in that epoch.  Shares
are computed with :class:`fractions.Fraction`, so severity and quorum checks
are exact; reported shares are quantized to :data:`SHARE_DECIMALS` places.

Severity is driven by the absolute shift of the aligned share, measured as a
fraction of total stake (``Decimal("0.05")`` is five percentage points):

* ``"none"`` -- below the warning threshold and no quorum crossing.
* ``"warning"`` -- shift >= ``warning_shift``.
* ``"critical"`` -- shift >= ``critical_shift``, or the aligned group gained
  or lost quorum between the two epochs.

Everything here is pure and deterministic: no I/O, clocks or randomness.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_CRITICAL_SHIFT",
    "DEFAULT_QUORUM",
    "DEFAULT_TOP_MOVERS",
    "DEFAULT_WARNING_SHIFT",
    "DIRECTION_NONE",
    "DIRECTION_TO_ALIGNED",
    "DIRECTION_TO_HOLDOUT",
    "GROUP_ALIGNED",
    "GROUP_HOLDOUT",
    "SEVERITY_CRITICAL",
    "SEVERITY_NONE",
    "SEVERITY_WARNING",
    "SHARE_DECIMALS",
    "SIGNATURE",
    "StakeShiftReport",
    "ValidatorStakeMove",
    "detect_stake_shift",
    "format_stake_shift_alert",
]

GROUP_ALIGNED = "aligned"
GROUP_HOLDOUT = "holdout"

DIRECTION_TO_ALIGNED = "toward_aligned"
DIRECTION_TO_HOLDOUT = "toward_holdout"
DIRECTION_NONE = "none"

SEVERITY_NONE = "none"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

DEFAULT_WARNING_SHIFT = Decimal("0.05")
DEFAULT_CRITICAL_SHIFT = Decimal("0.15")
DEFAULT_QUORUM = Decimal("0.5")
DEFAULT_TOP_MOVERS = 5

SHARE_DECIMALS = 6
_SHARE_QUANTUM = Decimal(1).scaleb(-SHARE_DECIMALS)

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class ValidatorStakeMove:
    """Stake change of one validator between the two epochs."""

    hotkey: str
    group: str
    stake_before: Decimal
    stake_after: Decimal
    delta: Decimal


@dataclass(frozen=True)
class StakeShiftReport:
    """Aligned-versus-holdout stake movement between two epochs.

    Attributes:
        previous_epoch / current_epoch: Epoch numbers being compared.
        aligned_stake_before / aligned_stake_after: Total aligned stake.
        holdout_stake_before / holdout_stake_after: Total holdout stake.
        aligned_share_before / aligned_share_after: Aligned fraction of total
            stake (``0`` when an epoch has no stake), quantized for display.
        shift: ``aligned_share_after - aligned_share_before``, quantized.
        direction: ``toward_aligned``, ``toward_holdout`` or ``none``.
        quorum: Aligned share needed for quorum.
        quorum_before / quorum_after: Whether the aligned group held quorum.
        severity: ``none``, ``warning`` or ``critical``.
        top_movers: Largest absolute per-validator stake changes.
        detail: One-line human-readable summary.
    """

    previous_epoch: int
    current_epoch: int
    aligned_stake_before: Decimal
    aligned_stake_after: Decimal
    holdout_stake_before: Decimal
    holdout_stake_after: Decimal
    aligned_share_before: Decimal
    aligned_share_after: Decimal
    shift: Decimal
    direction: str
    quorum: Decimal
    quorum_before: bool
    quorum_after: bool
    severity: str
    top_movers: tuple[ValidatorStakeMove, ...]
    detail: str

    @property
    def alert(self) -> bool:
        """Return whether the shift warrants an alert."""
        return self.severity != SEVERITY_NONE


def _epoch(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _hotkey(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty hotkey")
    return text


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal, str)):
        raise TypeError(f"{field} must be an int, Decimal or str, got {type(value).__name__}")
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _stake(value: Any, field: str) -> Decimal:
    result = _decimal(value, field)
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return result


def _fraction_in_unit(value: Any, field: str) -> Decimal:
    result = _decimal(value, field)
    if not (0 < result <= 1):
        raise ValueError(f"{field} must be in (0, 1], got {value!r}")
    return result


def _snapshot(snapshot: Any, field: str) -> dict[str, Decimal]:
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"{field} must be a mapping, got {type(snapshot).__name__}")
    result: dict[str, Decimal] = {}
    for key, raw in snapshot.items():
        hotkey = _hotkey(key, f"{field} hotkey")
        if hotkey in result:
            raise ValueError(f"{field} has duplicate hotkey {hotkey!r}")
        result[hotkey] = _stake(raw, f"{field}[{hotkey!r}]")
    return result


def _aligned_set(aligned: Any) -> frozenset[str]:
    if isinstance(aligned, (str, bytes, bytearray, Mapping)) or not isinstance(aligned, Collection):
        raise TypeError("aligned must be a collection of hotkey strings")
    return frozenset(_hotkey(item, "aligned hotkey") for item in aligned)


def _share(part: Decimal, total: Decimal) -> Fraction:
    return Fraction(part) / Fraction(total) if total else Fraction(0)


def _display(value: Fraction) -> Decimal:
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return exact.quantize(_SHARE_QUANTUM, rounding=ROUND_HALF_EVEN)


def _pct(value: Fraction) -> str:
    return f"{_display(value * 100):.2f}"


def detect_stake_shift(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    aligned: Collection[str],
    *,
    previous_epoch: int,
    current_epoch: int,
    warning_shift: Any = DEFAULT_WARNING_SHIFT,
    critical_shift: Any = DEFAULT_CRITICAL_SHIFT,
    quorum: Any = DEFAULT_QUORUM,
    top_movers: int = DEFAULT_TOP_MOVERS,
) -> StakeShiftReport:
    """Compare two epoch snapshots and report aligned/holdout stake movement.

    ``previous`` and ``current`` map hotkey to stake; ``aligned`` names the
    aligned hotkeys (which need not appear in either snapshot).
    ``current_epoch`` must be greater than ``previous_epoch``.  Thresholds
    and ``quorum`` are fractions of total stake in ``(0, 1]`` and
    ``warning_shift`` must be below ``critical_shift``.  Quorum is held when
    the aligned share is at or above ``quorum`` in an epoch with stake.
    ``top_movers`` caps how many non-zero per-validator moves are listed,
    ordered by absolute delta descending, then hotkey ascending.

    Raises:
        TypeError: for non-mapping snapshots, non-string hotkeys, badly typed
            stakes, thresholds or epochs.
        ValueError: for negative, non-finite or malformed stakes, empty or
            duplicate hotkeys, non-increasing epochs, thresholds outside
            ``(0, 1]``, ``warning_shift >= critical_shift`` or a negative
            ``top_movers``.
    """
    before_epoch = _epoch(previous_epoch, "previous_epoch")
    after_epoch = _epoch(current_epoch, "current_epoch")
    if after_epoch <= before_epoch:
        raise ValueError(
            f"current_epoch ({after_epoch}) must be greater than previous_epoch ({before_epoch})"
        )
    warning = _fraction_in_unit(warning_shift, "warning_shift")
    critical = _fraction_in_unit(critical_shift, "critical_shift")
    if warning >= critical:
        raise ValueError(f"warning_shift ({warning}) must be below critical_shift ({critical})")
    quorum_line = _fraction_in_unit(quorum, "quorum")
    if isinstance(top_movers, bool) or not isinstance(top_movers, int):
        raise TypeError(f"top_movers must be an int, got {type(top_movers).__name__}")
    if top_movers < 0:
        raise ValueError(f"top_movers must be >= 0, got {top_movers}")

    before = _snapshot(previous, "previous")
    after = _snapshot(current, "current")
    aligned_keys = _aligned_set(aligned)

    zero = Decimal(0)
    moves: list[ValidatorStakeMove] = []
    for hotkey in sorted(before.keys() | after.keys()):
        stake_before = before.get(hotkey, zero)
        stake_after = after.get(hotkey, zero)
        group = GROUP_ALIGNED if hotkey in aligned_keys else GROUP_HOLDOUT
        moves.append(
            ValidatorStakeMove(hotkey, group, stake_before, stake_after, stake_after - stake_before)
        )

    def group_total(group: str, attr: str) -> Decimal:
        return sum((getattr(m, attr) for m in moves if m.group == group), zero)

    aligned_before = group_total(GROUP_ALIGNED, "stake_before")
    aligned_after = group_total(GROUP_ALIGNED, "stake_after")
    holdout_before = group_total(GROUP_HOLDOUT, "stake_before")
    holdout_after = group_total(GROUP_HOLDOUT, "stake_after")

    share_before = _share(aligned_before, aligned_before + holdout_before)
    share_after = _share(aligned_after, aligned_after + holdout_after)
    shift = share_after - share_before
    line = Fraction(quorum_line)
    quorum_before = aligned_before + holdout_before > 0 and share_before >= line
    quorum_after = aligned_after + holdout_after > 0 and share_after >= line

    if shift > 0:
        direction = DIRECTION_TO_ALIGNED
    elif shift < 0:
        direction = DIRECTION_TO_HOLDOUT
    else:
        direction = DIRECTION_NONE

    magnitude = abs(shift)
    if magnitude >= Fraction(critical) or quorum_before != quorum_after:
        severity = SEVERITY_CRITICAL
    elif magnitude >= Fraction(warning):
        severity = SEVERITY_WARNING
    else:
        severity = SEVERITY_NONE

    ranked = sorted((m for m in moves if m.delta), key=lambda m: (-abs(m.delta), m.hotkey))

    if quorum_before and not quorum_after:
        quorum_note = "aligned validators lost quorum"
    elif quorum_after and not quorum_before:
        quorum_note = "aligned validators gained quorum"
    else:
        quorum_note = "quorum " + ("held" if quorum_after else "not held")
    detail = (
        f"Epoch {before_epoch}->{after_epoch}: aligned stake share {_pct(share_before)}% -> "
        f"{_pct(share_after)}% ({'+' if shift >= 0 else '-'}{_pct(magnitude)} pts, "
        f"{direction}); {quorum_note} at {_pct(line)}%; severity {severity}."
    )

    return StakeShiftReport(
        previous_epoch=before_epoch,
        current_epoch=after_epoch,
        aligned_stake_before=aligned_before,
        aligned_stake_after=aligned_after,
        holdout_stake_before=holdout_before,
        holdout_stake_after=holdout_after,
        aligned_share_before=_display(share_before),
        aligned_share_after=_display(share_after),
        shift=_display(shift),
        direction=direction,
        quorum=quorum_line,
        quorum_before=quorum_before,
        quorum_after=quorum_after,
        severity=severity,
        top_movers=tuple(ranked[:top_movers]),
        detail=detail,
    )


def format_stake_shift_alert(report: StakeShiftReport) -> str:
    """Render ``report`` as a short Markdown alert signed by :data:`SIGNATURE`."""
    if not isinstance(report, StakeShiftReport):
        raise TypeError(f"report must be a StakeShiftReport, got {type(report).__name__}")
    lines = [
        f"## Validator stake shift: {report.severity.upper()}",
        "",
        report.detail,
    ]
    if report.top_movers:
        lines += ["", "| Hotkey | Group | Before | After | Delta |", "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {m.hotkey} | {m.group} | {m.stake_before} | {m.stake_after} | {m.delta:+} |"
            for m in report.top_movers
        ]
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"
