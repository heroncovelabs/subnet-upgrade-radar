"""Subnet emission parity reconciler.

Compares the expected miner pool share against observed per-epoch alpha
payouts (in rao) and flags scaling mismatches. Graded policy checks run on
the public repo side; this module is pure standard library and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

STATUS_OK = "ok"
STATUS_UNDERPAID = "underpaid"
STATUS_OVERPAID = "overpaid"
STATUS_NO_EXPECTED = "no_expected"
DEFAULT_TOLERANCE = Fraction(1, 100)


@dataclass(frozen=True)
class EpochObservation:
    """Observed payout for one epoch: pool emission and alpha actually paid (rao)."""

    epoch: int
    pool_rao: int
    paid_rao: int


@dataclass(frozen=True)
class EpochParity:
    epoch: int
    expected_rao: Fraction
    paid_rao: int
    ratio: Fraction | None
    status: str


@dataclass(frozen=True)
class ParityReport:
    expected_share: Fraction
    tolerance: Fraction
    epochs: tuple[EpochParity, ...]
    flagged_epochs: tuple[int, ...]
    scaling_mismatch: bool
    scale_factor: Fraction | None

    @property
    def ok(self) -> bool:
        return not self.flagged_epochs


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _fraction(value: Any, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise TypeError(f"{name} must be an int, str or Fraction, got {type(value).__name__}")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{name} is not a valid number: {value!r}") from exc


def reconcile(
    expected_share: Any,
    observations: Sequence[EpochObservation],
    tolerance: Any = DEFAULT_TOLERANCE,
) -> ParityReport:
    """Compare ``expected_share`` * pool against paid alpha for each epoch.

    An epoch is flagged when ``paid / expected`` deviates from 1 by more than
    ``tolerance``. A scaling mismatch is reported when at least two epochs are
    flagged and all their ratios agree within ``tolerance`` of each other,
    which indicates a constant scale factor rather than noise.
    """
    share = _fraction(expected_share, "expected_share")
    if share < 0 or share > 1:
        raise ValueError("expected_share must be within [0, 1]")
    tol = _fraction(tolerance, "tolerance")
    if tol < 0:
        raise ValueError("tolerance must be >= 0")
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise TypeError("observations must be a sequence of EpochObservation")
    seen: set[int] = set()
    rows: list[EpochParity] = []
    for index, obs in enumerate(observations):
        if not isinstance(obs, EpochObservation):
            raise TypeError(f"observations[{index}] must be an EpochObservation")
        _int(obs.epoch, f"observations[{index}].epoch", 0)
        _int(obs.pool_rao, f"observations[{index}].pool_rao", 0)
        _int(obs.paid_rao, f"observations[{index}].paid_rao", 0)
        if obs.epoch in seen:
            raise ValueError(f"duplicate epoch {obs.epoch}")
        seen.add(obs.epoch)
        expected = share * obs.pool_rao
        if expected == 0:
            status = STATUS_OK if obs.paid_rao == 0 else STATUS_NO_EXPECTED
            ratio = None
        else:
            ratio = Fraction(obs.paid_rao) / expected
            if abs(ratio - 1) <= tol:
                status = STATUS_OK
            else:
                status = STATUS_UNDERPAID if ratio < 1 else STATUS_OVERPAID
        rows.append(EpochParity(obs.epoch, expected, obs.paid_rao, ratio, status))
    rows.sort(key=lambda r: r.epoch)
    flagged = tuple(r.epoch for r in rows if r.status != STATUS_OK)
    ratios = [r.ratio for r in rows if r.status in (STATUS_UNDERPAID, STATUS_OVERPAID)]
    mismatch = False
    factor: Fraction | None = None
    if len(ratios) >= 2 and len(ratios) == len(flagged):
        low, high = min(ratios), max(ratios)
        if high - low <= tol * low or (low == 0 and high == 0):
            mismatch = True
            factor = sum(ratios, Fraction(0)) / len(ratios)
    return ParityReport(share, tol, tuple(rows), flagged, mismatch, factor)
