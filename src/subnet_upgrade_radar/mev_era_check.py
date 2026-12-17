"""Model MEV Shield mortal-era expiry under finality lag (bittensor#3395).

MEV Shield extrinsics are signed with a short mortal era (at most 8 blocks).
When the client anchors the era to the last *finalized* block while finality
lags the best block, part of the era is already spent before the extrinsic
reaches the pool. If finality lag plus submission latency consumes the whole
era, the transaction is dead on arrival and fails with an expiry error.

This module grades that risk deterministically. It uses the stdlib only and
never touches the network.
"""
from __future__ import annotations

from dataclasses import dataclass

MEV_SHIELD_MAX_ERA_BLOCKS = 8
"""Largest mortal era MEV Shield accepts."""

MIN_ERA_BLOCKS = 4
"""Substrate clamps every mortal era period to at least 4 blocks."""

MAX_ERA_BLOCKS = 1 << 16
"""Substrate clamps every mortal era period to at most 65536 blocks."""

SAFE_HEADROOM_BLOCKS = 4
"""Remaining validity (in blocks) at or above which an era is graded safe."""

RISK_SAFE = "safe"
RISK_ELEVATED = "elevated"
RISK_CRITICAL = "critical"
RISK_EXPIRED = "expired"


@dataclass(frozen=True)
class EraAssessment:
    """Outcome of checking one mortal era against observed finality lag.

    ``remaining_validity_blocks`` is how many blocks the extrinsic can still be
    included in once it reaches the pool; zero or less means it has already
    expired. ``risk_grade`` is one of ``safe``, ``elevated``, ``critical`` or
    ``expired``.
    """

    era_blocks: int
    effective_era_blocks: int
    observed_finality_lag_blocks: int
    submission_latency_blocks: int
    remaining_validity_blocks: int
    within_mev_shield_cap: bool
    risk_grade: str
    recommendation: str

    @property
    def will_expire(self) -> bool:
        """True when the extrinsic expires before it can be included."""
        return self.remaining_validity_blocks <= 0


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _effective_era(era_blocks: int) -> int:
    """Round up to a power of two and clamp to [4, 65536], as Substrate does."""
    period = 1 << (era_blocks - 1).bit_length()
    return max(MIN_ERA_BLOCKS, min(period, MAX_ERA_BLOCKS))


def _grade(remaining_validity_blocks: int) -> str:
    if remaining_validity_blocks <= 0:
        return RISK_EXPIRED
    if remaining_validity_blocks == 1:
        return RISK_CRITICAL
    if remaining_validity_blocks < SAFE_HEADROOM_BLOCKS:
        return RISK_ELEVATED
    return RISK_SAFE


def _candidate_eras(max_era_blocks: int) -> list[int]:
    """Valid power-of-two eras from the minimum up to ``max_era_blocks``."""
    eras = []
    era = MIN_ERA_BLOCKS
    while era <= min(max_era_blocks, MAX_ERA_BLOCKS):
        eras.append(era)
        era <<= 1
    return eras


def _smallest_safe_era(lag: int, latency: int, max_era_blocks: int) -> int | None:
    for era in _candidate_eras(max_era_blocks):
        if era - lag - latency >= SAFE_HEADROOM_BLOCKS:
            return era
    return None


def _recommend(
    effective_era: int,
    remaining: int,
    grade: str,
    lag: int,
    latency: int,
) -> str:
    within_cap = effective_era <= MEV_SHIELD_MAX_ERA_BLOCKS
    if grade == RISK_SAFE and within_cap:
        return (
            f"Era of {effective_era} blocks leaves {remaining} blocks of headroom; "
            "no change needed."
        )
    target = _smallest_safe_era(lag, latency, MEV_SHIELD_MAX_ERA_BLOCKS)
    if target is not None:
        return (
            f"Use a mortal era of {target} blocks to stay within the "
            f"{MEV_SHIELD_MAX_ERA_BLOCKS}-block MEV Shield cap with at least "
            f"{SAFE_HEADROOM_BLOCKS} blocks of headroom."
        )
    return (
        f"No mortal era within the {MEV_SHIELD_MAX_ERA_BLOCKS}-block MEV Shield cap "
        f"survives {lag} blocks of finality lag plus {latency} blocks of submission "
        "latency; anchor the era to the best block or wait for finality to catch up."
    )


def assess_mortal_era(
    era_blocks: int,
    observed_finality_lag_blocks: int,
    submission_latency_blocks: int = 2,
) -> EraAssessment:
    """Grade the expiry risk of a mortal era anchored at the finalized block.

    ``era_blocks`` is the requested era period (must be >= 1); it is rounded up
    to a power of two and clamped to [4, 65536] like Substrate's ``Era::mortal``.
    ``observed_finality_lag_blocks`` is how far finalized trails best, and
    ``submission_latency_blocks`` is the extra delay before the extrinsic reaches
    the pool; both must be >= 0.

    Raises ``TypeError`` for non-int (including bool) arguments and
    ``ValueError`` for out-of-range values.
    """
    era_blocks = _require_int("era_blocks", era_blocks, 1)
    lag = _require_int("observed_finality_lag_blocks", observed_finality_lag_blocks, 0)
    latency = _require_int("submission_latency_blocks", submission_latency_blocks, 0)

    effective_era = _effective_era(era_blocks)
    remaining = effective_era - lag - latency
    grade = _grade(remaining)
    return EraAssessment(
        era_blocks=era_blocks,
        effective_era_blocks=effective_era,
        observed_finality_lag_blocks=lag,
        submission_latency_blocks=latency,
        remaining_validity_blocks=remaining,
        within_mev_shield_cap=effective_era <= MEV_SHIELD_MAX_ERA_BLOCKS,
        risk_grade=grade,
        recommendation=_recommend(effective_era, remaining, grade, lag, latency),
    )


def recommend_safe_era(
    observed_finality_lag_blocks: int,
    submission_latency_blocks: int = 2,
    max_era_blocks: int = MEV_SHIELD_MAX_ERA_BLOCKS,
) -> EraAssessment:
    """Return the assessment of the shortest safe era no longer than ``max_era_blocks``.

    Shorter eras limit MEV exposure, so the smallest power-of-two era graded
    ``safe`` is preferred. If no era up to ``max_era_blocks`` is safe, the
    largest allowed era is assessed instead so callers see the residual risk.
    ``max_era_blocks`` must be >= 4.
    """
    lag = _require_int("observed_finality_lag_blocks", observed_finality_lag_blocks, 0)
    latency = _require_int("submission_latency_blocks", submission_latency_blocks, 0)
    max_era_blocks = _require_int("max_era_blocks", max_era_blocks, MIN_ERA_BLOCKS)

    era = _smallest_safe_era(lag, latency, max_era_blocks)
    if era is None:
        era = _candidate_eras(max_era_blocks)[-1]
    return assess_mortal_era(era, lag, latency)
