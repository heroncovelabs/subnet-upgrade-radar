import dataclasses

import pytest

from subnet_upgrade_radar.hotkey_health import RISK_BANDS, ImmunityStatus, assess_uid_immunity


def test_immune_uid_reports_remaining_blocks():
    status = assess_uid_immunity(1000, 1500, 4096, 256, 256)
    assert isinstance(status, ImmunityStatus)
    assert status.remaining_immunity_blocks == 3596
    assert status.is_immune is True
    assert status.risk_band == "immune"
    assert status.summary == "rank 256/256: immune for 3596 more blocks; deregistration risk immune"


def test_single_remaining_block_uses_singular():
    status = assess_uid_immunity(0, 99, 100, 1, 10)
    assert status.remaining_immunity_blocks == 1
    assert "immune for 1 more block;" in status.summary


def test_immunity_expires_exactly_at_period_boundary():
    status = assess_uid_immunity(100, 200, 100, 1, 10)
    assert status.remaining_immunity_blocks == 0
    assert status.is_immune is False
    assert status.risk_band == "low"


def test_long_expired_immunity_never_goes_negative():
    status = assess_uid_immunity(0, 10_000_000, 4096, 3, 256)
    assert status.remaining_immunity_blocks == 0
    assert status.summary == "rank 3/256: immunity expired; deregistration risk low"


def test_zero_immunity_period_is_never_immune():
    status = assess_uid_immunity(500, 500, 0, 1, 1)
    assert status.is_immune is False
    assert status.risk_band == "critical"


@pytest.mark.parametrize(
    ("rank_position", "expected"),
    [
        (1, "low"),
        (49, "low"),
        (50, "moderate"),
        (89, "moderate"),
        (90, "high"),
        (99, "high"),
        (100, "critical"),
    ],
)
def test_risk_band_boundaries(rank_position, expected):
    status = assess_uid_immunity(0, 5000, 100, rank_position, 100)
    assert status.risk_band == expected
    assert status.risk_band in RISK_BANDS


def test_results_are_deterministic_and_immutable():
    first = assess_uid_immunity(10, 20, 30, 5, 8)
    second = assess_uid_immunity(10, 20, 30, 5, 8)
    assert first == second
    assert first.summary == second.summary
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.risk_band = "low"


@pytest.mark.parametrize(
    "args",
    [
        ("0", 10, 10, 1, 1),
        (0, None, 10, 1, 1),
        (0, 10, 1.5, 1, 1),
        (0, 10, 10, True, 1),
        (0, 10, 10, 1, [1]),
    ],
)
def test_non_integer_inputs_rejected(args):
    with pytest.raises(ValueError, match="must be an integer"):
        assess_uid_immunity(*args)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((-1, 10, 10, 1, 1), "registered_block must be >= 0"),
        ((0, -5, 10, 1, 1), "current_block must be >= 0"),
        ((0, 10, -1, 1, 1), "immunity_period_blocks must be >= 0"),
        ((0, 10, 10, 0, 1), "rank_position must be >= 1"),
        ((0, 10, 10, 1, 0), "total_uids must be >= 1"),
        ((20, 10, 10, 1, 1), "must not precede registered_block"),
        ((0, 10, 10, 5, 4), "must not exceed total_uids"),
    ],
)
def test_out_of_range_inputs_rejected(args, message):
    with pytest.raises(ValueError, match=message):
        assess_uid_immunity(*args)
