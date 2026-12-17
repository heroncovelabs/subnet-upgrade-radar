import pytest

from subnet_upgrade_radar.mev_era_check import (
    MEV_SHIELD_MAX_ERA_BLOCKS,
    RISK_CRITICAL,
    RISK_ELEVATED,
    RISK_EXPIRED,
    RISK_SAFE,
    EraAssessment,
    assess_mortal_era,
    recommend_safe_era,
)


def test_eight_block_era_with_no_lag_is_safe():
    result = assess_mortal_era(8, 0)
    assert result == EraAssessment(
        era_blocks=8,
        effective_era_blocks=8,
        observed_finality_lag_blocks=0,
        submission_latency_blocks=2,
        remaining_validity_blocks=6,
        within_mev_shield_cap=True,
        risk_grade=RISK_SAFE,
        recommendation="Era of 8 blocks leaves 6 blocks of headroom; no change needed.",
    )
    assert not result.will_expire


@pytest.mark.parametrize(
    ("lag", "remaining", "grade"),
    [
        (2, 4, RISK_SAFE),
        (3, 3, RISK_ELEVATED),
        (4, 2, RISK_ELEVATED),
        (5, 1, RISK_CRITICAL),
        (6, 0, RISK_EXPIRED),
        (20, -14, RISK_EXPIRED),
    ],
)
def test_grade_boundaries_for_eight_block_era(lag, remaining, grade):
    result = assess_mortal_era(8, lag)
    assert result.remaining_validity_blocks == remaining
    assert result.risk_grade == grade
    assert result.will_expire is (remaining <= 0)


def test_issue_3395_finality_lag_expires_shield_extrinsic():
    result = assess_mortal_era(8, 7, submission_latency_blocks=1)
    assert result.risk_grade == RISK_EXPIRED
    assert result.will_expire
    assert "No mortal era within the 8-block MEV Shield cap" in result.recommendation


def test_unsafe_era_recommends_smallest_safe_era_within_cap():
    result = assess_mortal_era(4, 1)
    assert result.risk_grade == RISK_CRITICAL
    assert result.recommendation.startswith("Use a mortal era of 8 blocks")


@pytest.mark.parametrize(
    ("requested", "effective"),
    [(1, 4), (3, 4), (4, 4), (5, 8), (8, 8), (9, 16), (70000, 65536)],
)
def test_era_is_rounded_and_clamped_like_substrate(requested, effective):
    result = assess_mortal_era(requested, 0, 0)
    assert result.era_blocks == requested
    assert result.effective_era_blocks == effective
    assert result.within_mev_shield_cap is (effective <= MEV_SHIELD_MAX_ERA_BLOCKS)


def test_era_above_cap_is_flagged_even_when_safe():
    result = assess_mortal_era(16, 0)
    assert result.risk_grade == RISK_SAFE
    assert not result.within_mev_shield_cap
    assert result.recommendation.startswith("Use a mortal era of 8 blocks")


def test_zero_latency_is_allowed():
    result = assess_mortal_era(4, 0, submission_latency_blocks=0)
    assert result.remaining_validity_blocks == 4
    assert result.risk_grade == RISK_SAFE


@pytest.mark.parametrize(
    ("lag", "latency", "expected_era"),
    [(0, 0, 4), (0, 2, 8), (2, 2, 8), (3, 1, 8)],
)
def test_recommend_safe_era_picks_shortest_safe_era(lag, latency, expected_era):
    result = recommend_safe_era(lag, latency)
    assert result.effective_era_blocks == expected_era
    assert result.risk_grade == RISK_SAFE
    assert result.within_mev_shield_cap


def test_recommend_safe_era_falls_back_to_cap_when_nothing_is_safe():
    result = recommend_safe_era(5)
    assert result.effective_era_blocks == MEV_SHIELD_MAX_ERA_BLOCKS
    assert result.risk_grade == RISK_CRITICAL


def test_recommend_safe_era_with_larger_cap():
    result = recommend_safe_era(10, 2, max_era_blocks=64)
    assert result.effective_era_blocks == 16
    assert result.risk_grade == RISK_SAFE
    assert not result.within_mev_shield_cap


def test_recommend_safe_era_non_power_of_two_cap():
    assert recommend_safe_era(50, 0, max_era_blocks=40).effective_era_blocks == 32


def test_outputs_are_deterministic():
    assert assess_mortal_era(8, 3, 2) == assess_mortal_era(8, 3, 2)
    assert recommend_safe_era(3) == recommend_safe_era(3)


def test_assessment_is_immutable():
    result = assess_mortal_era(8, 0)
    with pytest.raises(AttributeError):
        result.risk_grade = RISK_EXPIRED


@pytest.mark.parametrize(
    "args",
    [(0, 0), (-8, 0), (8, -1), (8, 0, -1)],
)
def test_out_of_range_inputs_raise_value_error(args):
    with pytest.raises(ValueError):
        assess_mortal_era(*args)


@pytest.mark.parametrize(
    "args",
    [("8", 0), (8.0, 0), (None, 0), (8, None), (8, 0, "2"), (True, 0), (8, False)],
)
def test_non_int_inputs_raise_type_error(args):
    with pytest.raises(TypeError):
        assess_mortal_era(*args)


def test_recommend_safe_era_rejects_bad_inputs():
    with pytest.raises(ValueError):
        recommend_safe_era(-1)
    with pytest.raises(ValueError):
        recommend_safe_era(0, max_era_blocks=3)
    with pytest.raises(TypeError):
        recommend_safe_era("3")
