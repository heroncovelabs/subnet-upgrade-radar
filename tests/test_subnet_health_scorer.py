import math

import pytest

from subnet_upgrade_radar.subnet_health_scorer import (
    DEFAULT_WEIGHTS,
    FULL_EMISSION_SHARE,
    FULL_VALIDATOR_COUNT,
    REGISTRATION_COST_BAND,
    REGISTRATION_COST_TARGET,
    UPGRADE_RECENCY_WINDOW_BLOCKS,
    HealthFactor,
    HealthSubScore,
    SubnetHealthScore,
    band_for_score,
    score_subnet_health,
)

# Weights expressed as points out of 100: validator 30, emission 25,
# registration 20, upgrade recency 25.
W_VALIDATOR = 30.0
W_EMISSION = 25.0
W_REGISTRATION = 20.0
W_RECENCY = 25.0


def snap(**overrides):
    base = {
        "validator_count": FULL_VALIDATOR_COUNT,
        "emission_share": FULL_EMISSION_SHARE,
        "registration_cost": REGISTRATION_COST_TARGET,
        "upgrade_recency": 0,
    }
    base.update(overrides)
    return base


def by_name(result):
    return {s.name: s for s in result.sub_scores}


def factor_names(result):
    return [f.name for f in result.factors]


def test_weights_are_fixed_named_and_sum_to_one():
    assert DEFAULT_WEIGHTS == (
        ("validator_count", 0.30),
        ("emission_share", 0.25),
        ("registration_cost", 0.20),
        ("upgrade_recency", 0.25),
    )
    assert math.isclose(sum(w for _, w in DEFAULT_WEIGHTS), 1.0)


def test_perfect_snapshot_scores_100_healthy_with_no_factors():
    result = score_subnet_health(snap(netuid=18))
    assert isinstance(result, SubnetHealthScore)
    assert result.netuid == 18
    assert result.score == 100.0
    assert result.band == "healthy"
    assert result.factors == ()
    assert result.reasons == tuple(s.detail for s in result.sub_scores)


def test_sub_scores_expose_value_weight_and_weighted_points():
    result = score_subnet_health(snap())
    assert [s.name for s in result.sub_scores] == [
        "validator_count",
        "emission_share",
        "registration_cost",
        "upgrade_recency",
    ]
    assert all(isinstance(s, HealthSubScore) for s in result.sub_scores)
    scores = by_name(result)
    assert scores["validator_count"] == HealthSubScore(
        name="validator_count",
        value=float(FULL_VALIDATOR_COUNT),
        sub_score=1.0,
        weight=0.30,
        weighted_points=W_VALIDATOR,
        max_points=W_VALIDATOR,
        detail=f"{FULL_VALIDATOR_COUNT:g} validators meets the {FULL_VALIDATOR_COUNT} target",
    )
    assert scores["emission_share"].max_points == W_EMISSION
    assert scores["registration_cost"].max_points == W_REGISTRATION
    assert scores["upgrade_recency"].max_points == W_RECENCY
    assert sum(s.weighted_points for s in result.sub_scores) == pytest.approx(100.0)


def test_zero_snapshot_scores_only_from_registration_cost():
    # Cost 0 is one band away from the target of 1.0, so it earns 0 points.
    result = score_subnet_health(
        snap(
            validator_count=0,
            emission_share=0.0,
            registration_cost=0.0,
            upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS * 4,
        )
    )
    assert result.score == 0.0
    assert result.band == "critical"
    assert all(s.sub_score == 0.0 for s in result.sub_scores)
    assert factor_names(result) == [
        "validator_count",
        "emission_share",
        "upgrade_recency",
        "registration_cost",
    ]
    assert result.factors[0] == HealthFactor(
        name="validator_count",
        points_lost=W_VALIDATOR,
        reason="no validators registered on the subnet",
    )


def test_weights_are_applied_to_each_signal_independently():
    # Half the validators -> half credit (15 points).
    result = score_subnet_health(snap(validator_count=FULL_VALIDATOR_COUNT // 2))
    assert result.score == 85.0
    assert result.band == "healthy"
    assert by_name(result)["validator_count"].sub_score == 0.5
    assert by_name(result)["validator_count"].weighted_points == pytest.approx(15.0)
    assert result.factors == (
        HealthFactor(
            name="validator_count",
            points_lost=15.0,
            reason=f"only {FULL_VALIDATOR_COUNT // 2} of {FULL_VALIDATOR_COUNT} "
            "validators for full credit",
        ),
    )

    # Half the emission share -> half credit (12.5 points).
    half_emission = score_subnet_health(snap(emission_share=FULL_EMISSION_SHARE / 2))
    assert half_emission.score == 87.5
    assert factor_names(half_emission) == ["emission_share"]
    assert half_emission.factors[0].points_lost == pytest.approx(12.5)

    # Half the recency window -> half credit (12.5 points).
    half_recency = score_subnet_health(
        snap(upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS // 2)
    )
    assert half_recency.score == 87.5
    assert factor_names(half_recency) == ["upgrade_recency"]
    assert half_recency.factors[0].points_lost == pytest.approx(12.5)


def test_validator_count_saturates_at_target_and_is_linear_below():
    at_target = score_subnet_health(snap(validator_count=FULL_VALIDATOR_COUNT))
    above = score_subnet_health(snap(validator_count=FULL_VALIDATOR_COUNT * 10))
    assert at_target.score == 100.0
    assert above.score == 100.0
    assert by_name(above)["validator_count"].value == float(FULL_VALIDATOR_COUNT * 10)
    assert by_name(above)["validator_count"].sub_score == 1.0

    one = score_subnet_health(snap(validator_count=1))
    expected = 100.0 - W_VALIDATOR + W_VALIDATOR / FULL_VALIDATOR_COUNT
    assert one.score == round(expected, 2)
    assert factor_names(one) == ["validator_count"]


def test_emission_share_saturates_at_target_and_can_be_fractional():
    saturated = score_subnet_health(snap(emission_share=1.0))
    assert saturated.score == 100.0
    assert saturated.factors == ()

    result = score_subnet_health(snap(emission_share=0.01))
    # 0.01 / 0.05 = 0.2 of 25 points = 5 points -> total 80.
    assert result.score == 80.0
    assert by_name(result)["emission_share"].sub_score == pytest.approx(0.2)
    assert result.factors == (
        HealthFactor(
            name="emission_share",
            points_lost=20.0,
            reason="emission share 0.01 is below the 0.05 target",
        ),
    )


def test_emission_share_above_one_is_rejected():
    with pytest.raises(ValueError, match="emission_share must be in"):
        score_subnet_health(snap(emission_share=1.0001))


def test_registration_cost_is_penalised_below_and_above_target_symmetrically():
    below = score_subnet_health(snap(registration_cost=REGISTRATION_COST_TARGET / 2))
    above = score_subnet_health(
        snap(registration_cost=REGISTRATION_COST_TARGET + REGISTRATION_COST_BAND / 2)
    )
    assert below.score == 90.0
    assert above.score == 90.0
    assert factor_names(below) == ["registration_cost"]
    assert factor_names(above) == ["registration_cost"]
    assert below.factors[0].points_lost == pytest.approx(10.0)
    assert below.factors[0].reason == "registration cost 0.5 is below the 1 target (low demand or free slots)"
    assert above.factors[0].reason == "registration cost 1.5 is above the 1 target (prohibitively expensive)"

    # Beyond the band the sub-score clamps at 0.
    expensive = score_subnet_health(snap(registration_cost=100.0))
    assert expensive.score == 80.0
    assert by_name(expensive)["registration_cost"].sub_score == 0.0


def test_upgrade_recency_decays_linearly_and_clamps_at_window():
    fresh = score_subnet_health(snap(upgrade_recency=0))
    assert fresh.score == 100.0
    assert by_name(fresh)["upgrade_recency"].detail == "upgrade landed in the current block"

    quarter = score_subnet_health(
        snap(upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS // 4)
    )
    # 75% of 25 points = 18.75 -> lost 6.25.
    assert quarter.score == 93.75
    assert quarter.factors[0].points_lost == pytest.approx(6.25)

    stale = score_subnet_health(snap(upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS))
    ancient = score_subnet_health(snap(upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS * 3))
    assert stale.score == 75.0
    assert ancient.score == 75.0
    assert by_name(ancient)["upgrade_recency"].sub_score == 0.0
    assert "older than the 7200-block window" in by_name(ancient)["upgrade_recency"].detail


def test_factors_are_ordered_by_points_lost_then_declaration_order():
    result = score_subnet_health(
        snap(
            validator_count=FULL_VALIDATOR_COUNT // 2,  # loses 15
            emission_share=0.0,  # loses 25
            registration_cost=0.0,  # loses 20
            upgrade_recency=UPGRADE_RECENCY_WINDOW_BLOCKS // 2,  # loses 12.5
        )
    )
    assert result.score == 27.5
    assert result.band == "weak"
    assert factor_names(result) == [
        "emission_share",
        "registration_cost",
        "validator_count",
        "upgrade_recency",
    ]
    assert [f.points_lost for f in result.factors] == [25.0, 20.0, 15.0, 12.5]
    assert sum(f.points_lost for f in result.factors) == pytest.approx(100.0 - result.score)

    # Equal losses keep declaration order.
    tied = score_subnet_health(
        snap(
            emission_share=FULL_EMISSION_SHARE / 2,  # 12.5
            registration_cost=REGISTRATION_COST_TARGET - REGISTRATION_COST_BAND * 0.625,
        )
    )
    assert factor_names(tied) == ["emission_share", "registration_cost"]
    assert tied.factors[0].points_lost == pytest.approx(tied.factors[1].points_lost)


def test_score_is_rounded_to_two_decimals_while_sub_scores_stay_exact():
    # 1 of 64 validators -> 30/64 = 0.46875 points.
    result = score_subnet_health(snap(validator_count=1))
    # 1 of 64 validators -> 30/64 = 0.46875 points, so 70.0 + 0.46875 -> 70.47.
    assert result.score == 70.47
    assert by_name(result)["validator_count"].weighted_points == pytest.approx(0.46875)
    assert result.factors[0].points_lost == pytest.approx(29.53125)


def test_score_components_stay_within_zero_and_one_hundred():
    extreme = score_subnet_health(
        snap(
            validator_count=10_000,
            emission_share=1.0,
            registration_cost=0.1,
            upgrade_recency=0,
        )
    )
    # Registration cost 0.1 is 0.9 away from the 1.0 target -> sub-score 0.1
    # -> 2 points out of 20 -> 82.0 total.
    assert 0.0 <= extreme.score <= 100.0
    assert extreme.score == 82.0
    assert all(0.0 <= s.sub_score <= 1.0 for s in extreme.sub_scores)
    assert all(
        s.weighted_points == pytest.approx(s.sub_score * s.max_points)
        for s in extreme.sub_scores
    )


@pytest.mark.parametrize(
    "score, band",
    [
        (100.0, "healthy"),
        (75.0, "healthy"),
        (74.99, "fair"),
        (50.0, "fair"),
        (49.99, "weak"),
        (25.0, "weak"),
        (24.99, "critical"),
        (0.0, "critical"),
    ],
)
def test_band_for_score_boundaries(score, band):
    assert band_for_score(score) == band


def test_netuid_is_optional_and_echoed_when_present():
    without = score_subnet_health(snap())
    assert without.netuid is None

    explicit_none = score_subnet_health(snap(netuid=None))
    assert explicit_none.netuid is None

    assert score_subnet_health(snap(netuid=0)).netuid == 0

    with pytest.raises(ValueError, match="netuid must be an integer"):
        score_subnet_health(snap(netuid="18"))

    with pytest.raises(ValueError, match="netuid must be non-negative"):
        score_subnet_health(snap(netuid=-1))


def test_to_dict_returns_plain_json_friendly_structure():
    result = score_subnet_health(snap(netuid=7, validator_count=0))
    data = result.to_dict()
    assert data["netuid"] == 7
    assert data["score"] == 70.0
    assert data["band"] == "fair"
    assert data["reasons"] == list(result.reasons)
    assert data["factors"] == [
        {
            "name": "validator_count",
            "points_lost": 30.0,
            "reason": "no validators registered on the subnet",
        }
    ]
    assert [s["name"] for s in data["sub_scores"]] == [
        s.name for s in result.sub_scores
    ]
    validator_entry = data["sub_scores"][0]
    assert validator_entry == {
        "name": "validator_count",
        "value": 0.0,
        "sub_score": 0.0,
        "weight": 0.30,
        "weighted_points": 0.0,
        "max_points": 30.0,
        "detail": "no validators registered on the subnet",
    }


def test_result_is_deterministic_and_frozen():
    first = score_subnet_health(snap(netuid=1, validator_count=10))
    second = score_subnet_health(snap(netuid=1, validator_count=10))
    assert first == second
    with pytest.raises(AttributeError):
        first.score = 0.0
    with pytest.raises(AttributeError):
        first.sub_scores[0].sub_score = 0.0


@pytest.mark.parametrize(
    "missing",
    ["validator_count", "emission_share", "registration_cost", "upgrade_recency"],
)
def test_missing_required_field_is_rejected(missing):
    snapshot = snap()
    del snapshot[missing]
    with pytest.raises(ValueError, match=f"missing required field: {missing}"):
        score_subnet_health(snapshot)


@pytest.mark.parametrize(
    "field",
    ["validator_count", "emission_share", "registration_cost", "upgrade_recency"],
)
@pytest.mark.parametrize("bad", ["12", None, True, False, [], {}])
def test_non_numeric_fields_are_rejected(field, bad):
    with pytest.raises(ValueError, match=f"{field} must be a number"):
        score_subnet_health(snap(**{field: bad}))


@pytest.mark.parametrize("field", ["validator_count", "registration_cost", "upgrade_recency"])
def test_negative_values_are_rejected(field):
    with pytest.raises(ValueError, match=f"{field} must be non-negative"):
        score_subnet_health(snap(**{field: -1}))


@pytest.mark.parametrize("field", ["validator_count", "emission_share", "registration_cost", "upgrade_recency"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(field, bad):
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        score_subnet_health(snap(**{field: bad}))


@pytest.mark.parametrize("bad", [None, 7, "snapshot", [("validator_count", 1)]])
def test_non_mapping_snapshot_is_rejected(bad):
    with pytest.raises(ValueError, match="snapshot must be a mapping"):
        score_subnet_health(bad)


def test_accepts_any_mapping_type_and_extra_keys_are_ignored():
    from types import MappingProxyType

    snapshot = MappingProxyType({**snap(), "netuid": 4, "unrelated": "ignored"})
    result = score_subnet_health(snapshot)
    assert result.netuid == 4
    assert result.score == 100.0
