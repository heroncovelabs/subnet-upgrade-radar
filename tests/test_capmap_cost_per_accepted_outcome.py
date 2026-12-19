from decimal import Decimal

import pytest

from subnet_upgrade_radar.capability_map.cost_per_accepted_outcome import (
    CostBreakdown,
    Dimension,
    Outcome,
    SolutionProfile,
    Winner,
    build_scorecard,
    cost_per_accepted_outcome,
    count_independently_accepted,
)


def _profile(name="subnet", **overrides):
    fields = dict(
        name=name,
        costs=CostBreakdown(compute=60, retry=10, verification=20, review=10),
        attempted=50,
        accepted=40,
        latency_seconds=2,
        availability="0.99",
        provider_count=12,
    )
    fields.update(overrides)
    return SolutionProfile(**fields)


# --- CostBreakdown -----------------------------------------------------------


def test_cost_breakdown_totals_all_components_exactly():
    costs = CostBreakdown(compute="0.1", retry="0.2", verification=1, review=Decimal("2.5"))
    assert costs.total == Decimal("3.8")
    assert costs.compute == Decimal("0.1")


def test_cost_breakdown_defaults_to_zero():
    assert CostBreakdown().total == 0


def test_cost_breakdown_share_and_zero_total():
    costs = CostBreakdown(compute=60, retry=10, verification=20, review=10)
    assert costs.share("verification") == Decimal("0.2")
    assert CostBreakdown().share("retry") is None
    with pytest.raises(ValueError, match="unknown cost component"):
        costs.share("total")


@pytest.mark.parametrize("bad", [-1, "abc", float("nan"), float("inf"), True, None, [1]])
def test_cost_breakdown_rejects_invalid_amounts(bad):
    with pytest.raises(ValueError):
        CostBreakdown(compute=bad)


# --- Outcomes and CPAO -------------------------------------------------------


def test_count_independently_accepted_ignores_self_and_unaccepted():
    outcomes = [
        Outcome("o1", producer="miner-a", accepted_by="validator-x"),
        Outcome("o2", producer="miner-a", accepted_by="miner-a"),
        Outcome("o3", producer="miner-b"),
        Outcome("o4", producer="miner-b", accepted_by="validator-y"),
    ]
    assert [o.independently_accepted for o in outcomes] == [True, False, False, True]
    assert count_independently_accepted(outcomes) == 2


def test_count_independently_accepted_empty_and_duplicates():
    assert count_independently_accepted([]) == 0
    duplicated = [Outcome("o1", "a", "b"), Outcome(" o1 ", "c", "d")]
    with pytest.raises(ValueError, match="duplicate outcome_id"):
        count_independently_accepted(duplicated)
    with pytest.raises(ValueError, match="expected Outcome"):
        count_independently_accepted(["o1"])


def test_outcome_normalises_and_validates_identifiers():
    assert Outcome(" o1 ", " a ", " a ").independently_accepted is False
    with pytest.raises(ValueError):
        Outcome("", "a")
    with pytest.raises(ValueError):
        Outcome("o1", "a", accepted_by="  ")


def test_cost_per_accepted_outcome_happy_path():
    costs = CostBreakdown(compute=70, retry=15, verification=10, review=5)
    assert cost_per_accepted_outcome(costs, 8) == Decimal("12.5")


def test_cost_per_accepted_outcome_is_none_without_acceptances():
    assert cost_per_accepted_outcome(CostBreakdown(compute=5), 0) is None


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
def test_cost_per_accepted_outcome_rejects_bad_counts(bad):
    with pytest.raises(ValueError):
        cost_per_accepted_outcome(CostBreakdown(), bad)


# --- SolutionProfile ---------------------------------------------------------


def test_profile_derived_metrics():
    profile = _profile()
    assert profile.cost_per_accepted_outcome == Decimal("2.5")
    assert profile.acceptance_rate == Decimal("0.8")
    assert profile.availability == Decimal("0.99")
    assert _profile(attempted=0, accepted=0).acceptance_rate is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": " "},
        {"costs": 100},
        {"attempted": 5, "accepted": 6},
        {"accepted": -1},
        {"availability": "1.01"},
        {"latency_seconds": -0.5},
        {"provider_count": 1.0},
    ],
)
def test_profile_rejects_invalid_fields(overrides):
    with pytest.raises(ValueError):
        _profile(**overrides)


# --- Scorecard ---------------------------------------------------------------


def test_scorecard_has_eight_dimensions_in_fixed_order():
    assert len(Dimension) == 8
    scorecard = build_scorecard(_profile(), [_profile("cloud-api")])
    (comparison,) = scorecard.comparisons
    assert [s.dimension for s in comparison.scores] == list(Dimension)


def test_identical_profiles_tie_everywhere():
    comparison = build_scorecard(_profile(), [_profile("cloud-api")]).comparisons[0]
    assert comparison.ties == 8
    assert comparison.verdict is Winner.TIE


def test_scorecard_respects_dimension_direction():
    candidate = _profile()
    alternative = _profile(
        "cloud-api",
        costs=CostBreakdown(compute=132, retry=10, verification=20, review=18),
        accepted=45,
        latency_seconds="0.5",
        availability="0.999",
        provider_count=1,
    )
    scorecard = build_scorecard(candidate, [alternative])
    assert scorecard.candidate == "subnet"
    comparison = scorecard.comparisons[0]
    winners = {s.dimension: s.winner for s in comparison.scores}
    assert winners == {
        Dimension.COST_PER_ACCEPTED_OUTCOME: Winner.CANDIDATE,  # 100/40 vs 180/45
        Dimension.ACCEPTANCE_RATE: Winner.ALTERNATIVE,  # 0.8 vs 0.9
        Dimension.RETRY_OVERHEAD: Winner.ALTERNATIVE,  # 10/100 vs 10/180
        Dimension.VERIFICATION_OVERHEAD: Winner.ALTERNATIVE,  # 20/100 vs 20/180
        Dimension.REVIEW_OVERHEAD: Winner.TIE,  # 10/100 vs 18/180
        Dimension.LATENCY: Winner.ALTERNATIVE,
        Dimension.AVAILABILITY: Winner.ALTERNATIVE,
        Dimension.PROVIDER_DIVERSITY: Winner.CANDIDATE,
    }
    cpao = comparison.scores[0]
    assert (cpao.candidate, cpao.alternative) == (Decimal("2.5"), Decimal(4))
    assert (comparison.candidate_wins, comparison.alternative_wins, comparison.ties) == (2, 5, 1)
    assert comparison.verdict is Winner.ALTERNATIVE


def test_undefined_values_lose_to_defined_ones():
    no_acceptances = _profile(accepted=0)
    comparison = build_scorecard(no_acceptances, [_profile("cloud-api")]).comparisons[0]
    cpao = comparison.scores[0]
    assert cpao.candidate is None
    assert cpao.winner is Winner.ALTERNATIVE

    reverse = build_scorecard(_profile(), [_profile("cloud-api", accepted=0)]).comparisons[0]
    assert reverse.scores[0].winner is Winner.CANDIDATE

    both = build_scorecard(no_acceptances, [_profile("cloud-api", accepted=0)]).comparisons[0]
    assert both.scores[0].winner is Winner.TIE


def test_zero_cost_profiles_have_undefined_overheads():
    free = _profile(costs=CostBreakdown())
    comparison = build_scorecard(free, [_profile("cloud-api", costs=CostBreakdown())]).comparisons[0]
    overheads = [s for s in comparison.scores if s.dimension.name.endswith("_OVERHEAD")]
    assert len(overheads) == 3
    assert all(s.candidate is None and s.winner is Winner.TIE for s in overheads)
    assert comparison.scores[0].candidate == 0


def test_scorecard_compares_against_multiple_alternatives_in_order():
    alternatives = [
        _profile("cloud-a", latency_seconds=1),
        _profile("cloud-b", latency_seconds=3),
    ]
    scorecard = build_scorecard(_profile(), alternatives)
    assert [c.alternative for c in scorecard.comparisons] == ["cloud-a", "cloud-b"]
    assert [c.verdict for c in scorecard.comparisons] == [Winner.ALTERNATIVE, Winner.CANDIDATE]


def test_scorecard_is_deterministic():
    args = (_profile(), [_profile("cloud-api", accepted=10)])
    assert build_scorecard(*args) == build_scorecard(*args)


def test_scorecard_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="at least one alternative"):
        build_scorecard(_profile(), [])
    with pytest.raises(ValueError, match="duplicate solution name"):
        build_scorecard(_profile(), [_profile("subnet")])
    with pytest.raises(ValueError, match="duplicate solution name"):
        build_scorecard(_profile(), [_profile("cloud"), _profile("cloud")])
    with pytest.raises(ValueError):
        build_scorecard({"name": "subnet"}, [_profile("cloud")])
    with pytest.raises(ValueError):
        build_scorecard(_profile(), [{"name": "cloud"}])
