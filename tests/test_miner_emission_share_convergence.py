from decimal import Decimal
from fractions import Fraction

import pytest

from subnet_upgrade_radar.miner_emission_share_convergence import (
    DEFAULT_TOLERANCE,
    ConvergenceTrend,
    EpochConvergence,
    UidShareGap,
    assess_convergence_trend,
    assess_epoch_convergence,
)


def test_perfect_convergence_with_raw_amounts():
    result = assess_epoch_convergence({0: 500, 1: 300, 2: 200}, {0: 5, 1: 3, 2: 2})
    assert result == EpochConvergence(
        uid_count=3,
        gaps=(
            UidShareGap(uid=0, realized_share=0.5, target_share=0.5, gap=0.0, status="within"),
            UidShareGap(uid=1, realized_share=0.3, target_share=0.3, gap=0.0, status="within"),
            UidShareGap(uid=2, realized_share=0.2, target_share=0.2, gap=0.0, status="within"),
        ),
        total_variation=0.0,
        max_abs_gap=0.0,
        worst_uid=0,
        converged=True,
    )


def test_over_and_under_shares_are_flagged():
    result = assess_epoch_convergence({0: 60, 1: 40}, {0: 50, 1: 50})
    assert [(gap.uid, gap.gap, gap.status) for gap in result.gaps] == [
        (0, 0.1, "over"),
        (1, -0.1, "under"),
    ]
    assert result.total_variation == 0.1
    assert result.max_abs_gap == 0.1
    assert result.worst_uid == 0
    assert result.converged is False


def test_missing_uid_counts_as_zero_on_that_side():
    result = assess_epoch_convergence({0: 1, 1: 1}, {1: 1, 2: 1})
    assert [(gap.uid, gap.realized_share, gap.target_share) for gap in result.gaps] == [
        (0, 0.5, 0.0),
        (1, 0.5, 0.5),
        (2, 0.0, 0.5),
    ]
    assert result.uid_count == 3
    assert result.total_variation == 0.5
    assert result.worst_uid == 0


def test_gaps_within_tolerance_are_converged():
    result = assess_epoch_convergence({0: 505, 1: 495}, {0: 1, 1: 1})
    assert [gap.status for gap in result.gaps] == ["within", "within"]
    assert result.max_abs_gap == 0.005
    assert result.converged is True


def test_gap_exactly_at_tolerance_is_within():
    result = assess_epoch_convergence({0: 51, 1: 49}, {0: 1, 1: 1}, tolerance=Fraction(1, 100))
    assert result.converged is True
    assert result.gaps[0].status == "within"


def test_custom_tolerance_changes_verdict():
    realized, target = {0: 60, 1: 40}, {0: 1, 1: 1}
    assert assess_epoch_convergence(realized, target, tolerance=0.2).converged is True
    assert assess_epoch_convergence(realized, target, tolerance=0).converged is False


def test_tie_on_worst_gap_picks_lowest_uid():
    result = assess_epoch_convergence({3: 1, 7: 3}, {3: 1, 7: 1})
    assert result.worst_uid == 3
    assert result.max_abs_gap == 0.25


def test_mixed_numeric_types_and_order_independence():
    first = assess_epoch_convergence(
        {2: Decimal("0.2"), 0: Fraction(1, 2), 1: 0.3}, {1: 3, 0: 5, 2: 2}
    )
    second = assess_epoch_convergence({0: 5, 1: 3, 2: 2}, {0: 0.5, 1: 0.3, 2: 0.2})
    assert first == second


def test_default_tolerance_is_one_percentage_point():
    assert DEFAULT_TOLERANCE == Fraction(1, 100)


def test_results_are_deterministic():
    realized = {uid: uid + 1 for uid in range(16)}
    target = {uid: 16 - uid for uid in range(16)}
    assert assess_epoch_convergence(realized, target) == assess_epoch_convergence(realized, target)


@pytest.mark.parametrize("bad", [[1, 2], "uid", None, (0, 1)])
def test_rejects_non_mapping(bad):
    with pytest.raises(TypeError):
        assess_epoch_convergence(bad, {0: 1})
    with pytest.raises(TypeError):
        assess_epoch_convergence({0: 1}, bad)


@pytest.mark.parametrize("uid", ["0", 1.0, True, None])
def test_rejects_non_int_uid(uid):
    with pytest.raises(TypeError):
        assess_epoch_convergence({uid: 1}, {0: 1})


def test_rejects_negative_uid():
    with pytest.raises(ValueError):
        assess_epoch_convergence({0: 1}, {-1: 1})


@pytest.mark.parametrize("value", ["1", None, True, [1]])
def test_rejects_non_numeric_amount(value):
    with pytest.raises(TypeError):
        assess_epoch_convergence({0: value}, {0: 1})


@pytest.mark.parametrize(
    "value", [-1, float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity")]
)
def test_rejects_negative_or_non_finite_amount(value):
    with pytest.raises(ValueError):
        assess_epoch_convergence({0: 1}, {0: value})


def test_rejects_empty_or_all_zero_mapping():
    with pytest.raises(ValueError, match="realized_alpha must not be empty"):
        assess_epoch_convergence({}, {0: 1})
    with pytest.raises(ValueError, match="target_weights must not all be zero"):
        assess_epoch_convergence({0: 1}, {0: 0, 1: 0})


@pytest.mark.parametrize("tolerance", [-0.01, 1.5, float("nan")])
def test_rejects_out_of_range_tolerance(tolerance):
    with pytest.raises(ValueError):
        assess_epoch_convergence({0: 1}, {0: 1}, tolerance=tolerance)


def test_rejects_non_numeric_tolerance():
    with pytest.raises(TypeError):
        assess_epoch_convergence({0: 1}, {0: 1}, tolerance="0.1")


def _epoch(realized_first: int) -> EpochConvergence:
    return assess_epoch_convergence({0: realized_first, 1: 100 - realized_first}, {0: 1, 1: 1})


def test_trend_converging():
    trend = assess_convergence_trend([_epoch(80), _epoch(65), _epoch(50)])
    assert trend == ConvergenceTrend(
        epoch_count=3,
        total_variations=(0.3, 0.15, 0.0),
        change=-0.3,
        direction="converging",
        converged_now=True,
    )


def test_trend_diverging():
    trend = assess_convergence_trend([_epoch(52), _epoch(70)])
    assert trend.direction == "diverging"
    assert trend.change == 0.18
    assert trend.converged_now is False


def test_trend_stable_within_band():
    trend = assess_convergence_trend([_epoch(70), _epoch(30)])
    assert trend.direction == "stable"
    assert trend.change == 0.0
    assert assess_convergence_trend([_epoch(70), _epoch(69)], stable_band=0.02).direction == "stable"
    assert assess_convergence_trend([_epoch(70), _epoch(69)], stable_band=0).direction == "converging"


def test_trend_rejects_invalid_input():
    with pytest.raises(TypeError):
        assess_convergence_trend("epochs")
    with pytest.raises(TypeError):
        assess_convergence_trend([_epoch(50), {"total_variation": 0.0}])
    with pytest.raises(ValueError):
        assess_convergence_trend([_epoch(50)])
    with pytest.raises(ValueError):
        assess_convergence_trend([_epoch(50), _epoch(60)], stable_band=-0.1)
    with pytest.raises(ValueError):
        assess_convergence_trend([_epoch(50), _epoch(60)], stable_band=2)
