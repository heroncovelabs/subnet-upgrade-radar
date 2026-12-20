from decimal import Decimal
from fractions import Fraction

import pytest

from subnet_upgrade_radar.emission_concentration_gini_hhi import (
    ConcentrationIndex,
    computeEmissionConcentration,
)


def test_equal_shares_have_zero_gini():
    result = computeEmissionConcentration([0.25, 0.25, 0.25, 0.25])
    assert result == ConcentrationIndex(
        participant_count=4,
        gini=0.0,
        hhi=2500.0,
        effective_participants=4.0,
        level="high",
    )


def test_unequal_shares_exact_values():
    result = computeEmissionConcentration([1, 2, 3, 4])
    assert result.gini == 0.25
    assert result.hhi == 3000.0
    assert result.effective_participants == pytest.approx(3.333333)
    assert result.level == "high"


def test_single_participant_is_maximally_concentrated():
    result = computeEmissionConcentration([7])
    assert result == ConcentrationIndex(1, 0.0, 10000.0, 1.0, "high")


def test_one_participant_receives_everything():
    result = computeEmissionConcentration([0, 0, 0, 5])
    assert result.gini == 0.75
    assert result.hhi == 10000.0
    assert result.effective_participants == 1.0


def test_unconcentrated_level():
    result = computeEmissionConcentration([1] * 10)
    assert result.hhi == 1000.0
    assert result.gini == 0.0
    assert result.level == "unconcentrated"


def test_moderate_level():
    result = computeEmissionConcentration([1] * 5)
    assert result.hhi == 2000.0
    assert result.level == "moderate"


def test_level_boundaries_are_inclusive_of_upper_band():
    at_1500 = computeEmissionConcentration([20, 20, 15, 15, 10, 10, 5, 5])
    assert at_1500.hhi == 1500.0
    assert at_1500.level == "moderate"
    at_2500 = computeEmissionConcentration([1, 1, 1, 1])
    assert at_2500.level == "high"


def test_just_below_boundary_is_lower_level():
    result = computeEmissionConcentration([25, 15, 10, 10, 10, 10, 10, 10])
    assert result.hhi == 1450.0
    assert result.level == "unconcentrated"


def test_shares_are_normalized_by_total():
    fractions = computeEmissionConcentration([0.1, 0.2, 0.3, 0.4])
    percents = computeEmissionConcentration([10, 20, 30, 40])
    raw = computeEmissionConcentration([1_000_000, 2_000_000, 3_000_000, 4_000_000])
    assert fractions == percents == raw


def test_result_is_independent_of_order():
    shares = [5, 1, 9, 3, 0, 2]
    expected = computeEmissionConcentration(shares)
    assert computeEmissionConcentration(sorted(shares)) == expected
    assert computeEmissionConcentration(list(reversed(shares))) == expected


def test_accepts_mixed_numeric_types_and_tuples():
    result = computeEmissionConcentration((Decimal("1"), Fraction(2), 3.0, 4))
    assert result == computeEmissionConcentration([1, 2, 3, 4])


def test_values_are_rounded_deterministically():
    result = computeEmissionConcentration([1, 1, 1])
    assert result.hhi == 3333.333333
    assert result.effective_participants == 3.0
    assert computeEmissionConcentration([1, 1, 1]) == result


def test_does_not_mutate_input():
    shares = [3, 1, 2]
    computeEmissionConcentration(shares)
    assert shares == [3, 1, 2]


def test_empty_shares_rejected():
    with pytest.raises(ValueError, match="empty"):
        computeEmissionConcentration([])


def test_all_zero_shares_rejected():
    with pytest.raises(ValueError, match="zero"):
        computeEmissionConcentration([0, 0.0, Decimal(0)])


@pytest.mark.parametrize(
    "bad",
    [-1, float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_invalid_share_values_rejected(bad):
    with pytest.raises(ValueError, match="index 1"):
        computeEmissionConcentration([1, bad])


@pytest.mark.parametrize("bad", [True, "0.5", None, [1]])
def test_non_numeric_shares_rejected(bad):
    with pytest.raises(TypeError, match="index 0"):
        computeEmissionConcentration([bad, 1])


@pytest.mark.parametrize("bad", ["0.5", b"1", {"a": 1}, None, 3, (x for x in [1, 2])])
def test_non_sequence_input_rejected(bad):
    with pytest.raises(TypeError, match="sequence"):
        computeEmissionConcentration(bad)
