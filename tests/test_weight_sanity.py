from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from subnet_upgrade_radar.weight_sanity import WeightCheckResult, validate_and_normalize_u16_weights


def assert_rejected(result, fragment):
    assert not result.ok
    assert result.uids == ()
    assert result.weights == ()
    assert any(fragment in error for error in result.errors), result.errors


def test_max_upscales_and_sorts_by_uid():
    result = validate_and_normalize_u16_weights([7, 2, 5], [1.0, 4.0, 2.0])
    assert result == WeightCheckResult(ok=True, uids=(2, 5, 7), weights=(65535, 32768, 16384))


def test_result_is_independent_of_order_and_scale():
    first = validate_and_normalize_u16_weights([1, 2, 3], [1, 2, 3])
    second = validate_and_normalize_u16_weights((3, 1, 2), (Fraction(3, 10), Fraction(1, 10), Fraction(2, 10)))
    assert first == second
    assert first.weights == (21845, 43690, 65535)


def test_huge_weights_do_not_overflow():
    result = validate_and_normalize_u16_weights([0, 1], [1e308, 1e308])
    assert result.weights == (65535, 65535)


def test_zero_and_rounded_to_zero_weights_are_dropped():
    result = validate_and_normalize_u16_weights([0, 1, 2], [1.0, 0.0, 1e-9])
    assert (result.uids, result.weights) == ((0,), (65535,))


def test_accepts_u16_boundary_uids_and_generators():
    result = validate_and_normalize_u16_weights(iter([0, 65535]), (w for w in [1, 1]))
    assert result.uids == (0, 65535)


@pytest.mark.parametrize(
    "uids, weights, fragment",
    [
        ([1, 1], [1, 2], "duplicate uid 1"),
        ([-1], [1], "u16 range"),
        ([65536], [1], "u16 range"),
        ([True], [1], "must be an integer"),
        ([1.0], [1], "must be an integer"),
        ([1], [-0.5], "negative"),
        ([1], [float("nan")], "NaN or Inf"),
        ([1], [float("inf")], "NaN or Inf"),
        ([1], [float("-inf")], "NaN or Inf"),
        ([1], ["1"], "real number"),
        ([1], [None], "real number"),
        ([1, 2], [0, 0.0], "sum to zero"),
        ([], [], "empty"),
        ([1, 2], [1], "length mismatch"),
        (None, [1], "uids must be an ordered iterable"),
        ([1], 5, "raw_weights must be an ordered iterable"),
        ({1, 2}, [1, 2], "uids must be an ordered iterable"),
    ],
)
def test_rejects_invalid_input(uids, weights, fragment):
    assert_rejected(validate_and_normalize_u16_weights(uids, weights), fragment)


def test_reports_every_problem():
    result = validate_and_normalize_u16_weights([1, 1], [-1, float("nan")])
    assert len(result.errors) == 3


def test_errors_do_not_echo_raw_values():
    result = validate_and_normalize_u16_weights(["secret-uid"], ["secret-weight"])
    assert not any("secret" in error for error in result.errors)


@pytest.mark.parametrize("limit", [0, -1, 65536, 1.5, True])
def test_rejects_invalid_max_weight_limit(limit):
    result = validate_and_normalize_u16_weights([1], [1], max_weight_limit=limit)
    assert_rejected(result, "max_weight_limit")


@pytest.mark.parametrize("minimum", [-1, 1.5, True])
def test_rejects_invalid_min_allowed_weights(minimum):
    result = validate_and_normalize_u16_weights([1], [1], min_allowed_weights=minimum)
    assert_rejected(result, "min_allowed_weights")


def test_max_weight_limit_boundary():
    # Two equal weights each hold half the total; 32767/65535 is just below half.
    assert validate_and_normalize_u16_weights([1, 2], [1, 1], max_weight_limit=32768).ok
    assert_rejected(
        validate_and_normalize_u16_weights([1, 2], [1, 1], max_weight_limit=32767),
        "exceeds max_weight_limit",
    )


def test_min_allowed_weights_counts_nonzero_entries():
    assert validate_and_normalize_u16_weights([1, 2], [1, 1], min_allowed_weights=2).ok
    assert_rejected(
        validate_and_normalize_u16_weights([1, 2], [1, 0], min_allowed_weights=2),
        "at least 2 required",
    )


def test_result_is_immutable():
    result = validate_and_normalize_u16_weights([1], [1])
    with pytest.raises(FrozenInstanceError):
        result.ok = False
