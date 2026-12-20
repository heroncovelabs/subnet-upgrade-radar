import json
import math
from decimal import Decimal

import pytest

from subnet_upgrade_radar.cross_subnet_weight_correlation_matrix import (
    CORRELATION_DECIMALS,
    UNDEFINED_CORRELATION,
    SubnetWeightCorrelation,
    WeightCorrelationMatrix,
    computeWeightCorrelationMatrix,
    compute_weight_correlation_matrix,
    pearson_correlation,
)


def _reference_pearson(xs, ys):
    """Naive two-pass reference implementation used to cross-check results."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def _assert_rows_close(matrix, expected, places=CORRELATION_DECIMALS):
    assert len(matrix) == len(expected)
    for row, expected_row in zip(matrix, expected):
        assert len(row) == len(expected_row)
        for value, expected_value in zip(row, expected_row):
            if expected_value is None:
                assert value is None
            else:
                assert isinstance(value, float)
                assert round(value, places) == round(expected_value, places)


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_perfect_positive_and_negative_correlation():
    result = computeWeightCorrelationMatrix(
        {
            "subnet_a": [1, 2, 3, 4],
            "subnet_b": [2, 4, 6, 8],
            "subnet_c": [8, 6, 4, 2],
        }
    )
    assert isinstance(result, WeightCorrelationMatrix)
    assert result.subnet_keys == ("subnet_a", "subnet_b", "subnet_c")
    assert result.matrix == (
        (1.0, 1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    )


def test_known_fractional_correlations_and_rounding():
    # x = 1..5, y = [2, 1, 4, 3, 5] -> r = 0.8 exactly.
    # z = [1, 3, 2, 5, 4] -> r(x, z) = 0.8 exactly, r(y, z) = 0.3.
    result = computeWeightCorrelationMatrix(
        {"alpha": [1, 2, 3, 4, 5], "beta": [2, 1, 4, 3, 5], "gamma": [1, 3, 2, 5, 4]}
    )
    assert result.correlation("alpha", "beta") == 0.8
    assert result.correlation("alpha", "gamma") == 0.8
    assert result.correlation("beta", "gamma") == 0.3
    assert result.correlation("alpha", "alpha") == 1.0


def test_irrational_correlation_is_rounded_to_six_decimals():
    # x = [1, 2, 3], y = [1, 2, 5]:  cov = 8/3, sx = sy = sqrt(2/3),
    # so r = (8/3) / (sqrt(2/3) * sqrt(14/3)) = 8 / sqrt(28) = 1.5118... -> 0.960769.
    result = computeWeightCorrelationMatrix({"x": [1, 2, 3], "y": [1, 2, 5]})
    expected = round(_reference_pearson([1, 2, 3], [1, 2, 5]), CORRELATION_DECIMALS)
    assert result.correlation("x", "y") == expected
    assert result.correlation("x", "y") == 0.960769


def test_truncating_correlation_is_rounded_not_truncated():
    xs, ys = [1, 2, 3, 4], [1, 2, 4, 8]
    result = computeWeightCorrelationMatrix({"x": xs, "y": ys})
    expected = round(_reference_pearson(xs, ys), CORRELATION_DECIMALS)
    assert result.correlation("x", "y") == expected
    assert result.correlation("x", "y") == 0.959166


def test_full_matrix_matches_reference_implementation():
    series = {
        "s1": [0.1, 0.5, 0.9, 0.3, 0.7],
        "s2": [0.9, 0.4, 0.2, 0.8, 0.1],
        "s3": [0.3, 0.3, 0.4, 0.55, 0.72],
        "s4": [10, 20, 30, 40, 50],
    }
    result = computeWeightCorrelationMatrix(series)
    keys = result.subnet_keys
    assert keys == ("s1", "s2", "s3", "s4")
    for i, key_i in enumerate(keys):
        for j, key_j in enumerate(keys):
            if i == j:
                assert result.matrix[i][j] == 1.0
                continue
            expected = _reference_pearson(series[key_i], series[key_j])
            assert result.matrix[i][j] == round(expected, CORRELATION_DECIMALS)
            assert result.matrix[i][j] == result.matrix[j][i]


def test_matrix_is_symmetric_and_aligned_with_keys():
    result = computeWeightCorrelationMatrix(
        {
            "b": [1, 5, 2, 8],
            "a": [3, 4, 2, 7],
            "c": [2, 9, 1, 4],
        }
    )
    n = len(result.subnet_keys)
    assert n == 3
    assert len(result) == n
    assert len(result.matrix) == n
    for i in range(n):
        assert len(result.matrix[i]) == n
        assert result.matrix[i][i] == 1.0
        for j in range(n):
            assert result.matrix[i][j] == result.matrix[j][i]

    # Each matrix cell agrees with the pairwise record for that pair.
    by_pair = {(p.subnet_a, p.subnet_b): p for p in result.pairwise}
    for i in range(n):
        for j in range(i + 1, n):
            pair = by_pair[(result.subnet_keys[i], result.subnet_keys[j])]
            assert pair.correlation == result.matrix[i][j]
            assert pair.observations == 4
            assert pair.defined is True


def test_pairwise_records_are_lexicographically_ordered():
    result = computeWeightCorrelationMatrix(
        {"z": [1, 2, 3], "m": [3, 2, 1], "a": [2, 2, 3], "b": [1, 3, 2]}
    )
    assert result.subnet_keys == ("a", "b", "m", "z")
    assert [(p.subnet_a, p.subnet_b) for p in result.pairwise] == [
        ("a", "b"),
        ("a", "m"),
        ("a", "z"),
        ("b", "m"),
        ("b", "z"),
        ("m", "z"),
    ]
    assert len(result.pairwise) == 6


def test_single_subnet_yields_one_by_one_matrix():
    result = computeWeightCorrelationMatrix({"only": [1, 2, 3]})
    assert result.subnet_keys == ("only",)
    assert result.matrix == ((1.0,),)
    assert result.pairwise == ()
    assert result.correlation("only", "only") == 1.0


def test_two_subnets_produce_one_pairwise_record():
    result = computeWeightCorrelationMatrix({"x": [1, 2, 3], "y": [2, 4, 6]})
    assert result.matrix == ((1.0, 1.0), (1.0, 1.0))
    assert result.pairwise == (
        SubnetWeightCorrelation(
            subnet_a="x", subnet_b="y", correlation=1.0, observations=3, defined=True
        ),
    )


def test_two_subnets_with_imperfect_correlation():
    # x = [1, 2, 3], y = [1, 2, 5]: r = 8 / sqrt(28) ~= 0.960769.
    result = computeWeightCorrelationMatrix({"x": [1, 2, 3], "y": [1, 2, 5]})
    coefficient = result.correlation("x", "y")
    assert coefficient == round(_reference_pearson([1, 2, 3], [1, 2, 5]), CORRELATION_DECIMALS)
    assert coefficient == 0.960769
    assert result.matrix == ((1.0, coefficient), (coefficient, 1.0))
    assert result.pairwise[0] == SubnetWeightCorrelation(
        subnet_a="x", subnet_b="y", correlation=coefficient, observations=3, defined=True
    )


def test_integer_and_float_and_decimal_weights_are_interchangeable():
    as_int = computeWeightCorrelationMatrix({"a": [1, 2, 3], "b": [3, 2, 1]})
    as_float = computeWeightCorrelationMatrix({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    as_str_tuples = computeWeightCorrelationMatrix({"a": (1, 2, 3), "b": (3, 2, 1)})
    assert as_int == as_float == as_str_tuples


def test_zero_and_maximum_weight_boundaries_accepted():
    result = computeWeightCorrelationMatrix({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    # Both series have zero mean over the four binary observations.
    assert result.correlation("a", "b") == 0.0
    assert result.matrix[0][0] == 1.0


# ---------------------------------------------------------------------------
# Tie handling / undefined correlations
# ---------------------------------------------------------------------------


def test_constant_series_has_no_defined_correlation():
    result = computeWeightCorrelationMatrix(
        {"flat": [5, 5, 5, 5], "rising": [1, 2, 3, 4], "falling": [4, 3, 2, 1]}
    )
    assert result.subnet_keys == ("falling", "flat", "rising")
    assert result.correlation("flat", "flat") is None
    assert result.correlation("flat", "rising") is None
    assert result.correlation("flat", "falling") is None
    assert result.correlation("rising", "falling") == -1.0
    # Undefined cells are None, never NaN or infinity.
    for row in result.matrix:
        for value in row:
            assert value is None or math.isfinite(value)
    flat_pairs = [p for p in result.pairwise if "flat" in (p.subnet_a, p.subnet_b)]
    assert all(p.correlation is None and p.defined is False for p in flat_pairs)


def test_single_observation_series_is_undefined_but_zero_spread_diagonal_is_none():
    result = computeWeightCorrelationMatrix({"solo": [1.5], "pair": [1, 2, 3]})
    assert result.correlation("solo", "solo") is None
    assert result.correlation("pair", "pair") == 1.0
    assert result.correlation("solo", "pair") is None


def test_empty_series_is_undefined():
    result = computeWeightCorrelationMatrix({"empty": [], "full": [1, 2, 3]})
    assert result.correlation("empty", "empty") is None
    assert result.correlation("empty", "full") is None
    assert result.correlation("full", "full") == 1.0
    assert [p.observations for p in result.pairwise] == [0]
    assert result.pairwise[0].correlation is None


def test_mismatched_lengths_are_undefined():
    result = computeWeightCorrelationMatrix({"short": [1, 2], "long": [1, 2, 3]})
    assert result.correlation("short", "long") is None
    # Each series is still correlated with itself.
    assert result.correlation("short", "short") == 1.0
    assert result.correlation("long", "long") == 1.0
    [pair] = result.pairwise
    assert pair.correlation is None
    assert pair.defined is False
    assert pair.observations == 2


def test_all_undefined_matrix_contains_only_none_off_diagonal():
    result = computeWeightCorrelationMatrix({"a": [1], "b": [2], "c": [3]})
    assert result.matrix == ((None, None, None), (None, None, None), (None, None, None))
    assert all(p.correlation is None for p in result.pairwise)


def test_negative_correlation_is_not_confused_with_undefined():
    result = computeWeightCorrelationMatrix({"up": [1, 2, 3], "down": [3, 2, 1], "flat": [1, 1, 1]})
    assert result.correlation("up", "down") == -1.0
    assert result.correlation("up", "flat") is None
    assert UNDEFINED_CORRELATION is None
    # -1.0 is a defined number, distinct from the None used for undefined pairs.
    by_pair = {(p.subnet_a, p.subnet_b): p for p in result.pairwise}
    assert by_pair[("down", "up")].correlation == -1.0
    assert by_pair[("down", "up")].defined is True
    assert by_pair[("down", "flat")].correlation is None
    assert by_pair[("down", "flat")].defined is False
    assert by_pair[("flat", "up")].correlation is None
    assert by_pair[("flat", "up")].defined is False


def test_negative_weights_are_rejected_before_correlation_can_be_computed():
    # Negating a series produces negative weights, which are invalid input.
    with pytest.raises(ValueError):
        computeWeightCorrelationMatrix({"a": [0.3, 0.3], "b": [-0.3, -0.3]})


# ---------------------------------------------------------------------------
# Determinism and stable ordering
# ---------------------------------------------------------------------------


def test_result_is_independent_of_input_insertion_order():
    items = [
        ("subnet_3", [1, 9, 3, 7]),
        ("subnet_1", [2, 4, 6, 8]),
        ("subnet_2", [8, 6, 4, 2]),
        ("subnet_10", [5, 5, 5, 5]),
    ]
    forward = computeWeightCorrelationMatrix(dict(items))
    backward = computeWeightCorrelationMatrix(dict(reversed(items)))
    shuffled = computeWeightCorrelationMatrix(
        {"subnet_2": items[2][1], "subnet_10": items[3][1], "subnet_3": items[0][1], "subnet_1": items[1][1]}
    )
    assert forward == backward == shuffled
    # Lexical order: "subnet_10" sorts before "subnet_2".
    assert forward.subnet_keys == ("subnet_1", "subnet_10", "subnet_2", "subnet_3")


def test_ordering_is_lexical_and_not_numeric_for_string_keys():
    result = computeWeightCorrelationMatrix({"10": [1, 2], "2": [2, 1], "1": [1, 3]})
    assert result.subnet_keys == ("1", "10", "2")


def test_integer_netuid_keys_are_preserved_and_sorted_stably():
    result = computeWeightCorrelationMatrix({3: [1, 2, 3], 1: [3, 2, 1], 2: [1, 1, 1]})
    assert result.subnet_keys == (1, 2, 3)
    assert result.correlation(1, 3) == -1.0
    assert result.correlation(2, 1) is None
    assert result.row(1) == {1: 1.0, 2: None, 3: -1.0}
    assert result.row(2) == {1: None, 2: None, 3: None}
    assert result.row(3) == {1: -1.0, 2: None, 3: 1.0}
    assert result.to_dict()["matrix"] == {
        "1": {"1": 1.0, "2": None, "3": -1.0},
        "2": {"1": None, "2": None, "3": None},
        "3": {"1": -1.0, "2": None, "3": 1.0},
    }


def test_mixed_key_types_sort_without_type_error():
    result = computeWeightCorrelationMatrix({2: [1, 2], "1": [2, 1]})
    # int keys come before str keys under the (type name, str) sort key.
    assert result.subnet_keys == (2, "1")


def test_result_is_stable_across_repeated_calls():
    data = {"a": [0.3, 0.1, 0.8], "b": [0.2, 0.9, 0.4], "c": [0.6, 0.5, 0.7]}
    first = computeWeightCorrelationMatrix(data)
    second = computeWeightCorrelationMatrix(dict(data))
    assert first == second
    assert first.to_json() == second.to_json()


def test_keys_with_surrounding_whitespace_are_stripped():
    result = computeWeightCorrelationMatrix({"  subnet_a  ": [1, 2, 3], "subnet_b\t": [3, 2, 1]})
    assert result.subnet_keys == ("subnet_a", "subnet_b")
    assert result.correlation(" subnet_a ", "subnet_b") == -1.0


def test_duplicate_keys_after_stripping_rejected():
    with pytest.raises(ValueError, match="duplicate subnet key"):
        computeWeightCorrelationMatrix({" a": [1, 2], "a ": [2, 1]})
    with pytest.raises(ValueError, match="duplicate subnet key"):
        computeWeightCorrelationMatrix({"a": [1, 2], "a\t": [2, 1]})


def test_integer_and_string_keys_with_same_digits_are_distinct():
    result = computeWeightCorrelationMatrix({1: [1, 2], "1": [2, 1]})
    assert result.subnet_keys == (1, "1")
    assert result.correlation(1, "1") == -1.0


# ---------------------------------------------------------------------------
# Empty / degenerate inputs
# ---------------------------------------------------------------------------


def test_empty_mapping_returns_empty_matrix():
    result = computeWeightCorrelationMatrix({})
    assert isinstance(result, WeightCorrelationMatrix)
    assert result.subnet_keys == ()
    assert result.matrix == ()
    assert result.pairwise == ()
    assert len(result) == 0
    assert result.to_dict() == {"subnet_keys": [], "matrix": {}, "pairwise": []}


# ---------------------------------------------------------------------------
# Output not sharing state with the caller
# ---------------------------------------------------------------------------


def test_mutating_input_after_the_call_does_not_change_result():
    source = {"a": [1, 2, 3], "b": [3, 2, 1]}
    result = computeWeightCorrelationMatrix(source)
    source["a"].append(100)
    source["c"] = [1, 1, 1]
    assert result.subnet_keys == ("a", "b")
    assert result.correlation("a", "b") == -1.0
    # Matrices and keys are immutable tuples.
    assert isinstance(result.matrix, tuple)
    assert all(isinstance(row, tuple) for row in result.matrix)
    assert isinstance(result.subnet_keys, tuple)
    assert isinstance(result.pairwise, tuple)


def test_generators_and_other_iterables_are_accepted_as_series():
    result = computeWeightCorrelationMatrix(
        {
            "from_generator": (x for x in [1, 2, 3, 4]),
            "from_range": range(1, 5),
            "from_tuple": (1, 2, 3, 4),
            "from_map": map(float, [1, 2, 3, 4]),
        }
    )
    assert result.subnet_keys == ("from_generator", "from_map", "from_range", "from_tuple")
    assert all(result.correlation("from_range", k) == 1.0 for k in result.subnet_keys)


def test_mapping_subclass_and_ordered_input_accepted():
    from collections import OrderedDict

    ordered = OrderedDict([("b", [3, 2, 1]), ("a", [1, 2, 3])])
    result = computeWeightCorrelationMatrix(ordered)
    assert result.subnet_keys == ("a", "b")


# ---------------------------------------------------------------------------
# Matrix record helpers
# ---------------------------------------------------------------------------


def test_correlation_lookup_unknown_key_raises_key_error():
    result = computeWeightCorrelationMatrix({"a": [1, 2, 3], "b": [3, 2, 1]})
    with pytest.raises(KeyError):
        result.correlation("a", "missing")
    with pytest.raises(KeyError):
        result.correlation("missing", "a")


def test_row_and_length():
    result = computeWeightCorrelationMatrix({"a": [1, 2, 3], "b": [1, 3, 5], "c": [5, 3, 1]})
    assert len(result) == 3
    assert result.row("b") == {"a": 1.0, "b": 1.0, "c": -1.0}
    with pytest.raises(KeyError):
        result.row("nope")


def test_to_dict_and_to_json_are_stable_and_string_keyed():
    result = computeWeightCorrelationMatrix({1: [1, 2, 3], 2: [3, 2, 1]})
    payload = result.to_dict()
    assert payload == {
        "subnet_keys": ["1", "2"],
        "matrix": {"1": {"1": 1.0, "2": -1.0}, "2": {"1": -1.0, "2": 1.0}},
        "pairwise": [
            {
                "subnet_a": 1,
                "subnet_b": 2,
                "correlation": -1.0,
                "observations": 3,
                "defined": True,
            }
        ],
    }
    assert json.loads(result.to_json()) == payload
    # sort_keys keeps key ordering deterministic.
    assert result.to_json().startswith('{"matrix": {"1": {"1": 1.0, "2": -1.0}')


def test_to_dict_contains_none_for_undefined_cells_not_nan():
    result = computeWeightCorrelationMatrix({"flat": [1, 1, 1], "up": [1, 2, 3]})
    payload = result.to_dict()
    assert payload["matrix"]["flat"]["flat"] is None
    assert payload["matrix"]["flat"]["up"] is None
    assert payload["matrix"]["up"]["up"] == 1.0
    rendered = result.to_json()
    assert "NaN" not in rendered and "Infinity" not in rendered
    assert json.loads(rendered) == payload


def test_subnet_weight_correlation_to_dict():
    pair = SubnetWeightCorrelation(
        subnet_a="a", subnet_b="b", correlation=None, observations=1, defined=False
    )
    assert pair.to_dict() == {
        "subnet_a": "a",
        "subnet_b": "b",
        "correlation": None,
        "observations": 1,
        "defined": False,
    }


def test_components_match_pearson_correlation_helper():
    data = {"a": [0.1, 0.7, 0.4, 0.9], "b": [0.3, 0.2, 0.8, 0.5], "c": [5, 5, 5, 5]}
    result = computeWeightCorrelationMatrix(data)
    for i, key_i in enumerate(result.subnet_keys):
        for j, key_j in enumerate(result.subnet_keys):
            expected = (
                1.0
                if i == j and result.correlation(key_i, key_i) is not None
                else pearson_correlation(data[key_i], data[key_j])
            )
            assert result.matrix[i][j] == expected


def test_snake_case_alias_is_the_same_object():
    assert compute_weight_correlation_matrix is computeWeightCorrelationMatrix


# ---------------------------------------------------------------------------
# pearson_correlation helper
# ---------------------------------------------------------------------------


def test_pearson_correlation_helper_happy_path_and_undefined():
    assert pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0
    assert pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]) == -1.0
    assert pearson_correlation([1, 2, 3, 4], [1, 3, 2, 1]) == round(
        _reference_pearson([1, 2, 3, 4], [1, 3, 2, 1]), CORRELATION_DECIMALS
    )
    assert pearson_correlation([1, 2, 3], [1, 2]) is None
    assert pearson_correlation([1], [2]) is None
    assert pearson_correlation([5, 5, 5], [1, 2, 3]) is None
    assert pearson_correlation([], []) is None


def test_pearson_correlation_is_symmetric():
    left = [0.2, 0.9, 0.1, 0.55, 0.3]
    right = [0.7, 0.2, 0.6, 0.4, 0.4]
    assert pearson_correlation(left, right) == pearson_correlation(right, left)


def test_no_negative_zero_in_output():
    result = computeWeightCorrelationMatrix(
        {"a": [1, 2, 3, 4], "b": [4, 3, 2, 1], "c": [2, 4, 2, 4]}
    )
    for row in result.matrix:
        for value in row:
            if value is not None:
                assert math.copysign(1.0, value) > 0 or value != 0.0
    zero_corr = computeWeightCorrelationMatrix({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    value = zero_corr.correlation("a", "b")
    assert value == 0.0
    assert math.copysign(1.0, value) == 1.0


def test_very_large_weights_do_not_overflow_or_return_nan():
    big = 1e300
    result = computeWeightCorrelationMatrix(
        {"a": [big, 2 * big, 3 * big], "b": [3 * big, 2 * big, big]}
    )
    for row in result.matrix:
        for value in row:
            assert value is None or math.isfinite(value)
    assert result.correlation("a", "a") == 1.0
    assert result.correlation("a", "b") == -1.0


def test_very_large_dynamic_range_weights_stay_finite():
    # A tiny baseline plus a huge outlier: the correlation is defined and the
    # arithmetic must not overflow when squaring the deviations.
    result = computeWeightCorrelationMatrix(
        {"a": [0.0, 0.0, 1e300, 1e300], "b": [1e300, 0.0, 1e300, 0.0]}
    )
    for row in result.matrix:
        for value in row:
            assert value is None or (math.isfinite(value) and -1.0 <= value <= 1.0)


def test_very_small_weights_stay_finite():
    tiny = 1e-200
    result = computeWeightCorrelationMatrix(
        {"a": [tiny, 2 * tiny, 3 * tiny], "b": [2 * tiny, 4 * tiny, 6 * tiny]}
    )
    # The spread of these tiny numbers underflows to zero in float arithmetic,
    # so the pair is undefined rather than NaN or an exception.
    for row in result.matrix:
        for value in row:
            assert value is None or math.isfinite(value)
    assert result.correlation("a", "b") in (1.0, None)


def test_constant_large_series_is_undefined():
    result = computeWeightCorrelationMatrix({"a": [1e300, 1e300, 1e300], "b": [1.0, 2.0, 3.0]})
    assert result.correlation("a", "a") is None
    assert result.correlation("a", "b") is None


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, [], [("a", [1, 2])], "abc", 42])
def test_non_mapping_input_rejected(bad):
    with pytest.raises(TypeError):
        computeWeightCorrelationMatrix(bad)


@pytest.mark.parametrize("bad_key", [None, "", "   ", "\t\n", True, False, b"a", bytearray(b"a"), 1.0, (), []])
def test_invalid_subnet_keys_rejected(bad_key):
    with pytest.raises((TypeError, ValueError)):
        computeWeightCorrelationMatrix({bad_key: [1, 2]})


@pytest.mark.parametrize(
    "bad_series",
    [None, 5, 1.5, b"\x01\x02", bytearray(b"\x01\x02"), "123", {"a": 1}, {"1": 2}],
)
def test_non_iterable_or_text_series_rejected(bad_series):
    with pytest.raises(TypeError):
        computeWeightCorrelationMatrix({"a": bad_series})


@pytest.mark.parametrize(
    "bad_weight",
    ["1.0", None, True, False, b"1", [1], {"v": 1}, complex(1, 2), Decimal("1.5")],
)
def test_non_numeric_weights_rejected(bad_weight):
    with pytest.raises(TypeError):
        computeWeightCorrelationMatrix({"a": [1, bad_weight]})


@pytest.mark.parametrize("bad_weight", [-1, -0.0001, math.nan, math.inf, -math.inf, -1e300])
def test_negative_or_non_finite_weights_rejected(bad_weight):
    with pytest.raises(ValueError):
        computeWeightCorrelationMatrix({"a": [1, bad_weight]})


def test_error_message_pinpoints_subnet_and_index():
    with pytest.raises(ValueError, match=r"subnet a: weight at index 1 must be finite"):
        computeWeightCorrelationMatrix({"a": [1, math.nan]})
    with pytest.raises(ValueError, match=r"subnet b: weight at index 0 must be non-negative"):
        computeWeightCorrelationMatrix({"b": [-2]})
    with pytest.raises(TypeError, match=r"subnet a: weight at index 2 must be a number"):
        computeWeightCorrelationMatrix({"a": [1, 2, "x"]})


def test_pearson_correlation_helper_validates_inputs():
    with pytest.raises(ValueError):
        pearson_correlation([1, -1], [1, 2])
    with pytest.raises(TypeError):
        pearson_correlation([1, "2"], [1, 2])
    with pytest.raises(TypeError):
        pearson_correlation("12", [1, 2])


def test_input_iterables_are_not_consumed_when_validation_fails_midway():
    # A malformed later weight still raises; earlier series are never mutated.
    source = {"a": [1, 2, 3], "b": [1, -1, 3]}
    with pytest.raises(ValueError):
        computeWeightCorrelationMatrix(source)
    assert source == {"a": [1, 2, 3], "b": [1, -1, 3]}


def test_matrix_record_defaults_are_empty():
    empty = WeightCorrelationMatrix()
    assert empty.subnet_keys == ()
    assert empty.matrix == ()
    assert empty.pairwise == ()
    assert len(empty) == 0
