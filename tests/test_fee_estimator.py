from decimal import Decimal, ROUND_CEILING, localcontext

import pytest

from subnet_upgrade_radar.fee_estimator import estimate_upgrade_tx_fees

RAO_PER_TAO = 1_000_000_000
INT_ARGUMENT_NAMES = ("weight_units", "base_fee_rao", "per_weight_rao")


def _expected_tao(fee_rao):
    """Build the exact nine-decimal TAO value for a non-negative rao amount."""
    whole, fractional = divmod(fee_rao, RAO_PER_TAO)
    return Decimal(f"{whole}.{fractional:09d}")


def _floor_product(unscaled, multiplier):
    """Exact floor of ``unscaled * multiplier`` for a non-negative Decimal."""
    numerator, denominator = multiplier.as_integer_ratio()
    return unscaled * numerator // denominator


def _call_with_int_argument(name, value):
    arguments = {"weight_units": 1, "base_fee_rao": 1, "per_weight_rao": 1}
    arguments[name] = value
    return estimate_upgrade_tx_fees(**arguments)


def _call_with_multiplier(multiplier):
    return estimate_upgrade_tx_fees(
        1, base_fee_rao=1_000, per_weight_rao=1, multiplier=multiplier
    )


def test_default_multiplier_is_one():
    implicit = estimate_upgrade_tx_fees(11, base_fee_rao=5, per_weight_rao=3)
    explicit = estimate_upgrade_tx_fees(
        11, base_fee_rao=5, per_weight_rao=3, multiplier=Decimal("1")
    )
    assert implicit == explicit
    assert implicit == {"fee_rao": 38, "fee_tao": Decimal("0.000000038")}


def test_exact_base_plus_per_weight_formula():
    result = estimate_upgrade_tx_fees(7, base_fee_rao=100, per_weight_rao=9)
    assert result == {"fee_rao": 163, "fee_tao": Decimal("0.000000163")}


def test_zero_weight_uses_base_fee_only():
    result = estimate_upgrade_tx_fees(0, base_fee_rao=42, per_weight_rao=999)
    assert result["fee_rao"] == 42
    assert result["fee_tao"] == Decimal("0.000000042")


def test_zero_fees_yield_zero_fee():
    result = estimate_upgrade_tx_fees(0, base_fee_rao=0, per_weight_rao=0)
    assert result == {"fee_rao": 0, "fee_tao": Decimal("0.000000000")}
    assert type(result["fee_rao"]) is int
    assert type(result["fee_tao"]) is Decimal


@pytest.mark.parametrize(
    "multiplier", [0, Decimal("0"), 0.0, "0", Decimal("0.000"), "0.000"]
)
def test_zero_multiplier_yields_zero_fee(multiplier):
    result = estimate_upgrade_tx_fees(
        10**20,
        base_fee_rao=10**30,
        per_weight_rao=10**25,
        multiplier=multiplier,
    )
    assert result == {"fee_rao": 0, "fee_tao": Decimal("0.000000000")}


@pytest.mark.parametrize(
    ("unscaled", "multiplier", "expected"),
    [
        (5, Decimal("0.5"), 2),
        (4, Decimal("0.5"), 2),
        (1, Decimal("0.9999999999999999999999999999"), 0),
        (10**28, Decimal("1e-28"), 1),
        (10**28 - 1, Decimal("1e-28"), 0),
        (
            10**28 - 1,
            Decimal("1.0000000000000000000000000001"),
            10**28 - 1,
        ),
        (
            10**28,
            Decimal("1.0000000000000000000000000001"),
            10**28 + 1,
        ),
    ],
)
def test_fee_rao_floors_fractional_products(unscaled, multiplier, expected):
    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=unscaled, per_weight_rao=0, multiplier=multiplier
    )
    assert result["fee_rao"] == expected
    assert result["fee_tao"] == _expected_tao(expected)


def test_large_integer_inputs_beyond_decimal_precision_are_exact():
    weight_units = 10**20 + 7
    base_fee_rao = 10**40 + 123456789
    per_weight_rao = 10**35 + 987654321
    unscaled = base_fee_rao + per_weight_rao * weight_units

    result = estimate_upgrade_tx_fees(
        weight_units,
        base_fee_rao=base_fee_rao,
        per_weight_rao=per_weight_rao,
    )

    assert result["fee_rao"] == unscaled
    assert result["fee_tao"] == _expected_tao(unscaled)


def test_huge_integer_multiplier_is_exact():
    base_fee_rao = 10**30 + 1
    multiplier = 10**25 + 3
    expected = base_fee_rao * multiplier

    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=base_fee_rao, per_weight_rao=0, multiplier=multiplier
    )

    assert result["fee_rao"] == expected
    assert result["fee_tao"] == _expected_tao(expected)


@pytest.mark.parametrize(
    ("unscaled", "multiplier"),
    [
        (10**30 + 7, Decimal("1.0000000000000000000000000001")),
        (10**40 + 12345, Decimal("0.0000000000000000000000000001")),
        (10**50 + 1, Decimal("123456789.12345678901234567890123456789")),
        (10**35 + 1, Decimal("0.9999999999999999999999999999999999")),
    ],
)
def test_fractional_multiplier_precision_on_huge_values(unscaled, multiplier):
    expected = _floor_product(unscaled, multiplier)

    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=unscaled, per_weight_rao=0, multiplier=multiplier
    )

    assert result["fee_rao"] == expected
    assert result["fee_tao"] == _expected_tao(expected)


def test_results_do_not_depend_on_decimal_context():
    unscaled = 10**30 + 7
    multiplier = Decimal("1.0000000000000000000000000001")
    expected = _floor_product(unscaled, multiplier)

    with localcontext() as context:
        context.prec = 6
        context.rounding = ROUND_CEILING
        result = estimate_upgrade_tx_fees(
            0, base_fee_rao=unscaled, per_weight_rao=0, multiplier=multiplier
        )

    assert result["fee_rao"] == expected
    assert result["fee_tao"] == _expected_tao(expected)


@pytest.mark.parametrize(
    ("fee_rao", "expected_tao"),
    [
        (0, Decimal("0.000000000")),
        (1, Decimal("0.000000001")),
        (999_999_999, Decimal("0.999999999")),
        (1_000_000_000, Decimal("1.000000000")),
        (1_000_000_001, Decimal("1.000000001")),
        (1_234_567_890, Decimal("1.234567890")),
        (5_000_000_007, Decimal("5.000000007")),
    ],
)
def test_fee_tao_uses_exact_nine_decimal_conversion(fee_rao, expected_tao):
    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=fee_rao, per_weight_rao=0
    )
    whole, fractional = divmod(fee_rao, RAO_PER_TAO)

    assert result["fee_rao"] == fee_rao
    assert result["fee_tao"] == expected_tao
    assert f"{result['fee_tao']:.9f}" == f"{whole}.{fractional:09d}"


def test_fee_tao_is_exact_for_values_beyond_decimal_precision():
    fee_rao = 10**40 + 1
    expected_tao = _expected_tao(fee_rao)

    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=fee_rao, per_weight_rao=0
    )

    assert result["fee_tao"] == expected_tao
    assert f"{result['fee_tao']:.9f}" == f"{expected_tao:.9f}"


@pytest.mark.parametrize(
    ("multiplier", "expected_fee_rao"),
    [
        (Decimal("1.5"), 1_500),
        (2, 2_000),
        (0.5, 500),
        ("1.25", 1_250),
        ("1e3", 1_000_000),
        (Decimal("1E+3"), 1_000_000),
        (10**30, 10**33),
    ],
)
def test_multiplier_accepts_decimal_int_float_and_str(
    multiplier, expected_fee_rao
):
    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=1_000, per_weight_rao=0, multiplier=multiplier
    )
    assert result["fee_rao"] == expected_fee_rao


@pytest.mark.parametrize(
    ("unscaled", "multiplier", "expected"),
    [
        (100, 0.29, 29),
        (100, 1.15, 115),
        (10**28, 0.1, 10**27),
        (10**28, "0.1", 10**27),
    ],
)
def test_multiplier_coercion_is_exact_not_binary_float(
    unscaled, multiplier, expected
):
    result = estimate_upgrade_tx_fees(
        0, base_fee_rao=unscaled, per_weight_rao=0, multiplier=multiplier
    )
    assert result["fee_rao"] == expected


def test_fee_parameters_are_keyword_only():
    with pytest.raises(TypeError):
        estimate_upgrade_tx_fees(1, 2, 3)
    with pytest.raises(TypeError):
        estimate_upgrade_tx_fees(1, 2, per_weight_rao=3)

    result = estimate_upgrade_tx_fees(
        weight_units=1, base_fee_rao=2, per_weight_rao=3
    )
    assert result["fee_rao"] == 5


def test_repeated_calls_are_deterministic():
    arguments = {
        "base_fee_rao": 10**30 + 7,
        "per_weight_rao": 999_999_937,
        "multiplier": Decimal("1.0000000000000000000000000001"),
    }
    results = [
        estimate_upgrade_tx_fees(123_456_789, **arguments) for _ in range(5)
    ]

    assert all(result == results[0] for result in results)
    assert all(list(result) == ["fee_rao", "fee_tao"] for result in results)
    assert all(
        result["fee_tao"].as_tuple() == results[0]["fee_tao"].as_tuple()
        for result in results
    )


def test_return_has_exactly_fee_rao_then_fee_tao_with_exact_types():
    result = estimate_upgrade_tx_fees(3, base_fee_rao=1, per_weight_rao=2)

    assert type(result) is dict
    assert list(result.keys()) == ["fee_rao", "fee_tao"]
    assert len(result) == 2
    assert type(result["fee_rao"]) is int
    assert type(result["fee_tao"]) is Decimal
    assert result["fee_rao"] == 7
    assert result["fee_tao"] == Decimal("0.000000007")


@pytest.mark.parametrize("name", INT_ARGUMENT_NAMES)
@pytest.mark.parametrize(
    "value",
    [True, False, 1.0, 0.0, "1", b"1", None, Decimal(1), [1], (1,), {"v": 1}, 1 + 0j],
)
def test_integer_arguments_reject_non_int_types(name, value):
    with pytest.raises(TypeError):
        _call_with_int_argument(name, value)


@pytest.mark.parametrize("name", INT_ARGUMENT_NAMES)
@pytest.mark.parametrize("value", [-1, -(10**30)])
def test_integer_arguments_reject_negative_values(name, value):
    with pytest.raises(ValueError):
        _call_with_int_argument(name, value)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        b"1",
        bytearray(b"1"),
        [1],
        (1,),
        {"v": 1},
        1 + 0j,
        frozenset({1}),
    ],
)
def test_multiplier_rejects_unsupported_types(value):
    with pytest.raises(TypeError):
        _call_with_multiplier(value)


@pytest.mark.parametrize(
    "value",
    ["", " ", "abc", "1.2.3", "1,5", "one", "0x10", "--1", "+-1", "1 2"],
)
def test_multiplier_rejects_malformed_strings(value):
    with pytest.raises(ValueError):
        _call_with_multiplier(value)


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
        float("-inf"),
        "NaN",
        "Infinity",
        "-Infinity",
        "inf",
        "-inf",
        Decimal("-0.001"),
        Decimal("-1"),
        -1,
        -0.5,
        -(10**40),
        "-1",
        "-0.5",
        "-1e3",
    ],
)
def test_multiplier_rejects_non_finite_and_negative_values(value):
    with pytest.raises(ValueError):
        _call_with_multiplier(value)