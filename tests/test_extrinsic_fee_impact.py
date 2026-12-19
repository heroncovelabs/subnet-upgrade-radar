from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext

import pytest

from subnet_upgrade_radar.extrinsic_fee_impact import (
    FeeImpactEstimate,
    estimate_runtime_fee_impact,
)


def _params(base_fee_rao, weight, fee_per_weight_rao):
    return {
        "base_fee_rao": base_fee_rao,
        "weight": weight,
        "fee_per_weight_rao": fee_per_weight_rao,
    }


OLD_PARAMS = {
    "set_weights": _params(100, 1_000, 2),
    "commit_weights": _params(50, 500, 2),
    "reveal_weights": _params(50, 800, 2),
    "register": _params(1_000_000, 0, 0),
}

NEW_PARAMS = {
    "set_weights": _params(100, 1_500, 2),
    "commit_weights": _params(50, 500, 2),
    "reveal_weights": _params(25, 800, 1),
    "register": _params(500_000, 0, 0),
}


def test_happy_path_validator_and_miner_spend():
    estimate = estimate_runtime_fee_impact(
        OLD_PARAMS,
        NEW_PARAMS,
        daily_calls={"set_weights": 20, "reveal_weights": 4, "register": 1},
    )

    assert isinstance(estimate, FeeImpactEstimate)
    assert estimate.window_days == 30
    assert estimate.window_blocks == 216_000
    assert estimate.window_calls == {
        "set_weights": 600,
        "reveal_weights": 120,
        "register": 30,
    }
    assert estimate.old_call_fee_rao == {
        "set_weights": 2_100,
        "reveal_weights": 1_650,
        "register": 1_000_000,
    }
    assert estimate.new_call_fee_rao == {
        "set_weights": 3_100,
        "reveal_weights": 825,
        "register": 500_000,
    }
    assert estimate.validator_old_rao == 600 * 2_100 + 120 * 1_650
    assert estimate.validator_new_rao == 600 * 3_100 + 120 * 825
    assert estimate.miner_old_rao == 30_000_000
    assert estimate.miner_new_rao == 15_000_000


def test_deltas_and_tao_conversion():
    estimate = estimate_runtime_fee_impact(
        OLD_PARAMS,
        NEW_PARAMS,
        daily_calls={"set_weights": 20, "reveal_weights": 4, "register": 1},
    )

    assert estimate.validator_delta_rao == 501_000
    assert estimate.miner_delta_rao == -15_000_000
    assert estimate.total_delta_rao == -14_499_000
    assert estimate.validator_delta_tao == Decimal("0.000501000")
    assert estimate.miner_delta_tao == Decimal("-0.015000000")
    assert estimate.total_delta_tao == Decimal("-0.014499000")
    assert str(estimate.miner_delta_tao) == "-0.015000000"


def test_percent_change_is_rounded_to_hundredths():
    estimate = estimate_runtime_fee_impact(
        OLD_PARAMS,
        NEW_PARAMS,
        daily_calls={"set_weights": 20, "reveal_weights": 4, "register": 1},
    )

    # 501_000 / 1_458_000 = 34.3621...%
    assert estimate.validator_change_pct == Decimal("34.36")
    assert estimate.miner_change_pct == Decimal("-50.00")
    assert str(estimate.miner_change_pct) == "-50.00"


@pytest.mark.parametrize(
    ("old_fee", "new_fee", "expected"),
    [
        (200, 201, Decimal("0.50")),  # exactly 0.5% stays 0.50
        (20_000, 20_001, Decimal("0.00")),  # 0.005% ties to even (0.00)
        (20_000, 20_003, Decimal("0.02")),  # 0.015% ties to even (0.02)
        (20_000, 19_999, Decimal("0.00")),  # -0.005% ties to even (0.00)
        (20_000, 19_997, Decimal("-0.02")),  # -0.015% ties to even (-0.02)
        (3, 4, Decimal("33.33")),
        (3, 5, Decimal("66.67")),
        (100, 100, Decimal("0.00")),
    ],
)
def test_percent_change_rounds_half_even(old_fee, new_fee, expected):
    estimate = estimate_runtime_fee_impact(
        {"register": _params(old_fee, 0, 0)},
        {"register": _params(new_fee, 0, 0)},
        daily_calls={"register": 1},
    )
    assert estimate.miner_change_pct == expected


def test_unchanged_parameters_have_zero_impact():
    estimate = estimate_runtime_fee_impact(
        OLD_PARAMS,
        OLD_PARAMS,
        daily_calls={name: 3 for name in OLD_PARAMS},
    )
    assert estimate.validator_delta_rao == 0
    assert estimate.miner_delta_rao == 0
    assert estimate.total_delta_tao == Decimal("0.000000000")
    assert estimate.validator_change_pct == Decimal("0.00")


def test_validator_extrinsics_do_not_count_as_miner_spend():
    estimate = estimate_runtime_fee_impact(
        OLD_PARAMS,
        NEW_PARAMS,
        daily_calls={"set_weights": 1, "commit_weights": 1, "reveal_weights": 1},
    )
    assert estimate.miner_old_rao == 0
    assert estimate.miner_new_rao == 0
    assert estimate.miner_change_pct is None
    assert estimate.validator_old_rao == 30 * (2_100 + 1_050 + 1_650)
    assert estimate.validator_new_rao == 30 * (3_100 + 1_050 + 825)


def test_zero_old_spend_reports_no_percentage():
    estimate = estimate_runtime_fee_impact(
        {"register": _params(0, 0, 0)},
        {"register": _params(10, 0, 0)},
        daily_calls={"register": 2},
    )
    assert estimate.miner_old_rao == 0
    assert estimate.miner_new_rao == 600
    assert estimate.miner_change_pct is None


def test_empty_daily_calls_yields_empty_estimate():
    estimate = estimate_runtime_fee_impact({}, {}, daily_calls={})
    assert estimate.window_calls == {}
    assert estimate.old_call_fee_rao == {}
    assert estimate.new_call_fee_rao == {}
    assert estimate.total_delta_rao == 0
    assert estimate.validator_change_pct is None
    assert estimate.miner_change_pct is None


def test_zero_call_extrinsics_need_no_parameters():
    estimate = estimate_runtime_fee_impact(
        {"set_weights": _params(1, 1, 1)},
        {"set_weights": _params(2, 1, 1)},
        daily_calls={"set_weights": 1, "register": 0},
    )
    assert estimate.window_calls == {"set_weights": 30}
    assert estimate.validator_delta_rao == 30


def test_untracked_parameter_entries_are_ignored():
    old = dict(OLD_PARAMS, transfer={"anything": "goes"})
    estimate = estimate_runtime_fee_impact(old, NEW_PARAMS, daily_calls={"register": 1})
    assert estimate.miner_delta_rao == -15_000_000


def test_huge_values_stay_exact_under_low_decimal_precision():
    weight = 10**30
    with localcontext() as ctx:
        ctx.prec = 3
        estimate = estimate_runtime_fee_impact(
            {"set_weights": _params(1, weight, 1)},
            {"set_weights": _params(2, weight, 1)},
            daily_calls={"set_weights": 7_200},
        )
        assert estimate.validator_delta_rao == 216_000
        assert estimate.validator_old_rao == 216_000 * (weight + 1)
        assert estimate.validator_delta_tao == Decimal("0.000216000")
        assert estimate.validator_change_pct == Decimal("0.00")


def test_estimate_is_frozen():
    estimate = estimate_runtime_fee_impact({}, {}, daily_calls={})
    with pytest.raises(FrozenInstanceError):
        estimate.miner_new_rao = 1


def test_inputs_are_not_mutated():
    old = {name: dict(entry) for name, entry in OLD_PARAMS.items()}
    daily = {"set_weights": 2}
    estimate_runtime_fee_impact(old, NEW_PARAMS, daily_calls=daily)
    assert old == OLD_PARAMS
    assert daily == {"set_weights": 2}


def test_daily_calls_is_keyword_only():
    with pytest.raises(TypeError):
        estimate_runtime_fee_impact(OLD_PARAMS, NEW_PARAMS, {"register": 1})


def test_unknown_extrinsic_in_daily_calls_is_rejected():
    with pytest.raises(ValueError, match="set_weight, transfer"):
        estimate_runtime_fee_impact(
            OLD_PARAMS, NEW_PARAMS, daily_calls={"transfer": 1, "set_weight": 1}
        )


@pytest.mark.parametrize("which", ["old_params", "new_params"])
def test_missing_parameters_for_called_extrinsic(which):
    partial = {"set_weights": _params(1, 1, 1)}
    params = {"old_params": OLD_PARAMS, "new_params": NEW_PARAMS, which: partial}
    with pytest.raises(ValueError, match=f"{which} has no parameters for register"):
        estimate_runtime_fee_impact(**params, daily_calls={"register": 1})


@pytest.mark.parametrize("key", ["base_fee_rao", "weight", "fee_per_weight_rao"])
def test_missing_parameter_key(key):
    entry = _params(1, 1, 1)
    del entry[key]
    with pytest.raises(ValueError, match=f"missing {key}"):
        estimate_runtime_fee_impact(
            {"register": entry}, NEW_PARAMS, daily_calls={"register": 1}
        )


@pytest.mark.parametrize("value", [1.5, "10", Decimal("1"), True, None])
def test_non_int_parameter_is_rejected(value):
    with pytest.raises(TypeError, match="weight"):
        estimate_runtime_fee_impact(
            {"register": _params(1, value, 1)}, NEW_PARAMS, daily_calls={"register": 1}
        )


def test_negative_parameter_is_rejected():
    with pytest.raises(ValueError, match="base_fee_rao"):
        estimate_runtime_fee_impact(
            OLD_PARAMS, {"register": _params(-1, 0, 0)}, daily_calls={"register": 1}
        )


@pytest.mark.parametrize("value", [1.0, "3", Decimal("2"), False, None])
def test_non_int_daily_calls_is_rejected(value):
    with pytest.raises(TypeError, match="daily_calls"):
        estimate_runtime_fee_impact(
            OLD_PARAMS, NEW_PARAMS, daily_calls={"set_weights": value}
        )


def test_negative_daily_calls_is_rejected():
    with pytest.raises(ValueError, match="daily_calls"):
        estimate_runtime_fee_impact(
            OLD_PARAMS, NEW_PARAMS, daily_calls={"register": -1}
        )


@pytest.mark.parametrize(
    ("old", "new", "daily", "name"),
    [
        ([], {}, {}, "old_params"),
        ({}, None, {}, "new_params"),
        ({}, {}, [("register", 1)], "daily_calls"),
    ],
)
def test_non_mapping_inputs_are_rejected(old, new, daily, name):
    with pytest.raises(TypeError, match=name):
        estimate_runtime_fee_impact(old, new, daily_calls=daily)


def test_non_mapping_extrinsic_entry_is_rejected():
    with pytest.raises(TypeError, match="set_weights"):
        estimate_runtime_fee_impact(
            {"set_weights": 5}, NEW_PARAMS, daily_calls={"set_weights": 1}
        )


def test_result_is_deterministic():
    daily = {"register": 1, "set_weights": 20, "commit_weights": 4}
    first = estimate_runtime_fee_impact(OLD_PARAMS, NEW_PARAMS, daily_calls=daily)
    second = estimate_runtime_fee_impact(
        OLD_PARAMS, NEW_PARAMS, daily_calls=dict(reversed(list(daily.items())))
    )
    assert first == second
    assert list(first.window_calls) == ["set_weights", "commit_weights", "register"]
