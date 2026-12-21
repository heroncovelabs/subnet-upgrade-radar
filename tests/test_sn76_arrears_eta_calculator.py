from decimal import Decimal, localcontext

import pytest

from subnet_upgrade_radar.sn76_arrears_eta_calculator import (
    DEFAULT_BLOCK_SECONDS,
    DEFAULT_TEMPO_BLOCKS,
    ArrearsEta,
    estimate_arrears_eta,
)


def test_exact_division_catches_up_in_whole_epochs():
    eta = estimate_arrears_eta(100, 10)
    assert eta == ArrearsEta(
        owed_alpha=Decimal("100"),
        pool_rate=Decimal("10"),
        net_accrual=Decimal("0"),
        net_paydown=Decimal("10"),
        status="catching_up",
        epochs=10,
        hours=Decimal("12.0000"),
    )


def test_partial_final_epoch_rounds_up():
    eta = estimate_arrears_eta("100.5", "10")
    assert eta.epochs == 11
    assert eta.hours == Decimal("13.2000")


def test_positive_net_accrual_slows_catch_up():
    eta = estimate_arrears_eta(Decimal("90"), Decimal("12.5"), Decimal("2.5"))
    assert eta.net_paydown == Decimal("10")
    assert eta.epochs == 9
    assert eta.status == "catching_up"


def test_negative_net_accrual_speeds_catch_up():
    eta = estimate_arrears_eta(90, 5, -10)
    assert eta.net_paydown == Decimal("15")
    assert eta.epochs == 6


def test_zero_pool_rate_with_negative_accrual_still_catches_up():
    eta = estimate_arrears_eta(10, 0, "-2.5")
    assert eta.epochs == 4
    assert eta.status == "catching_up"


def test_settled_when_nothing_owed_even_if_stalled():
    eta = estimate_arrears_eta(0, 1, 5)
    assert eta.status == "settled"
    assert eta.epochs == 0
    assert eta.hours == Decimal("0.0000")


@pytest.mark.parametrize("pool_rate, net_accrual", [(10, 10), (5, 7), (0, 0)])
def test_stalled_when_accrual_matches_or_exceeds_pool_rate(pool_rate, net_accrual):
    eta = estimate_arrears_eta(50, pool_rate, net_accrual)
    assert eta.status == "stalled"
    assert eta.epochs is None
    assert eta.hours is None


def test_custom_tempo_and_block_time():
    eta = estimate_arrears_eta(3, 1, tempo_blocks=100, block_seconds=7)
    # 3 epochs * 100 blocks * 7 s = 2100 s = 0.58333... h
    assert eta.hours == Decimal("0.5833")


def test_defaults_match_mainnet_tempo():
    assert DEFAULT_TEMPO_BLOCKS == 360
    assert DEFAULT_BLOCK_SECONDS == 12
    assert estimate_arrears_eta(1, 1).hours == Decimal("1.2000")


def test_tiny_paydown_is_exact():
    eta = estimate_arrears_eta("1", "0.000000001")
    assert eta.epochs == 1_000_000_000


def test_result_ignores_caller_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 2
        eta = estimate_arrears_eta("123.456", "0.789")
    assert eta.epochs == 157
    assert eta.owed_alpha == Decimal("123.456")
    assert eta.hours == Decimal("188.4000")


def test_deterministic_repeat_calls():
    assert estimate_arrears_eta("77.7", "3.3", "1.1") == estimate_arrears_eta("77.7", "3.3", "1.1")


def test_whitespace_around_decimal_string_is_accepted():
    assert estimate_arrears_eta(" 20 ", "5").epochs == 4


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"owed_alpha": 1.5, "pool_rate": 1}, TypeError),
        ({"owed_alpha": True, "pool_rate": 1}, TypeError),
        ({"owed_alpha": None, "pool_rate": 1}, TypeError),
        ({"owed_alpha": 1, "pool_rate": [1]}, TypeError),
        ({"owed_alpha": 1, "pool_rate": 1, "net_accrual": 0.5}, TypeError),
        ({"owed_alpha": "abc", "pool_rate": 1}, ValueError),
        ({"owed_alpha": "", "pool_rate": 1}, ValueError),
        ({"owed_alpha": "NaN", "pool_rate": 1}, ValueError),
        ({"owed_alpha": Decimal("Infinity"), "pool_rate": 1}, ValueError),
        ({"owed_alpha": 1, "pool_rate": 1, "net_accrual": "-inf"}, ValueError),
        ({"owed_alpha": -1, "pool_rate": 1}, ValueError),
        ({"owed_alpha": 1, "pool_rate": "-0.1"}, ValueError),
        ({"owed_alpha": 1, "pool_rate": 1, "tempo_blocks": 0}, ValueError),
        ({"owed_alpha": 1, "pool_rate": 1, "block_seconds": -12}, ValueError),
        ({"owed_alpha": 1, "pool_rate": 1, "tempo_blocks": 360.0}, TypeError),
        ({"owed_alpha": 1, "pool_rate": 1, "block_seconds": True}, TypeError),
    ],
)
def test_invalid_inputs_are_rejected(kwargs, error):
    with pytest.raises(error):
        estimate_arrears_eta(**kwargs)


def test_result_is_immutable():
    eta = estimate_arrears_eta(1, 1)
    with pytest.raises(AttributeError):
        eta.epochs = 5  # type: ignore[misc]
