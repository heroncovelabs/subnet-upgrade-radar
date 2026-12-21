from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from subnet_upgrade_radar.epoch_arrears_drain_forecaster import (
    DEFAULT_BLOCKS_PER_EPOCH,
    DEFAULT_BLOCK_TIME_S,
    STATUS_DRAINING,
    STATUS_GROWING,
    STATUS_SETTLED,
    STATUS_STALLED,
    DrainForecast,
    MinerArrears,
    forecast_arrears_drain,
    forecast_uid_drain,
)

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_defaults_match_subnet_tempo():
    assert DEFAULT_BLOCKS_PER_EPOCH == 360
    assert DEFAULT_BLOCK_TIME_S == 12


def test_draining_uid_exact_division():
    miner = MinerArrears(uid=7, owed_alpha=100, pool_alpha_per_epoch=30, accrual_alpha_per_epoch=10)
    forecast = forecast_uid_drain(miner, current_block=1_000, now_utc=NOW)
    assert forecast == DrainForecast(
        uid=7,
        status=STATUS_DRAINING,
        owed_alpha=Decimal(100),
        net_drain_per_epoch=Decimal(20),
        epochs_to_zero=5,
        eta_blocks=1_800,
        eta_block=2_800,
        eta_seconds=21_600,
        eta_utc="2026-01-01T06:00:00+00:00",
    )
    assert forecast.drains


def test_partial_epoch_rounds_up():
    miner = MinerArrears(uid=1, owed_alpha="10.5", pool_alpha_per_epoch="2.5")
    forecast = forecast_uid_drain(miner, current_block=0, blocks_per_epoch=100, block_time_s=6)
    assert forecast.epochs_to_zero == 5
    assert forecast.eta_blocks == 500
    assert forecast.eta_block == 500
    assert forecast.eta_seconds == 3_000
    assert forecast.eta_utc is None


def test_tiny_net_drain_uses_exact_arithmetic():
    miner = MinerArrears(
        uid=2,
        owed_alpha="1",
        pool_alpha_per_epoch="0.3000000000000000000000000000001",
        accrual_alpha_per_epoch="0.3",
    )
    forecast = forecast_uid_drain(miner, current_block=0, blocks_per_epoch=1)
    assert forecast.status == STATUS_DRAINING
    assert forecast.epochs_to_zero == 10**31


def test_settled_uid_has_zero_eta():
    miner = MinerArrears(uid=3, owed_alpha=0, pool_alpha_per_epoch=0, accrual_alpha_per_epoch=5)
    forecast = forecast_uid_drain(miner, current_block=42, now_utc=NOW)
    assert forecast.status == STATUS_SETTLED
    assert forecast.epochs_to_zero == 0
    assert forecast.eta_blocks == 0
    assert forecast.eta_block == 42
    assert forecast.eta_seconds == 0
    assert forecast.eta_utc == NOW.isoformat()
    assert forecast.net_drain_per_epoch == Decimal(-5)


def test_stalled_uid_never_drains():
    miner = MinerArrears(uid=4, owed_alpha=50, pool_alpha_per_epoch=5, accrual_alpha_per_epoch=5)
    forecast = forecast_uid_drain(miner, current_block=10, now_utc=NOW)
    assert forecast.status == STATUS_STALLED
    assert forecast.net_drain_per_epoch == Decimal(0)
    assert not forecast.drains
    assert (forecast.epochs_to_zero, forecast.eta_blocks, forecast.eta_block) == (None, None, None)
    assert (forecast.eta_seconds, forecast.eta_utc) == (None, None)


def test_growing_uid_never_drains():
    miner = MinerArrears(uid=5, owed_alpha=50, pool_alpha_per_epoch=1, accrual_alpha_per_epoch=4)
    forecast = forecast_uid_drain(miner, current_block=10)
    assert forecast.status == STATUS_GROWING
    assert forecast.net_drain_per_epoch == Decimal(-3)
    assert forecast.epochs_to_zero is None
    assert forecast.eta_block is None


def test_eta_utc_is_normalized_to_utc():
    offset = timezone(timedelta(hours=2))
    local_now = datetime(2026, 1, 1, 2, 0, tzinfo=offset)
    miner = MinerArrears(uid=0, owed_alpha=1, pool_alpha_per_epoch=1)
    forecast = forecast_uid_drain(miner, current_block=0, blocks_per_epoch=10, now_utc=local_now)
    assert forecast.eta_utc == "2026-01-01T00:02:00+00:00"


def test_batch_forecast_sorted_by_uid_and_accepts_mappings():
    miners = [
        {"uid": 9, "owed_alpha": "12", "pool_alpha_per_epoch": "4", "accrual_alpha_per_epoch": "1"},
        MinerArrears(uid=2, owed_alpha=0, pool_alpha_per_epoch=1),
        {"uid": 5, "owed_alpha": 8, "pool_alpha_per_epoch": 1, "accrual_alpha_per_epoch": 2},
    ]
    snapshot = [dict(m) if isinstance(m, dict) else m for m in miners]
    forecasts = forecast_arrears_drain(miners, current_block=100, blocks_per_epoch=10)
    assert [f.uid for f in forecasts] == [2, 5, 9]
    assert [f.status for f in forecasts] == [STATUS_SETTLED, STATUS_GROWING, STATUS_DRAINING]
    assert forecasts[2].epochs_to_zero == 4
    assert forecasts[2].eta_block == 140
    assert miners == snapshot


def test_batch_forecast_is_deterministic():
    miners = [
        MinerArrears(uid=u, owed_alpha=u * 3, pool_alpha_per_epoch=2, accrual_alpha_per_epoch=1)
        for u in (4, 1, 3)
    ]
    first = forecast_arrears_drain(miners, current_block=5, now_utc=NOW)
    second = forecast_arrears_drain(list(reversed(miners)), current_block=5, now_utc=NOW)
    assert first == second


def test_batch_forecast_empty_input():
    assert forecast_arrears_drain([], current_block=0) == []


def test_mapping_accrual_defaults_to_zero():
    forecasts = forecast_arrears_drain(
        [{"uid": 1, "owed_alpha": 3, "pool_alpha_per_epoch": 1}], current_block=0
    )
    assert forecasts[0].epochs_to_zero == 3


def test_duplicate_uid_rejected():
    miners = [
        MinerArrears(uid=1, owed_alpha=1, pool_alpha_per_epoch=1),
        {"uid": 1, "owed_alpha": 2, "pool_alpha_per_epoch": 1},
    ]
    with pytest.raises(ValueError, match="duplicate uid 1"):
        forecast_arrears_drain(miners, current_block=0)


@pytest.mark.parametrize(
    ("item", "error", "match"),
    [
        ({"uid": 1, "owed_alpha": 1}, ValueError, "missing key"),
        ({"uid": 1, "owed_alpha": 1, "pool_alpha_per_epoch": 1, "extra": 0}, ValueError, "unknown key"),
        ((1, 1, 1), TypeError, "MinerArrears or mapping"),
    ],
)
def test_malformed_items_rejected(item, error, match):
    with pytest.raises(error, match=match):
        forecast_arrears_drain([item], current_block=0)


@pytest.mark.parametrize("miners", ["public repo", {"uid": 1}, 5, None])
def test_non_iterable_miners_rejected(miners):
    with pytest.raises(TypeError, match="miners must be an iterable"):
        forecast_arrears_drain(miners, current_block=0)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (1.5, TypeError),
        (True, TypeError),
        (None, TypeError),
        ("abc", ValueError),
        ("NaN", ValueError),
        (Decimal("Infinity"), ValueError),
        (-1, ValueError),
        (Decimal("-0.1"), ValueError),
    ],
)
def test_invalid_alpha_amounts_rejected(value, error):
    with pytest.raises(error):
        MinerArrears(uid=0, owed_alpha=value, pool_alpha_per_epoch=1)
    with pytest.raises(error):
        MinerArrears(uid=0, owed_alpha=1, pool_alpha_per_epoch=value)
    with pytest.raises(error):
        MinerArrears(uid=0, owed_alpha=1, pool_alpha_per_epoch=1, accrual_alpha_per_epoch=value)


@pytest.mark.parametrize(("uid", "error"), [(-1, ValueError), (True, TypeError), ("1", TypeError)])
def test_invalid_uid_rejected(uid, error):
    with pytest.raises(error):
        MinerArrears(uid=uid, owed_alpha=1, pool_alpha_per_epoch=1)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"current_block": -1}, ValueError),
        ({"current_block": 1.0}, TypeError),
        ({"current_block": 0, "blocks_per_epoch": 0}, ValueError),
        ({"current_block": 0, "blocks_per_epoch": False}, TypeError),
        ({"current_block": 0, "block_time_s": 0}, ValueError),
        ({"current_block": 0, "block_time_s": 12.0}, TypeError),
        ({"current_block": 0, "now_utc": datetime(2026, 1, 1)}, ValueError),
        ({"current_block": 0, "now_utc": "2026-01-01"}, TypeError),
    ],
)
def test_invalid_options_rejected(options, error):
    miner = MinerArrears(uid=0, owed_alpha=1, pool_alpha_per_epoch=1)
    with pytest.raises(error):
        forecast_uid_drain(miner, **options)
    with pytest.raises(error):
        forecast_arrears_drain([miner], **options)


def test_forecast_uid_drain_requires_record():
    with pytest.raises(TypeError, match="MinerArrears"):
        forecast_uid_drain({"uid": 0}, current_block=0)


def test_miner_arrears_is_immutable_and_coerced():
    miner = MinerArrears(uid=1, owed_alpha="2.50", pool_alpha_per_epoch=1)
    assert miner.owed_alpha == Decimal("2.5")
    assert miner.accrual_alpha_per_epoch == Decimal(0)
    with pytest.raises(AttributeError):
        miner.owed_alpha = Decimal(0)
