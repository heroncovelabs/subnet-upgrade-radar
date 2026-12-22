import pytest

from subnet_upgrade_radar.commit_reveal_weight_lag_diagnostic import (
    LagFinding,
    WeightTick,
    diagnose_lag,
)


def _tick(lag, *, netuid=1, epoch=0, commit=100, tempo=360):
    return WeightTick(
        netuid=netuid,
        epoch=epoch,
        commit_block=commit,
        reveal_block=commit + lag,
        tempo=tempo,
    )


def test_lag_math():
    [finding] = diagnose_lag([_tick(120, netuid=7, epoch=3, tempo=360)])
    assert finding == LagFinding(
        netuid=7, epoch=3, lag_blocks=120, lag_epochs=0.33, status="warn"
    )


def test_lag_epochs_rounds_to_two_decimals():
    [finding] = diagnose_lag([_tick(2, tempo=3)])
    assert finding.lag_epochs == 0.67


def test_empty_input_returns_empty_list():
    assert diagnose_lag([]) == []


@pytest.mark.parametrize(
    "lag, expected",
    [
        (0, "ok"),
        (1, "ok"),
        (2, "warn"),
        (20, "warn"),
        (21, "stale"),
    ],
)
def test_status_boundaries(lag, expected):
    [finding] = diagnose_lag([_tick(lag, tempo=10)])
    assert finding.status == expected


def test_tempo_one_boundaries():
    ticks = [_tick(lag, tempo=1, epoch=lag) for lag in (1, 2, 3)]
    statuses = [f.status for f in diagnose_lag(ticks)]
    assert statuses == ["stale", "warn", "ok"]


def test_ordering_by_lag_desc_then_netuid_then_epoch():
    ticks = [
        _tick(5, netuid=2, epoch=1),
        _tick(5, netuid=1, epoch=2),
        _tick(9, netuid=3, epoch=0),
        _tick(5, netuid=1, epoch=1),
        _tick(0, netuid=0, epoch=0),
    ]
    order = [(f.lag_blocks, f.netuid, f.epoch) for f in diagnose_lag(ticks)]
    assert order == [(9, 3, 0), (5, 1, 1), (5, 1, 2), (5, 2, 1), (0, 0, 0)]


def test_accepts_any_iterable():
    findings = diagnose_lag(_tick(lag, epoch=lag) for lag in (1, 3))
    assert [f.lag_blocks for f in findings] == [3, 1]


@pytest.mark.parametrize(
    "tick",
    [
        WeightTick(netuid=1, epoch=0, commit_block=-1, reveal_block=5, tempo=10),
        WeightTick(netuid=1, epoch=0, commit_block=0, reveal_block=-1, tempo=10),
        WeightTick(netuid=1, epoch=0, commit_block=0, reveal_block=5, tempo=0),
        WeightTick(netuid=1, epoch=0, commit_block=0, reveal_block=5, tempo=-3),
        WeightTick(netuid=1, epoch=0, commit_block=10, reveal_block=9, tempo=10),
    ],
    ids=[
        "negative-commit",
        "negative-reveal",
        "zero-tempo",
        "negative-tempo",
        "reveal-before-commit",
    ],
)
def test_rejects_invalid_ticks(tick):
    with pytest.raises(ValueError):
        diagnose_lag([_tick(1), tick])
