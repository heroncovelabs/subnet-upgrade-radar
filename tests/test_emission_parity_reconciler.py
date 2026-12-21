from fractions import Fraction

import pytest

from subnet_upgrade_radar.emission_parity_reconciler import (
    EpochObservation as O,
    reconcile,
)

POOL = 1_000_000


def test_exact_parity_ok():
    r = reconcile("0.41", [O(1, POOL, 410_000), O(2, POOL, 410_000)])
    assert r.ok and not r.scaling_mismatch and r.flagged_epochs == ()


def test_within_tolerance():
    r = reconcile(Fraction(1, 2), [O(1, POOL, 504_000)])
    assert r.epochs[0].status == "ok"


def test_constant_scaling_flagged():
    r = reconcile("0.5", [O(2, POOL, 250_000), O(1, POOL, 250_000)])
    assert [e.epoch for e in r.epochs] == [1, 2]
    assert r.flagged_epochs == (1, 2)
    assert r.scaling_mismatch and r.scale_factor == Fraction(1, 2)
    assert r.epochs[0].status == "underpaid"


def test_overpaid_single_epoch_not_scaling():
    r = reconcile("0.5", [O(1, POOL, 1_000_000), O(2, POOL, 500_000)])
    assert r.epochs[0].status == "overpaid"
    assert r.flagged_epochs == (1,) and not r.scaling_mismatch


def test_noisy_mismatch_not_scaling():
    r = reconcile("0.5", [O(1, POOL, 100_000), O(2, POOL, 900_000)])
    assert r.flagged_epochs == (1, 2) and not r.scaling_mismatch


def test_zero_expected():
    r = reconcile(0, [O(1, POOL, 0), O(2, POOL, 5)])
    assert [e.status for e in r.epochs] == ["ok", "no_expected"]


def test_empty_observations():
    assert reconcile(1, []).ok


@pytest.mark.parametrize("share", ["1.5", -1, "-0.1"])
def test_bad_share_range(share):
    with pytest.raises(ValueError):
        reconcile(share, [])


def test_bad_types_and_values():
    with pytest.raises(TypeError):
        reconcile(0.5, [])
    with pytest.raises(TypeError):
        reconcile(True, [])
    with pytest.raises(ValueError):
        reconcile("abc", [])
    with pytest.raises(ValueError):
        reconcile("0.5", [], tolerance=-1)
    with pytest.raises(TypeError):
        reconcile("0.5", "xx")
    with pytest.raises(TypeError):
        reconcile("0.5", [(1, 2, 3)])
    with pytest.raises(TypeError):
        reconcile("0.5", [O(1, 1.5, 1)])
    with pytest.raises(ValueError):
        reconcile("0.5", [O(1, -1, 1)])
    with pytest.raises(ValueError):
        reconcile("0.5", [O(1, 1, 1), O(1, 1, 1)])


def test_deterministic():
    obs = [O(3, POOL, 1), O(1, POOL, 2)]
    assert reconcile("0.5", obs) == reconcile("0.5", obs)
