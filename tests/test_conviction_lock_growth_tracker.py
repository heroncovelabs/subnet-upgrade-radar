import pytest

from subnet_upgrade_radar.conviction_lock_growth_tracker import (
    trackConvictionLockGrowth,
)


def ob(netuid, block, mass, emission=100, share=0.1):
    return {"netuid": netuid, "block": block, "lock_mass": mass,
            "emission": emission, "owner_share": share}


def test_ok_growth():
    rep = trackConvictionLockGrowth([ob(1, 1, 0), ob(1, 2, 10), ob(1, 3, 25)])
    assert [r.status for r in rep.records] == ["ok", "ok"]
    assert rep.monotonic and rep.compliant
    assert rep.records[0].expected_growth == 10


def test_decrease_detected():
    rep = trackConvictionLockGrowth([ob(1, 1, 10), ob(1, 2, 5)])
    assert rep.records[0].status == "decrease"
    assert not rep.monotonic and not rep.compliant
    assert rep.counts == {"ok": 0, "shortfall": 0, "decrease": 1}


def test_shortfall_and_tolerance():
    data = [ob(1, 1, 0), ob(1, 2, 9)]
    assert trackConvictionLockGrowth(data).records[0].status == "shortfall"
    rep = trackConvictionLockGrowth(data, tolerance=0.1)
    assert rep.records[0].status == "ok"
    assert rep.monotonic


def test_unordered_and_interleaved_sorted_output():
    rep = trackConvictionLockGrowth(
        [ob(2, 2, 10), ob(1, 2, 10), ob(2, 1, 0), ob(1, 1, 0)]
    )
    assert [(r.netuid, r.block) for r in rep.records] == [(1, 2), (2, 2)]
    assert rep.records[0].previous_block == 1


def test_single_observation_has_no_records():
    rep = trackConvictionLockGrowth([ob(1, 1, 5)])
    assert rep.records == () and rep.compliant


def test_deterministic():
    data = [ob(1, 1, 0), ob(1, 2, 3)]
    assert trackConvictionLockGrowth(data) == trackConvictionLockGrowth(data)


@pytest.mark.parametrize(
    "bad",
    [
        {**ob(1, 1, 0), "lock_mass": -1},
        {**ob(1, 1, 0), "lock_mass": float("nan")},
        {**ob(1, 1, 0), "lock_mass": True},
        {**ob(1, 1, 0), "owner_share": 1.5},
        {**ob(1, 1, 0), "block": -1},
        {**ob(-1, 1, 0)},
        {"netuid": 1},
        "nope",
    ],
)
def test_invalid_observation(bad):
    with pytest.raises(ValueError):
        trackConvictionLockGrowth([bad])


def test_duplicate_block_and_bad_tolerance():
    with pytest.raises(ValueError):
        trackConvictionLockGrowth([ob(1, 1, 0), ob(1, 1, 1)])
    with pytest.raises(ValueError):
        trackConvictionLockGrowth([], tolerance=2)
