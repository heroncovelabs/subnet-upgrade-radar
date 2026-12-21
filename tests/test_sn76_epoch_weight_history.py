import pytest

from subnet_upgrade_radar.sn76_epoch_weight_history import (
    ZeroDrop,
    analyze_epoch_weight_history,
)


def snap(epoch, weights, stakes=None):
    d = {"epoch": epoch, "weights": weights}
    if stakes is not None:
        d["stakes"] = stakes
    return d


def test_empty_and_single_epoch():
    r = analyze_epoch_weight_history([])
    assert r.drifts == () and r.zero_drops == () and r.holdouts == ()
    r = analyze_epoch_weight_history([snap(1, {0: 1})])
    assert r.drifts == () and len(r.holdouts) == 1


def test_drift_normalizes_and_signs():
    r = analyze_epoch_weight_history([snap(1, {0: 1, 1: 1}), snap(2, {0: 3, 1: 1})])
    by = {d.uid: d for d in r.drifts}
    assert by[0].drift == 0.25 and by[1].drift == -0.25
    assert r.total_drift == {0: 0.25, 1: 0.25}


def test_zero_drop_detected_and_missing_uid_counts():
    r = analyze_epoch_weight_history(
        [snap(1, {0: 1, 1: 1, 2: 2}), snap(2, {0: 1, 1: 0, 3: 1})]
    )
    assert r.zero_drops == (ZeroDrop(1, 2, 0.25), ZeroDrop(2, 2, 0.5))


def test_min_drop_weight_filters():
    r = analyze_epoch_weight_history(
        [snap(1, {0: 99, 1: 1}), snap(2, {0: 1})], min_drop_weight=0.05
    )
    assert r.zero_drops == ()


def test_no_drop_when_already_zero():
    r = analyze_epoch_weight_history([snap(1, {0: 1, 1: 0}), snap(2, {0: 1, 1: 0})])
    assert r.zero_drops == ()


def test_holdout_stake_percentage():
    stakes = {0: 50, 1: 25, 2: 25}
    r = analyze_epoch_weight_history(
        [snap(1, {0: 1, 1: 1}, stakes), snap(2, {0: 1}, stakes)]
    )
    assert r.holdouts[0].holdout_uids == (2,)
    assert r.holdouts[0].holdout_stake_pct == 25.0
    assert r.holdouts[1].holdout_uids == (1, 2)
    assert r.holdouts[1].holdout_stake_pct == 50.0


def test_no_stakes_gives_zero_holdout():
    r = analyze_epoch_weight_history([snap(1, {0: 1})])
    assert r.holdouts[0].holdout_stake_pct == 0.0


def test_sorted_by_epoch_and_deterministic():
    a = [snap(2, {0: 1}), snap(1, {0: 1, 1: 1})]
    r = analyze_epoch_weight_history(a)
    assert [h.epoch for h in r.holdouts] == [1, 2]
    assert r == analyze_epoch_weight_history(list(reversed(a)))


def test_all_zero_vector_is_safe():
    r = analyze_epoch_weight_history([snap(1, {0: 1}), snap(2, {0: 0})])
    assert r.zero_drops == (ZeroDrop(0, 2, 1.0),)


@pytest.mark.parametrize(
    "bad, exc",
    [
        ("abc", TypeError),
        ([1], TypeError),
        ([{"epoch": 1}], ValueError),
        ([snap(1, {0: 1}), snap(1, {0: 1})], ValueError),
        ([snap("1", {0: 1})], TypeError),
        ([snap(1, {0: -1})], ValueError),
        ([snap(1, {0: float("nan")})], ValueError),
        ([snap(1, {0: True})], TypeError),
        ([snap(1, {-1: 1})], ValueError),
        ([snap(1, {"a": 1})], TypeError),
        ([snap(1, [1])], TypeError),
        ([snap(1, {0: 1}, {0: -5})], ValueError),
    ],
)
def test_malformed_input(bad, exc):
    with pytest.raises(exc):
        analyze_epoch_weight_history(bad)
