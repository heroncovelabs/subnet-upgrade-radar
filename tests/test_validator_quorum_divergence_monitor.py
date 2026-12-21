import math

import pytest

from subnet_upgrade_radar.validator_quorum_divergence_monitor import (
    CRITICAL,
    OK,
    WARN,
    cosine_similarity,
    evaluate_quorum_divergence,
)


def v(vid, stake, weights):
    return {"id": vid, "stake": stake, "weights": weights}


def test_cosine_basic():
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 1], [2, 2]) == 1.0
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    assert cosine_similarity([1e300, 1e300], [1e300, 0]) == pytest.approx(0.707107)


def test_cosine_invalid():
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])
    with pytest.raises(ValueError):
        cosine_similarity([], [])
    with pytest.raises(ValueError):
        cosine_similarity([-1], [1])
    with pytest.raises(ValueError):
        cosine_similarity([math.nan], [1])
    with pytest.raises(TypeError):
        cosine_similarity("ab", [1])
    with pytest.raises(TypeError):
        cosine_similarity([True], [1])


def test_all_aligned_ok():
    r = evaluate_quorum_divergence([v("a", 50, [1, 2]), v("b", 50, [2, 4])])
    assert r.level == OK
    assert r.holdout_ids == ()
    assert r.holdout_stake_pct == 0.0
    assert "The Ormas team" in r.message


def test_small_holdout_ok_medium_warn_large_critical():
    base = [v("a", 45, [1, 0]), v("b", 45, [1, 0])]
    r = evaluate_quorum_divergence(base + [v("h", 5, [0, 1])])
    assert r.level == OK and r.holdout_ids == ("h",)
    r = evaluate_quorum_divergence([v("a", 45, [1, 0]), v("b", 35, [1, 0]), v("h", 20, [0, 1])])
    assert r.level == WARN and r.holdout_stake_pct == 20.0
    r = evaluate_quorum_divergence([v("a", 40, [1, 0]), v("b", 20, [1, 0]), v("h", 40, [0, 1])],
                                   similarity_threshold=0.99)
    assert r.level == CRITICAL
    assert "h" in r.holdout_ids


def test_zero_vector_is_holdout():
    r = evaluate_quorum_divergence([v("a", 70, [1, 1]), v("z", 30, [0, 0])])
    z = [x for x in r.validators if x.validator_id == "z"][0]
    assert z.similarity == 0.0 and z.holdout
    assert r.level == WARN


def test_zero_stake_holdout_is_ok():
    r = evaluate_quorum_divergence([v("a", 10, [1, 0]), v("h", 0, [0, 1])], warn_stake_pct=0)
    assert r.holdout_ids == ("h",)
    assert r.level == OK or r.holdout_stake_pct == 0.0


def test_deterministic_order_and_dict():
    a = evaluate_quorum_divergence([v("b", 1, [1, 0]), v("a", 1, [1, 0])])
    b = evaluate_quorum_divergence([v("a", 1, [1, 0]), v("b", 1, [1, 0])])
    assert a == b
    assert [x.validator_id for x in a.validators] == ["a", "b"]
    assert a.to_dict()["level"] == OK


@pytest.mark.parametrize(
    "validators, exc",
    [
        ([], ValueError),
        ([v("a", 0, [1])], ValueError),
        ([v("a", 1, [1]), v("a", 1, [1])], ValueError),
        ([v(" ", 1, [1])], ValueError),
        ([v("a", 1, [1]), v("b", 1, [1, 2])], ValueError),
        ([v("a", -1, [1])], ValueError),
        ([v("a", math.inf, [1])], ValueError),
        ([v("a", "1", [1])], TypeError),
        ([v("a", 1, [])], ValueError),
        (["a"], TypeError),
        ("abc", TypeError),
    ],
)
def test_invalid_inputs(validators, exc):
    with pytest.raises(exc):
        evaluate_quorum_divergence(validators)


def test_invalid_parameters():
    ok = [v("a", 1, [1])]
    with pytest.raises(ValueError):
        evaluate_quorum_divergence(ok, similarity_threshold=1.5)
    with pytest.raises(ValueError):
        evaluate_quorum_divergence(ok, warn_stake_pct=50, critical_stake_pct=10)
    with pytest.raises(ValueError):
        evaluate_quorum_divergence(ok, critical_stake_pct=101)
