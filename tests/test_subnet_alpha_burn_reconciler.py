from decimal import Decimal

import pytest

from subnet_upgrade_radar.subnet_alpha_burn_reconciler import (
    reconcileAlphaSplits,
    render_markdown,
)


def rec(netuid=1, epoch=1, total=100, owner=18, validator=41, miner=41, gamma=0, recycle=0):
    return {
        "netuid": netuid,
        "epoch": epoch,
        "total_emission": total,
        "owner": owner,
        "validator": validator,
        "miner": miner,
        "gamma": gamma,
        "recycle": recycle,
    }


def test_balanced_with_recycle_and_gamma():
    (r,) = reconcileAlphaSplits([rec(owner=10, validator=30, miner=40, gamma=10, recycle=10)])
    assert r.balanced and r.difference == 0
    assert r.net_allocation == 90 and r.recycle == 10 and r.bucket_total == 100


def test_mismatch_reports_difference():
    (r,) = reconcileAlphaSplits([rec(total=100, owner=10, validator=10, miner=10)])
    assert not r.balanced and r.difference == -70
    (r,) = reconcileAlphaSplits([rec(total=50)])
    assert r.difference == 50


def test_ordering_independent_of_input():
    a = [rec(netuid=2, epoch=1), rec(netuid=1, epoch=2), rec(netuid=1, epoch=1)]
    out = reconcileAlphaSplits(a)
    assert [(r.netuid, r.epoch) for r in out] == [(1, 1), (1, 2), (2, 1)]
    assert out == reconcileAlphaSplits(reversed(a))


def test_accepts_str_and_decimal_amounts():
    (r,) = reconcileAlphaSplits([rec(total="100", owner=Decimal("18"), miner=41.0)])
    assert r.balanced


@pytest.mark.parametrize(
    "bad",
    [
        rec(owner=-1),
        rec(owner=True),
        rec(owner=1.5),
        rec(owner=float("nan")),
        rec(owner="abc"),
        rec(owner=Decimal("NaN")),
        rec(owner=None),
    ],
)
def test_invalid_amounts_rejected(bad):
    with pytest.raises(ValueError):
        reconcileAlphaSplits([bad])


def test_missing_key_duplicate_and_non_mapping():
    bad = rec()
    del bad["gamma"]
    with pytest.raises(ValueError, match="gamma"):
        reconcileAlphaSplits([bad])
    with pytest.raises(ValueError, match="duplicate"):
        reconcileAlphaSplits([rec(), rec()])
    with pytest.raises(ValueError):
        reconcileAlphaSplits([[1, 2]])


def test_empty_and_markdown():
    assert reconcileAlphaSplits([]) == []
    text = render_markdown(reconcileAlphaSplits([rec(), rec(epoch=2, total=5)]))
    assert "Graded: balanced" in text and "Graded: mismatch" in text
    assert text.endswith("\n")
    assert reconcileAlphaSplits([rec()])[0].to_dict()["netuid"] == 1
