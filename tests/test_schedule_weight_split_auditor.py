from decimal import Decimal

import pytest

from subnet_upgrade_radar.schedule_weight_split_auditor import (
    FINDING_DRIFT,
    FINDING_NEGATIVE,
    FINDING_SUM,
    WeightSplit,
    audit_epoch,
    audit_schedule,
)

TARGETS = {"owner": "0.18", "validator": "0.41", "miner": "0.41", "gamma": "0", "recycle": "0"}


def split(**kw):
    base = dict(TARGETS)
    base.update(kw)
    return base


def kinds(a):
    return [(f.kind, f.component) for f in a.findings]


def test_clean_epoch():
    a = audit_epoch(1, split(), TARGETS)
    assert a.ok and a.total == Decimal("1.000000")


def test_sum_mismatch():
    a = audit_epoch(2, split(miner="0.42"), TARGETS, drift_tolerance="0.05")
    assert kinds(a) == [(FINDING_SUM, None)]
    assert a.findings[0].deviation == Decimal("0.010000")


def test_sum_tolerance_inclusive():
    a = audit_epoch(2, split(miner="0.410001"), TARGETS, sum_tolerance="0.000001")
    assert a.ok


def test_drift_flagged_per_component():
    a = audit_epoch(3, split(owner="0.20", miner="0.39"), TARGETS)
    assert kinds(a) == [(FINDING_DRIFT, "owner"), (FINDING_DRIFT, "miner")]
    assert a.findings[0].deviation == Decimal("0.020000")
    assert a.findings[1].deviation == Decimal("-0.020000")


def test_drift_equal_to_tolerance_passes():
    assert audit_epoch(3, split(owner="0.19", miner="0.40"), TARGETS).ok


def test_negative_share():
    a = audit_epoch(4, split(gamma="-0.1", miner="0.51"), TARGETS, drift_tolerance=1)
    assert kinds(a) == [(FINDING_NEGATIVE, "gamma")]


def test_gamma_and_recycle_drift():
    a = audit_epoch(5, split(gamma="0.05", recycle="0.05", miner="0.31"), TARGETS)
    assert kinds(a) == [(FINDING_DRIFT, "miner"), (FINDING_DRIFT, "gamma"), (FINDING_DRIFT, "recycle")]


def test_custom_total():
    s = {"owner": 18, "validator": 41, "miner": 41, "gamma": 0, "recycle": 0}
    assert audit_epoch(1, s, s, total=100).ok
    assert kinds(audit_epoch(1, s, s)) == [(FINDING_SUM, None)]


def test_schedule_sorted_and_flags():
    sched = [(3, split(owner="0.30", miner="0.29")), {"epoch": 1, **split()}, (2, split())]
    r = audit_schedule(sched, TARGETS)
    assert [e.epoch for e in r.epochs] == [1, 2, 3]
    assert not r.ok and r.flagged_epochs == (3,)
    assert r.to_dict()["epochs"][2]["findings"][0]["kind"] == FINDING_DRIFT


def test_deterministic():
    sched = [(1, split(owner="0.2"))]
    assert audit_schedule(sched, TARGETS) == audit_schedule(sched, TARGETS)


def test_empty_schedule_ok():
    assert audit_schedule([], TARGETS).ok


@pytest.mark.parametrize("bad", [0.5, True, None, "abc", float("nan"), Decimal("NaN")])
def test_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        audit_epoch(1, split(owner=bad), TARGETS)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        audit_epoch(1, {"owner": 1}, TARGETS)
    with pytest.raises(ValueError):
        audit_epoch(-1, split(), TARGETS)
    with pytest.raises(ValueError):
        audit_epoch(1, split(), TARGETS, drift_tolerance="-1")
    with pytest.raises(ValueError):
        audit_schedule([(1, split()), (1, split())], TARGETS)
    with pytest.raises(ValueError):
        audit_schedule([{"owner": 1}], TARGETS)
    with pytest.raises(ValueError):
        audit_schedule([5], TARGETS)


def test_weight_split_coerce_roundtrip():
    w = WeightSplit.coerce(split())
    assert WeightSplit.coerce(w) is w
