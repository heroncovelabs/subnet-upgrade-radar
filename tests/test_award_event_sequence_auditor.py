import pytest

from subnet_upgrade_radar.award_event_sequence_auditor import (
    BAD_START,
    DUPLICATE,
    GAP,
    REGRESSION,
    audit_award_events,
    audit_versions,
    render_report,
)


def ev(bid, v):
    return {"bid_id": bid, "award_version": v}


def test_clean_sequence_ok():
    r = audit_versions("b1", [1, 2, 3])
    assert r.ok and r.versions == (1, 2, 3)


def test_empty_versions_ok():
    assert audit_versions("b1", []).ok


def test_bad_start():
    r = audit_versions("b1", [2, 3])
    assert [i.kind for i in r.issues] == [BAD_START]
    assert r.issues[0].expected == 1


def test_gap():
    r = audit_versions("b1", [1, 2, 5])
    assert len(r.issues) == 1
    i = r.issues[0]
    assert (i.kind, i.index, i.version, i.expected) == (GAP, 2, 5, 3)
    assert i.detail == "missing version 3..4 before 5"


def test_single_missing_detail():
    assert audit_versions("b", [1, 3]).issues[0].detail == "missing version 2 before 3"


def test_duplicate():
    r = audit_versions("b1", [1, 2, 2, 3])
    assert [i.kind for i in r.issues] == [DUPLICATE]


def test_regression():
    r = audit_versions("b1", [1, 2, 3, 1])
    assert [i.kind for i in r.issues] == [REGRESSION]


@pytest.mark.parametrize("bad", [0, -1, "1", 1.0, True, None])
def test_invalid_versions(bad):
    with pytest.raises(ValueError):
        audit_versions("b", [bad])


def test_grouping_and_sorting():
    events = [ev("b2", 1), ev("a1", 1), ev("b2", 2), ev("a1", 3)]
    rep = audit_award_events(events)
    assert [b.bid_id for b in rep.bids] == ["a1", "b2"]
    assert not rep.ok
    assert rep.failing_bid_ids == ("a1",)
    assert rep.issues[0].kind == GAP


def test_all_ok():
    rep = audit_award_events([ev("x", 1), ev("y", 1), ev("x", 2)])
    assert rep.ok and rep.failing_bid_ids == ()


def test_empty_events():
    rep = audit_award_events([])
    assert rep.ok and rep.bids == ()


@pytest.mark.parametrize(
    "event",
    [
        ["x", 1],
        {"award_version": 1},
        {"bid_id": " ", "award_version": 1},
        {"bid_id": "a"},
        {"bid_id": "a", "award_version": 0},
    ],
)
def test_invalid_events(event):
    with pytest.raises(ValueError):
        audit_award_events([event])


def test_render_exact():
    rep = audit_award_events([ev("a", 1), ev("a", 3), ev("b", 1)])
    assert render_report(rep) == (
        "Graded award sequence audit: FAIL (2 bids, 1 issues)\n"
        "- a [gap] missing version 2 before 3"
    )
    assert render_report(audit_award_events([ev("a", 1)])) == (
        "Graded award sequence audit: PASS (1 bids, 0 issues)"
    )


def test_deterministic():
    events = [ev("a", 1), ev("a", 4), ev("a", 2)]
    assert audit_award_events(events) == audit_award_events(list(events))
