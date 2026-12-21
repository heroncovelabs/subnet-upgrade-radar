import math

import pytest

from subnet_upgrade_radar.external_miner_ramp_scorecard import (
    SIGNATURE,
    RampThresholds,
    SlotScorecard,
    build_ramp_scorecard,
    render_ramp_scorecard_md,
)


def _attempt(slot_id="slot-01", status="accepted", wall_time_s=600):
    return {"slot_id": slot_id, "status": status, "wall_time_s": wall_time_s}


def _attempts(slot_id, accepted, rejected, wall_time_s=600):
    return [_attempt(slot_id, "accepted", wall_time_s)] * accepted + [
        _attempt(slot_id, "rejected", wall_time_s)
    ] * rejected


def test_summarizes_counts_rate_and_median_per_slot():
    attempts = [
        _attempt("slot-02", "accepted", 100),
        _attempt("slot-02", "rejected", 300),
        _attempt("slot-02", "accepted", 200),
        _attempt("slot-02", "accepted", 400),
    ]
    [card] = build_ramp_scorecard(attempts, RampThresholds(min_accepted=3, max_rejection_rate=0.25))
    assert card == SlotScorecard(
        slot_id="slot-02",
        accepted=3,
        rejected=1,
        rejection_rate=0.25,
        median_wall_time_s=250.0,
        cap_raise_ready=True,
        blockers=(),
    )
    assert card.total == 4


def test_odd_count_median_is_middle_value():
    attempts = [_attempt(wall_time_s=t) for t in (900, 100, 500)]
    [card] = build_ramp_scorecard(attempts)
    assert card.median_wall_time_s == 500.0


def test_slots_are_ordered_numerically_and_input_order_is_irrelevant():
    attempts = [_attempt("slot-10"), _attempt("slot-2"), _attempt("slot-01")]
    forward = build_ramp_scorecard(attempts)
    backward = build_ramp_scorecard(list(reversed(attempts)))
    assert [card.slot_id for card in forward] == ["slot-01", "slot-2", "slot-10"]
    assert forward == backward


def test_cap_raise_ready_when_all_gates_clear():
    [card] = build_ramp_scorecard(_attempts("slot-03", accepted=8, rejected=2))
    assert card.cap_raise_ready
    assert card.blockers == ()


def test_too_few_accepted_blocks_cap_raise():
    [card] = build_ramp_scorecard(_attempts("slot-04", accepted=4, rejected=0))
    assert not card.cap_raise_ready
    assert card.blockers == ("accepted 4 < 5",)


def test_high_rejection_rate_blocks_cap_raise():
    [card] = build_ramp_scorecard(_attempts("slot-05", accepted=6, rejected=3))
    assert card.rejection_rate == pytest.approx(1 / 3)
    assert card.blockers == ("rejection rate 0.33 > 0.20",)


def test_slow_median_blocks_cap_raise():
    [card] = build_ramp_scorecard(_attempts("slot-06", 5, 0, wall_time_s=1800.5))
    assert card.blockers == ("median wall time 1800.5s > 1800.0s",)


def test_boundary_values_are_inclusive():
    thresholds = RampThresholds(min_accepted=4, max_rejection_rate=0.2, max_median_wall_time_s=60)
    [card] = build_ramp_scorecard(_attempts("slot-07", 4, 1, wall_time_s=60), thresholds)
    assert card.rejection_rate == 0.2
    assert card.cap_raise_ready


def test_all_rejected_slot_reports_every_blocker():
    [card] = build_ramp_scorecard(_attempts("slot-08", 0, 2, wall_time_s=4000))
    assert card.accepted == 0
    assert card.rejection_rate == 1.0
    assert card.blockers == (
        "accepted 0 < 5",
        "rejection rate 1.00 > 0.20",
        "median wall time 4000.0s > 1800.0s",
    )


def test_empty_input_yields_empty_scorecard():
    assert build_ramp_scorecard([]) == []
    assert build_ramp_scorecard(iter(())) == []


def test_extra_fields_are_ignored():
    attempt = dict(_attempt(), internal_note="ignored")
    [card] = build_ramp_scorecard([attempt])
    assert card.accepted == 1


@pytest.mark.parametrize("attempts", ["slot-01", b"slot-01", {"slot_id": "slot-01"}])
def test_rejects_non_iterable_of_mappings(attempts):
    with pytest.raises(TypeError):
        build_ramp_scorecard(attempts)


def test_rejects_non_mapping_attempt():
    with pytest.raises(TypeError, match="attempt 0 must be a mapping"):
        build_ramp_scorecard([("slot-01", "accepted", 1)])


@pytest.mark.parametrize("field", ["slot_id", "status", "wall_time_s"])
def test_rejects_missing_field(field):
    attempt = _attempt()
    del attempt[field]
    with pytest.raises(ValueError, match=f"missing '{field}'"):
        build_ramp_scorecard([attempt])


@pytest.mark.parametrize("slot_id", ["", "slot-", "slot-ab", "miner-01", "SLOT-01", " slot-01", 1])
def test_rejects_non_neutral_slot_ids(slot_id):
    with pytest.raises(ValueError, match="slot_id"):
        build_ramp_scorecard([_attempt(slot_id=slot_id)])


@pytest.mark.parametrize("status", ["Accepted", "pending", "", None])
def test_rejects_unknown_status(status):
    with pytest.raises(ValueError, match="status"):
        build_ramp_scorecard([_attempt(status=status)])


@pytest.mark.parametrize("wall_time_s", ["60", None, True])
def test_rejects_non_numeric_wall_time(wall_time_s):
    with pytest.raises(TypeError, match="wall_time_s"):
        build_ramp_scorecard([_attempt(wall_time_s=wall_time_s)])


@pytest.mark.parametrize("wall_time_s", [-1, math.nan, math.inf])
def test_rejects_negative_or_non_finite_wall_time(wall_time_s):
    with pytest.raises(ValueError, match="wall_time_s"):
        build_ramp_scorecard([_attempt(wall_time_s=wall_time_s)])


def test_error_reports_attempt_index():
    with pytest.raises(ValueError, match="attempt 1 "):
        build_ramp_scorecard([_attempt(), _attempt(status="pending")])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"min_accepted": 0}, ValueError),
        ({"min_accepted": 2.0}, TypeError),
        ({"min_accepted": True}, TypeError),
        ({"max_rejection_rate": -0.1}, ValueError),
        ({"max_rejection_rate": 1.5}, ValueError),
        ({"max_rejection_rate": math.nan}, ValueError),
        ({"max_rejection_rate": "0.2"}, TypeError),
        ({"max_median_wall_time_s": 0}, ValueError),
        ({"max_median_wall_time_s": math.inf}, ValueError),
    ],
)
def test_rejects_invalid_thresholds(kwargs, error):
    with pytest.raises(error):
        RampThresholds(**kwargs)


def test_markdown_render_is_signed_and_deterministic():
    attempts = _attempts("slot-02", 5, 0, wall_time_s=120) + _attempts("slot-01", 1, 1, 90)
    cards = build_ramp_scorecard(attempts)
    rendered = render_ramp_scorecard_md(cards)
    assert rendered == render_ramp_scorecard_md(build_ramp_scorecard(attempts))
    assert rendered == "\n".join(
        [
            "# External miner ramp scorecard",
            "",
            "Graded attempts per neutral slot ID.",
            "",
            "| Slot | Accepted | Rejected | Rejection rate | Median wall time (s) | Cap raise |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
            "| slot-01 | 1 | 1 | 50.00% | 90.0 | hold: accepted 1 < 5; rejection rate 0.50 > 0.20 |",
            "| slot-02 | 5 | 0 | 0.00% | 120.0 | ready |",
            "",
            "-- The Ormas team",
            "",
        ]
    )


def test_markdown_render_of_empty_scorecard():
    rendered = render_ramp_scorecard_md([])
    assert "No Graded attempts recorded." in rendered
    assert rendered.endswith(f"-- {SIGNATURE}\n")
