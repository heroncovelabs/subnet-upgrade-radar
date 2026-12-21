from decimal import Decimal
from fractions import Fraction

import pytest

from subnet_upgrade_radar.validator_burn_fallback_alert import (
    SIGNATURE,
    STATE_BURN,
    STATE_IDLE,
    STATE_LIVE,
    BurnFallbackAlert,
    ValidatorWeights,
    classify_weights,
    detect_burn_fallbacks,
    render_burn_fallback_message,
)

LIVE = {0: 100, 3: 300, 7: 600}
BURN = {0: 65535}


def vw(hotkey, stake, weights):
    return ValidatorWeights(hotkey=hotkey, stake=stake, weights=weights)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ({0: 65535}, STATE_BURN),
        ({0: 65535, 4: 0}, STATE_BURN),
        ({0: 10, 4: 1}, STATE_LIVE),
        ({4: 1}, STATE_LIVE),
        ({}, STATE_IDLE),
        ({0: 0, 4: 0}, STATE_IDLE),
    ],
)
def test_classify_weights(weights, expected):
    assert classify_weights(weights) == expected


def test_classify_weights_custom_burn_uid():
    assert classify_weights({5: 10}, burn_uid=5) == STATE_BURN
    assert classify_weights({0: 10}, burn_uid=5) == STATE_LIVE


def test_alerts_high_stake_switch_to_full_burn():
    previous = [vw("hk-a", 5000, LIVE)]
    current = [vw("hk-a", 5000, BURN)]
    alerts = detect_burn_fallbacks(previous, current, min_stake=1000)
    assert alerts == [
        BurnFallbackAlert(
            hotkey="hk-a",
            stake=5000,
            burn_uid=0,
            previous_live_uids=2,
            previous_burn_share=Fraction(1, 10),
            detail=(
                "Validator hk-a (stake 5000) switched from live weights "
                "on 2 miner UID(s) to 100% burn on UID 0."
            ),
        )
    ]


def test_stake_threshold_is_inclusive_and_filters_low_stake():
    previous = [vw("hk-at", 1000, LIVE), vw("hk-low", 999, LIVE)]
    current = [vw("hk-at", 1000, BURN), vw("hk-low", 999, BURN)]
    alerts = detect_burn_fallbacks(previous, current, min_stake=1000)
    assert [alert.hotkey for alert in alerts] == ["hk-at"]


def test_uses_current_stake_for_threshold():
    previous = [vw("hk-a", 50, LIVE)]
    current = [vw("hk-a", 5000, BURN)]
    assert len(detect_burn_fallbacks(previous, current, min_stake=1000)) == 1
    previous = [vw("hk-a", 5000, LIVE)]
    current = [vw("hk-a", 50, BURN)]
    assert detect_burn_fallbacks(previous, current, min_stake=1000) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (BURN, BURN),
        ({}, BURN),
        (LIVE, LIVE),
        (LIVE, {}),
        (LIVE, {0: 65000, 3: 535}),
    ],
)
def test_no_alert_without_live_to_burn_switch(before, after):
    previous = [vw("hk-a", 5000, before)]
    current = [vw("hk-a", 5000, after)]
    assert detect_burn_fallbacks(previous, current, min_stake=1) == []


def test_validators_missing_from_either_snapshot_never_alert():
    previous = [vw("hk-gone", 5000, LIVE)]
    current = [vw("hk-new", 5000, BURN)]
    assert detect_burn_fallbacks(previous, current, min_stake=1) == []


def test_ordering_by_stake_desc_then_hotkey():
    previous = [vw(h, 0, LIVE) for h in ("hk-c", "hk-b", "hk-a")]
    current = [vw("hk-c", 10, BURN), vw("hk-b", Decimal("20.5"), BURN), vw("hk-a", 10, BURN)]
    alerts = detect_burn_fallbacks(previous, current, min_stake=Decimal("0"))
    assert [alert.hotkey for alert in alerts] == ["hk-b", "hk-a", "hk-c"]


def test_custom_burn_uid():
    previous = [vw("hk-a", 10, {0: 5, 9: 5})]
    current = [vw("hk-a", 10, {9: 65535})]
    alerts = detect_burn_fallbacks(previous, current, min_stake=1, burn_uid=9)
    assert [(a.burn_uid, a.previous_live_uids, a.previous_burn_share) for a in alerts] == [
        (9, 1, Fraction(1, 2))
    ]


def test_is_deterministic_and_does_not_mutate_inputs():
    weights = dict(LIVE)
    previous = [vw("hk-b", 7, weights), vw("hk-a", 7, LIVE)]
    current = [vw("hk-a", 7, BURN), vw("hk-b", 7, BURN)]
    first = detect_burn_fallbacks(previous, current, min_stake=1)
    second = detect_burn_fallbacks(list(reversed(previous)), list(reversed(current)), min_stake=1)
    assert first == second
    assert weights == LIVE


def test_accepts_generators():
    previous = (vw(h, 5, LIVE) for h in ["hk-a"])
    current = (vw(h, 5, BURN) for h in ["hk-a"])
    assert len(detect_burn_fallbacks(previous, current, min_stake=5)) == 1


@pytest.mark.parametrize(
    "snapshot",
    ["hk-a", {"hk-a": LIVE}, 42, [("hk-a", 5, LIVE)]],
)
def test_rejects_bad_snapshot_types(snapshot):
    with pytest.raises(TypeError):
        detect_burn_fallbacks(snapshot, [], min_stake=1)


@pytest.mark.parametrize("hotkey", ["", "   ", None])
def test_rejects_empty_or_non_string_hotkey(hotkey):
    with pytest.raises(ValueError):
        detect_burn_fallbacks([vw(hotkey, 1, LIVE)], [], min_stake=1)


def test_rejects_duplicate_hotkeys():
    with pytest.raises(ValueError, match="duplicate"):
        detect_burn_fallbacks([], [vw("hk-a", 1, BURN), vw("hk-a", 2, BURN)], min_stake=1)


@pytest.mark.parametrize(
    ("stake", "error"),
    [
        (True, TypeError),
        (1.5, TypeError),
        ("10", TypeError),
        (-1, ValueError),
        (Decimal("NaN"), ValueError),
        (Decimal("Infinity"), ValueError),
    ],
)
def test_rejects_invalid_stakes(stake, error):
    with pytest.raises(error):
        detect_burn_fallbacks([vw("hk-a", stake, LIVE)], [], min_stake=1)
    with pytest.raises(error):
        detect_burn_fallbacks([], [], min_stake=stake)


@pytest.mark.parametrize(
    ("weights", "error"),
    [
        ([(0, 1)], TypeError),
        ({"0": 1}, TypeError),
        ({True: 1}, TypeError),
        ({-1: 1}, ValueError),
        ({0: 1.0}, TypeError),
        ({0: False}, TypeError),
        ({0: -5}, ValueError),
    ],
)
def test_rejects_invalid_weights(weights, error):
    with pytest.raises(error):
        detect_burn_fallbacks([], [vw("hk-a", 1, weights)], min_stake=1)
    with pytest.raises(error):
        classify_weights(weights)


@pytest.mark.parametrize(("burn_uid", "error"), [(-1, ValueError), (True, TypeError), ("0", TypeError)])
def test_rejects_invalid_burn_uid(burn_uid, error):
    with pytest.raises(error):
        detect_burn_fallbacks([], [], min_stake=1, burn_uid=burn_uid)
    with pytest.raises(error):
        classify_weights({}, burn_uid=burn_uid)


def test_render_message_lists_alerts_and_signs():
    previous = [vw("hk-a", 5000, LIVE)]
    current = [vw("hk-a", 5000, BURN)]
    message = render_burn_fallback_message(detect_burn_fallbacks(previous, current, min_stake=1))
    assert message == (
        "Validator burn fallback detected on 1 validator(s):\n"
        "- Validator hk-a (stake 5000) switched from live weights "
        "on 2 miner UID(s) to 100% burn on UID 0.\n"
        "\n"
        "-- The Ormas team"
    )


def test_render_message_all_clear():
    assert render_burn_fallback_message([]) == (
        f"No validator burn fallback detected.\n\n-- {SIGNATURE}"
    )


def test_render_message_rejects_foreign_records():
    with pytest.raises(TypeError):
        render_burn_fallback_message(["not an alert"])
