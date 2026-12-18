from types import SimpleNamespace

import pytest

from subnet_upgrade_radar.epoch_alert_rules import (
    DEFAULT_LEAD_BLOCKS,
    MEV_MORTAL_ERA_BLOCKS,
    TIER_CRITICAL,
    TIER_INFO,
    TIER_WARNING,
    evaluate_epoch_alerts,
)


def _event(netuid=1, block=1000):
    return {"netuid": netuid, "block": block}


def test_default_thresholds_are_the_documented_tiers():
    assert DEFAULT_LEAD_BLOCKS == (100, 30, 8)
    assert MEV_MORTAL_ERA_BLOCKS == 8


def test_no_alert_outside_the_largest_lead():
    assert evaluate_epoch_alerts(899, [_event(block=1000)]) == []


def test_info_tier_at_exactly_100_blocks():
    alerts = evaluate_epoch_alerts(900, [_event(netuid=7, block=1000)])
    assert alerts == [
        {
            "netuid": 7,
            "block": 1000,
            "blocks_until": 100,
            "lead_blocks": 100,
            "tier": TIER_INFO,
            "dedup_key": "7:1000:info",
        }
    ]


def test_warning_tier_at_exactly_30_blocks():
    alerts = evaluate_epoch_alerts(970, [_event(block=1000)])
    assert alerts[0]["lead_blocks"] == 30
    assert alerts[0]["tier"] == TIER_WARNING


def test_mev_mortal_era_boundary_at_exactly_8_blocks():
    alerts = evaluate_epoch_alerts(992, [_event(block=1000)])
    assert len(alerts) == 1
    assert alerts[0]["lead_blocks"] == MEV_MORTAL_ERA_BLOCKS
    assert alerts[0]["tier"] == TIER_CRITICAL
    assert alerts[0]["blocks_until"] == 8


def test_only_the_most_urgent_covering_tier_fires():
    # 20 blocks remain: both the 100 and 30 thresholds cover the event, but
    # only the 30-block warning is current.
    alerts = evaluate_epoch_alerts(980, [_event(block=1000)])
    assert [alert["lead_blocks"] for alert in alerts] == [30]

    # 5 blocks remain: the 8-block MEV boundary is the current tier.
    alerts = evaluate_epoch_alerts(995, [_event(block=1000)])
    assert [alert["lead_blocks"] for alert in alerts] == [8]


def test_boundary_block_and_past_events_are_not_pre_epoch():
    assert evaluate_epoch_alerts(1000, [_event(block=1000)]) == []
    assert evaluate_epoch_alerts(1001, [_event(block=1000)]) == []


def test_multiple_events_are_sorted_and_tiered():
    events = [
        _event(netuid=2, block=1020),
        _event(netuid=1, block=1000),
        _event(netuid=1, block=1090),
    ]
    alerts = evaluate_epoch_alerts(995, events)
    assert [(a["netuid"], a["block"], a["tier"]) for a in alerts] == [
        (1, 1000, TIER_CRITICAL),
        (2, 1020, TIER_WARNING),
        (1, 1090, TIER_INFO),
    ]


def test_duplicate_events_share_a_dedup_key():
    events = [_event(), _event(), _event()]
    alerts = evaluate_epoch_alerts(950, events)
    assert len(alerts) == 3
    assert {alert["dedup_key"] for alert in alerts} == {"1:1000:info"}


def test_dedup_keys_are_deterministic_and_tier_scoped():
    first = evaluate_epoch_alerts(950, [_event(netuid=3, block=1000)])
    second = evaluate_epoch_alerts(950, [_event(netuid=3, block=1000)])
    assert first == second

    later = evaluate_epoch_alerts(995, [_event(netuid=3, block=1000)])
    assert first[0]["dedup_key"] != later[0]["dedup_key"]
    assert later[0]["dedup_key"] == "3:1000:critical"


def test_dedup_keys_distinguish_subnets_and_boundaries():
    alerts = evaluate_epoch_alerts(
        900,
        [_event(netuid=1, block=1000), _event(netuid=2, block=1000)],
    )
    assert {alert["dedup_key"] for alert in alerts} == {
        "1:1000:info",
        "2:1000:info",
    }


def test_custom_lead_blocks_are_sorted_and_mapped_to_tiers():
    alerts = evaluate_epoch_alerts(
        950, [_event(block=1000)], lead_blocks=(8, 50, 200)
    )
    # 50 blocks remain: the 50-block threshold is the most urgent cover.
    assert alerts[0]["lead_blocks"] == 50
    assert alerts[0]["tier"] == TIER_WARNING


def test_custom_single_lead_and_duplicate_leads():
    alerts = evaluate_epoch_alerts(
        995, [_event(block=1000)], lead_blocks=(8, 8, 8)
    )
    assert len(alerts) == 1
    assert alerts[0]["lead_blocks"] == 8


def test_empty_lead_blocks_yields_no_alerts():
    assert evaluate_epoch_alerts(900, [_event(block=1000)], lead_blocks=()) == []


def test_blocks_until_event_form_is_accepted():
    alerts = evaluate_epoch_alerts(
        900, [{"netuid": 4, "blocks_until": 100}]
    )
    assert alerts[0]["block"] == 1000
    assert alerts[0]["blocks_until"] == 100


def test_object_events_are_accepted():
    alerts = evaluate_epoch_alerts(970, [SimpleNamespace(netuid=5, block=1000)])
    assert alerts[0]["netuid"] == 5
    assert alerts[0]["tier"] == TIER_WARNING


def test_input_events_are_not_mutated():
    events = [_event(netuid=1, block=1000)]
    snapshot = [dict(event) for event in events]
    evaluate_epoch_alerts(900, events)
    assert events == snapshot


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((-1, [_event()]), {}),
        ((True, [_event()]), {}),
        ((1.5, [_event()]), {}),
        ((0, [_event()], ), {"lead_blocks": (0,)}),
        ((0, [_event()], ), {"lead_blocks": (-5,)}),
        ((0, [_event()], ), {"lead_blocks": (8.0,)}),
        ((0, [_event()], ), {"lead_blocks": (True,)}),
        ((0, [_event()], ), {"lead_blocks": 100}),
        ((0, [_event()], ), {"lead_blocks": "100"}),
    ],
)
def test_invalid_inputs_raise(args, kwargs):
    with pytest.raises((TypeError, ValueError)):
        evaluate_epoch_alerts(*args, **kwargs)


@pytest.mark.parametrize(
    "event",
    [
        {"netuid": 1},
        {"netuid": 1, "block": -1},
        {"netuid": -1, "block": 1000},
        {"netuid": True, "block": 1000},
        {"netuid": 1, "block": True},
    ],
)
def test_malformed_events_raise(event):
    with pytest.raises((TypeError, ValueError)):
        evaluate_epoch_alerts(0, [event])