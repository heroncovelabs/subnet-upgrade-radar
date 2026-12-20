"""Tests for the windowed subnet emission concentration monitor."""

from dataclasses import FrozenInstanceError
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.emission_concentration_alert import (
    SEVERITIES,
    SHARE_QUANTUM,
)
from subnet_upgrade_radar.subnet_emission_concentration_monitor import (
    DEFAULT_WINDOW,
    ConcentrationAlert,
    EmissionObservation,
    monitorEmissionConcentration,
    monitor_emission_concentration,
)

# 20% and 40% thresholds used throughout; the optional severe tier is at 70%.
TWO_TIERS = {
    "warning": Decimal("0.20"),
    "critical": Decimal("0.40"),
}
THREE_TIERS = {
    "warning": Decimal("0.20"),
    "critical": Decimal("0.40"),
    "severe": Decimal("0.70"),
}


def summary(alerts):
    return [(a.window, a.netuid, a.severity, a.share) for a in alerts]


def windows(alerts):
    return [a.window for a in alerts]


# --------------------------------------------------------------------------
# Exported surface
# --------------------------------------------------------------------------


def test_public_api_surface():
    assert DEFAULT_WINDOW == "default"
    assert monitor_emission_concentration is monitorEmissionConcentration
    assert SEVERITIES == ("warning", "critical", "severe")


def test_uses_the_sibling_share_quantum():
    alerts = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 1, "window": "w"}, {"netuid": 2, "emission": 2, "window": "w"}]
    )
    assert alerts[0].share_pct.as_tuple().exponent == SHARE_QUANTUM.as_tuple().exponent


# --------------------------------------------------------------------------
# Happy paths
# --------------------------------------------------------------------------


def test_happy_path_flags_each_window_with_full_records():
    observations = [
        {"netuid": 1, "emission": 100, "window": "epoch-1"},
        {"netuid": 2, "emission": 50, "window": "epoch-1"},
        {"netuid": 3, "emission": 50, "window": "epoch-1"},
        {"netuid": 4, "emission": 20, "window": "epoch-1"},
        {"netuid": 5, "emission": 10, "window": "epoch-1"},
    ]
    alerts = monitorEmissionConcentration(observations, thresholds=THREE_TIERS)

    # Total 230: 100 -> 43.48% critical; 50 x2 -> 21.74% warning; 20, 10 none.
    assert summary(alerts) == [
        ("epoch-1", 1, "critical", Decimal("0.4348")),
        ("epoch-1", 2, "warning", Decimal("0.2174")),
        ("epoch-1", 3, "warning", Decimal("0.2174")),
    ]
    first = alerts[0]
    assert isinstance(first, ConcentrationAlert)
    assert first.window == "epoch-1"
    assert first.netuid == 1
    assert first.severity == "critical"
    assert first.share == Decimal("0.4348")
    assert first.share_pct == Decimal("43.4783")
    assert first.threshold == Decimal("0.40")
    assert first.emission == Decimal(100)
    assert first.total_emission == Decimal(230)
    assert isinstance(first.share, Decimal)
    assert isinstance(first.share_pct, Decimal)
    assert isinstance(first.emission, Decimal)
    assert isinstance(first.total_emission, Decimal)
    assert first.detail == (
        "Subnet 1 holds 43.4783% of emission in window 'epoch-1' "
        "(at or above the 40.0000% critical threshold)."
    )


def test_each_window_is_monitored_against_its_own_total():
    observations = [
        {"netuid": 1, "emission": 60, "window": "epoch-1"},
        {"netuid": 2, "emission": 40, "window": "epoch-1"},
        # A much larger, more even window yields no alerts at the defaults:
        # twelve equal subnets each hold 8.33%, below the 10% warning line.
        *({"netuid": netuid, "emission": 50, "window": "epoch-2"} for netuid in range(1, 13)),
        # A third window is dominated by one subnet.
        {"netuid": 9, "emission": 90, "window": "epoch-3"},
        {"netuid": 8, "emission": 10, "window": "epoch-3"},
    ]
    alerts = monitorEmissionConcentration(observations)

    assert summary(alerts) == [
        ("epoch-1", 1, "severe", Decimal("0.6000")),
        ("epoch-1", 2, "critical", Decimal("0.4000")),
        ("epoch-3", 9, "severe", Decimal("0.9000")),
        ("epoch-3", 8, "warning", Decimal("0.1000")),
    ]
    assert all(a.window != "epoch-2" for a in alerts)
    assert {a.window: a.total_emission for a in alerts} == {
        "epoch-1": Decimal(100),
        "epoch-3": Decimal(100),
    }


def test_default_thresholds_are_used_when_none_are_given():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 10, "window": "w"},
            {"netuid": 2, "emission": 25, "window": "w"},
            {"netuid": 3, "emission": 50, "window": "w"},
            {"netuid": 4, "emission": 15, "window": "w"},
        ]
    )
    assert [(a.netuid, a.severity, a.threshold) for a in alerts] == [
        (3, "severe", Decimal("0.50")),
        (2, "critical", Decimal("0.25")),
        (4, "warning", Decimal("0.10")),
        (1, "warning", Decimal("0.10")),
    ]
    # Nothing reaches the 10% default warning line here.
    even = [{"netuid": i, "emission": 1, "window": "w"} for i in range(1, 21)]
    assert monitorEmissionConcentration(even) == []


def test_dominant_subnet_reaches_the_severe_tier():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 700, "window": "w"},
            {"netuid": 2, "emission": 200, "window": "w"},
            {"netuid": 3, "emission": 100, "window": "w"},
        ],
        thresholds=THREE_TIERS,
    )
    assert summary(alerts) == [
        ("w", 1, "severe", Decimal("0.7000")),
        ("w", 2, "warning", Decimal("0.2000")),
    ]
    assert alerts[0].threshold == Decimal("0.70")
    assert alerts[0].detail == (
        "Subnet 1 holds 70.0000% of emission in window 'w' "
        "(at or above the 70.0000% severe threshold)."
    )


def test_threshold_is_inclusive_at_exact_boundaries():
    # 4 of 20 is exactly 20%: it warns (the other 80% is critical).
    at_line = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 4, "window": "w"}, {"netuid": 2, "emission": 16, "window": "w"}],
        thresholds=TWO_TIERS,
    )
    assert summary(at_line) == [
        ("w", 2, "critical", Decimal("0.8000")),
        ("w", 1, "warning", Decimal("0.2000")),
    ]
    # A hair less than 20% stays silent.
    below = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": Decimal("3.999999999"), "window": "w"},
            {"netuid": 2, "emission": Decimal("16.000000001"), "window": "w"},
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(below) == [("w", 2, "critical", Decimal("0.8000"))]
    # 8 of 20 is exactly 40%: both 40% and 60% are critical.
    assert summary(
        monitorEmissionConcentration(
            [{"netuid": 1, "emission": 8, "window": "w"}, {"netuid": 2, "emission": 12, "window": "w"}],
            thresholds=TWO_TIERS,
        )
    ) == [
        ("w", 2, "critical", Decimal("0.6000")),
        ("w", 1, "critical", Decimal("0.4000")),
    ]


@pytest.mark.parametrize(
    "observations, expected",
    [
        ([{"netuid": 7, "emission": "0.1999", "window": "w"}, {"netuid": 8, "emission": "0.8001", "window": "w"}], None),
        ([{"netuid": 7, "emission": "0.2", "window": "w"}, {"netuid": 8, "emission": "0.8", "window": "w"}], "warning"),
        ([{"netuid": 7, "emission": "0.3999", "window": "w"}, {"netuid": 8, "emission": "0.6001", "window": "w"}], "warning"),
        ([{"netuid": 7, "emission": "0.4", "window": "w"}, {"netuid": 8, "emission": "0.6", "window": "w"}], "critical"),
        ([{"netuid": 7, "emission": "0.6999", "window": "w"}, {"netuid": 8, "emission": "0.3001", "window": "w"}], "critical"),
        ([{"netuid": 7, "emission": "0.7", "window": "w"}, {"netuid": 8, "emission": "0.3", "window": "w"}], "severe"),
        ([{"netuid": 7, "emission": "1", "window": "w"}], "severe"),
    ],
)
def test_three_tier_escalation_boundaries(observations, expected):
    alerts = monitorEmissionConcentration(observations, thresholds=THREE_TIERS)
    found = [a.severity for a in alerts if a.netuid == 7]
    assert found == ([] if expected is None else [expected])


def test_severe_tier_is_optional():
    observations = [
        {"netuid": 1, "emission": 80, "window": "w"},
        {"netuid": 2, "emission": 20, "window": "w"},
    ]
    assert summary(monitorEmissionConcentration(observations, thresholds=TWO_TIERS)) == [
        ("w", 1, "critical", Decimal("0.8000")),
        ("w", 2, "warning", Decimal("0.2000")),
    ]
    assert summary(monitorEmissionConcentration(observations, thresholds=THREE_TIERS)) == [
        ("w", 1, "severe", Decimal("0.8000")),
        ("w", 2, "warning", Decimal("0.2000")),
    ]


def test_lone_subnet_holds_everything_and_gets_highest_tier():
    assert summary(
        monitorEmissionConcentration([{"netuid": 0, "emission": 1, "window": "w"}], thresholds=TWO_TIERS)
    ) == [("w", 0, "critical", Decimal("1.0000"))]
    assert summary(
        monitorEmissionConcentration([{"netuid": 0, "emission": "1", "window": "w"}], thresholds=THREE_TIERS)
    ) == [("w", 0, "severe", Decimal("1.0000"))]


def test_observations_of_the_same_subnet_in_one_window_are_totalled():
    # Two samples of subnet 1 (30 + 70) add up to 100 of the 200 total.
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 30, "window": "w"},
            {"netuid": 1, "emission": 70, "window": "w"},
            {"netuid": 2, "emission": 100, "window": "w"},
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        ("w", 1, "critical", Decimal("0.5000")),
        ("w", 2, "critical", Decimal("0.5000")),
    ]
    assert alerts[0].emission == Decimal(100)
    assert alerts[0].total_emission == Decimal(200)


def test_same_subnet_in_different_windows_is_measured_separately():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 90, "window": "epoch-1"},
            {"netuid": 2, "emission": 10, "window": "epoch-1"},
            {"netuid": 1, "emission": 10, "window": "epoch-2"},
            {"netuid": 2, "emission": 90, "window": "epoch-2"},
        ],
        thresholds=TWO_TIERS,
    )
    # At TWO_TIERS a 90% share is critical; the 10% minority stays silent.
    assert summary(alerts) == [
        ("epoch-1", 1, "critical", Decimal("0.9000")),
        ("epoch-2", 2, "critical", Decimal("0.9000")),
    ]
    assert {a.window: (a.netuid, a.share) for a in alerts} == {
        "epoch-1": (1, Decimal("0.9000")),
        "epoch-2": (2, Decimal("0.9000")),
    }


def test_same_subnet_in_different_windows_is_measured_separately_with_three_tiers():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 90, "window": "epoch-1"},
            {"netuid": 2, "emission": 10, "window": "epoch-1"},
            {"netuid": 1, "emission": 10, "window": "epoch-2"},
            {"netuid": 2, "emission": 90, "window": "epoch-2"},
        ],
        thresholds=THREE_TIERS,
    )
    assert summary(alerts) == [
        ("epoch-1", 1, "severe", Decimal("0.9000")),
        ("epoch-2", 2, "severe", Decimal("0.9000")),
    ]


# --------------------------------------------------------------------------
# Observation forms: records, mappings, attribute objects, default window
# --------------------------------------------------------------------------


def test_emission_observation_records_are_accepted():
    observations = [
        EmissionObservation(1, Decimal(60), "epoch-1"),
        EmissionObservation("2", "40", "epoch-1"),
        EmissionObservation(3, 100, "epoch-2"),
        EmissionObservation(4, 100),
    ]
    alerts = monitorEmissionConcentration(observations, thresholds=TWO_TIERS)
    assert summary(alerts) == [
        ("default", 4, "critical", Decimal("1.0000")),
        ("epoch-1", 1, "critical", Decimal("0.6000")),
        ("epoch-1", 2, "critical", Decimal("0.4000")),
        ("epoch-2", 3, "critical", Decimal("1.0000")),
    ]


def test_emission_observation_is_a_plain_record():
    observation = EmissionObservation(netuid="7", emission="0.25")
    assert observation.netuid == "7"
    assert observation.emission == "0.25"
    assert observation.window is None
    assert observation.block is None
    assert observation == EmissionObservation("7", "0.25", None, None)


def test_emission_observation_is_frozen_and_hashable():
    observation = EmissionObservation(1, 5, "w")
    with pytest.raises(FrozenInstanceError):
        observation.emission = 6  # type: ignore[misc]
    assert {observation, EmissionObservation(1, 5, "w")} == {observation}


def test_mapping_observations_accept_the_documented_keys():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 70, "window": "w"},
            {"netuid": 2, "emission": 30, "window": "w", "block": 99},
        ],
        thresholds=TWO_TIERS,
    )
    # The explicit window wins over the block number.
    assert summary(alerts) == [
        ("w", 1, "critical", Decimal("0.7000")),
        ("w", 2, "warning", Decimal("0.3000")),
    ]


def test_observations_without_a_window_form_the_default_window():
    alerts = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 80}, {"netuid": 2, "emission": 20}],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        (DEFAULT_WINDOW, 1, "critical", Decimal("0.8000")),
        (DEFAULT_WINDOW, 2, "warning", Decimal("0.2000")),
    ]
    assert all(a.total_emission == Decimal(100) for a in alerts)


def test_block_is_used_as_the_window_label_when_no_window_is_given():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 50, "block": 100},
            {"netuid": 2, "emission": 50, "block": 100},
            EmissionObservation(1, 90, block=101),
            EmissionObservation(2, 10, block=101),
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        ("100", 1, "critical", Decimal("0.5000")),
        ("100", 2, "critical", Decimal("0.5000")),
        ("101", 1, "critical", Decimal("0.9000")),
    ]
    assert [a.total_emission for a in alerts] == [
        Decimal(100),
        Decimal(100),
        Decimal(100),
    ]
    assert all(a.window != "default" for a in alerts)


def test_default_window_merges_only_the_explicit_default_label_and_no_labels():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 1},
            {"netuid": 2, "emission": 1, "block": 1},
            {"netuid": 3, "emission": 1, "window": "default"},
        ],
        thresholds=TWO_TIERS,
    )
    # The no-window observation and the explicit "default" label share one
    # bucket (netuids 1 and 3, each 1 of 2 = 50%); the block-1 observation is
    # a separate "1" window that holds its subnet alone (share 1.0).
    assert summary(alerts) == [
        (DEFAULT_WINDOW, 1, "critical", Decimal("0.5000")),
        (DEFAULT_WINDOW, 3, "critical", Decimal("0.5000")),
        ("1", 2, "critical", Decimal("1.0000")),
    ]
    assert [a.total_emission for a in alerts] == [Decimal(2), Decimal(2), Decimal(1)]
    # The default bucket sorts before numeric labels.
    assert windows(alerts) == [DEFAULT_WINDOW, DEFAULT_WINDOW, "1"]


def test_attribute_bearing_objects_are_accepted():
    class Sample:
        def __init__(self, netuid, emission, window):
            self.netuid = netuid
            self.emission = emission
            self.window = window

    alerts = monitorEmissionConcentration(
        [Sample(1, 70, "w"), Sample(2, 30, "w")], thresholds=TWO_TIERS
    )
    assert summary(alerts) == [
        ("w", 1, "critical", Decimal("0.7000")),
        ("w", 2, "warning", Decimal("0.3000")),
    ]
    assert all(isinstance(a, ConcentrationAlert) for a in alerts)


def test_generators_and_tuples_of_observations_are_accepted():
    generator = (
        {"netuid": netuid, "emission": emission, "window": "w"}
        for netuid, emission in ((1, 50), (2, 50))
    )
    assert summary(monitorEmissionConcentration(generator, thresholds=TWO_TIERS)) == [
        ("w", 1, "critical", Decimal("0.5000")),
        ("w", 2, "critical", Decimal("0.5000")),
    ]
    as_tuple = (
        {"netuid": 3, "emission": 75, "window": "w"},
        {"netuid": 4, "emission": 25, "window": "w"},
    )
    assert summary(monitorEmissionConcentration(as_tuple, thresholds=TWO_TIERS)) == [
        ("w", 3, "critical", Decimal("0.7500")),
        ("w", 4, "warning", Decimal("0.2500")),
    ]


def test_netuid_int_and_trimmed_digit_strings_are_equivalent():
    from_int = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 70, "window": "w"}, {"netuid": 2, "emission": 30, "window": "w"}],
        thresholds=TWO_TIERS,
    )
    from_str = monitorEmissionConcentration(
        [{"netuid": " 1 ", "emission": "70", "window": "w"}, {"netuid": "2", "emission": "30.000", "window": "w"}],
        thresholds=TWO_TIERS,
    )
    assert from_int == from_str
    assert summary(from_int) == [
        ("w", 1, "critical", Decimal("0.7000")),
        ("w", 2, "warning", Decimal("0.3000")),
    ]


def test_numeric_and_digit_string_window_labels_name_the_same_window():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 100, "window": 42},
            {"netuid": 2, "emission": 100, "window": "42"},
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        ("42", 1, "critical", Decimal("0.5000")),
        ("42", 2, "critical", Decimal("0.5000")),
    ]
    assert alerts[0].total_emission == Decimal(200)


def test_window_labels_are_stripped():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 100, "window": "  epoch-1  "},
            {"netuid": 2, "emission": 100, "window": "epoch-1"},
        ],
        thresholds=TWO_TIERS,
    )
    assert windows(alerts) == ["epoch-1", "epoch-1"]
    assert alerts[0].total_emission == Decimal(200)


# --------------------------------------------------------------------------
# Zero total and empty inputs
# --------------------------------------------------------------------------


def test_zero_total_windows_yield_no_alerts():
    assert monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 0, "window": "w"},
            {"netuid": 2, "emission": Decimal(0), "window": "w"},
            {"netuid": "3", "emission": "0", "window": "w"},
        ],
        thresholds=TWO_TIERS,
    ) == []
    assert monitorEmissionConcentration([]) == []
    assert monitorEmissionConcentration((), thresholds=TWO_TIERS) == []


def test_a_zero_total_window_does_not_hide_other_windows():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 0, "window": "empty"},
            {"netuid": 1, "emission": 80, "window": "busy"},
            {"netuid": 2, "emission": 20, "window": "busy"},
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        ("busy", 1, "critical", Decimal("0.8000")),
        ("busy", 2, "warning", Decimal("0.2000")),
    ]


# --------------------------------------------------------------------------
# Determinism and ordering
# --------------------------------------------------------------------------


def test_alerts_order_by_window_then_severity_then_share_then_netuid():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 5, "emission": 30, "window": "b"},
            {"netuid": 2, "emission": 30, "window": "b"},
            {"netuid": 4, "emission": 40, "window": "b"},
            {"netuid": 9, "emission": 25, "window": "a"},
            {"netuid": 8, "emission": 15, "window": "a"},
            {"netuid": 7, "emission": 50, "window": "a"},
            {"netuid": 1, "emission": 10, "window": "a"},
            {"netuid": 6, "emission": 70, "window": "a"},
        ],
        thresholds=TWO_TIERS,
    )
    # Window "a" totals 170: 70 -> 41.18% critical, 50 -> 29.41% warning; the
    # rest stay below the 20% warning line.  Window "b" totals 100.
    assert summary(alerts) == [
        ("a", 6, "critical", Decimal("0.4118")),
        ("a", 7, "warning", Decimal("0.2941")),
        ("b", 4, "critical", Decimal("0.4000")),
        ("b", 2, "warning", Decimal("0.3000")),
        ("b", 5, "warning", Decimal("0.3000")),
    ]
    assert [w for w in windows(alerts)] == sorted(windows(alerts))
    for window in ("a", "b"):
        ranks = [SEVERITIES.index(a.severity) for a in alerts if a.window == window]
        # Most severe first: severity ranks never increase within a window.
        assert ranks == sorted(ranks, reverse=True)
        shares = [a.share for a in alerts if a.window == window and a.severity == "warning"]
        assert shares == sorted(shares, reverse=True)
        netuids = [a.netuid for a in alerts if a.window == window and a.severity == "warning"]
        assert netuids == sorted(netuids)


def test_windows_sort_default_first_then_numeric_then_text():
    observations = [
        {"netuid": 1, "emission": 100, "window": "z"},
        {"netuid": 1, "emission": 100, "window": "a"},
        {"netuid": 1, "emission": 100, "window": 10},
        {"netuid": 1, "emission": 100, "window": 2},
        {"netuid": 1, "emission": 100, "window": "9"},
        {"netuid": 1, "emission": 100},
    ]
    assert windows(monitorEmissionConcentration(observations)) == [
        "default",
        "2",
        "9",
        "10",
        "a",
        "z",
    ]


def test_ties_are_broken_by_exact_share_before_display_rounding():
    # 0.20001 and 0.20004 round to the same display value; exact share decides.
    exact = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": "0.20001", "window": "w"},
            {"netuid": 2, "emission": "0.20004", "window": "w"},
            {"netuid": 3, "emission": "0.19995", "window": "w"},
            {"netuid": 4, "emission": "0.4000", "window": "w"},
        ],
        thresholds={"warning": Decimal("0.15"), "critical": Decimal("0.6")},
    )
    assert [a.netuid for a in exact] == [4, 2, 1, 3]
    assert exact[1].share == exact[2].share == Decimal("0.2000")
    assert exact[3].share == Decimal("0.2000")


def test_third_shares_round_half_even_for_display_and_tie_on_netuid():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 1, "window": "w"},
            {"netuid": 2, "emission": 1, "window": "w"},
            {"netuid": 3, "emission": 1, "window": "w"},
        ],
        thresholds={"warning": Decimal("0.3"), "critical": Decimal("0.5")},
    )
    assert summary(alerts) == [
        ("w", 1, "warning", Decimal("0.3333")),
        ("w", 2, "warning", Decimal("0.3333")),
        ("w", 3, "warning", Decimal("0.3333")),
    ]
    assert alerts[0].share_pct == Decimal("33.3333")
    assert alerts[0].share == alerts[1].share == alerts[2].share


def test_display_rounding_is_half_to_even():
    # 1 of 6400 is exactly 0.00015625, halfway between 0.0001 and 0.0002, and
    # rounds to the even neighbour 0.0002.
    tiny = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 1, "window": "w"}, {"netuid": 2, "emission": 6399, "window": "w"}],
        thresholds={"warning": Decimal("0.0001"), "critical": Decimal("0.999")},
    )
    assert [(a.netuid, a.severity, a.share) for a in tiny] == [
        (2, "critical", Decimal("0.9998")),
        (1, "warning", Decimal("0.0002")),
    ]
    assert tiny[1].share_pct == Decimal("0.0156")


def test_output_is_independent_of_observation_order():
    forward = [
        {"netuid": 1, "emission": 60, "window": "epoch-1"},
        {"netuid": 2, "emission": 30, "window": "epoch-1"},
        {"netuid": 3, "emission": 10, "window": "epoch-1"},
        {"netuid": 4, "emission": 5, "window": "epoch-2"},
        {"netuid": 5, "emission": 5, "window": "epoch-2"},
    ]
    backward = list(reversed(forward))
    shuffled = [forward[3], forward[0], forward[4], forward[2], forward[1]]
    first = monitorEmissionConcentration(forward, thresholds=THREE_TIERS)
    assert monitorEmissionConcentration(backward, thresholds=THREE_TIERS) == first
    assert monitorEmissionConcentration(shuffled, thresholds=THREE_TIERS) == first
    assert first


def test_repeated_calls_are_deterministic():
    observations = [
        {"netuid": i, "emission": 7, "window": "w"} for i in range(1, 6)
    ] + [{"netuid": 9, "emission": 30, "window": "w"}]
    first = monitorEmissionConcentration(observations, thresholds=TWO_TIERS)
    second = monitorEmissionConcentration(observations, thresholds=TWO_TIERS)
    assert first == second
    assert first


def test_inputs_are_not_mutated_and_mappings_may_be_read_only():
    observations = [
        {"netuid": 1, "emission": Decimal("60"), "window": "w"},
        {"netuid": 2, "emission": Decimal("40"), "window": "w"},
    ]
    thresholds = {"warning": Decimal("0.2"), "critical": Decimal("0.4")}
    observations_before = [dict(o) for o in observations]
    thresholds_before = dict(thresholds)
    monitorEmissionConcentration(observations, thresholds=thresholds)
    assert [dict(o) for o in observations] == observations_before
    assert thresholds == thresholds_before

    frozen_observations = [MappingProxyType(o) for o in observations]
    frozen_thresholds = MappingProxyType(thresholds)
    assert summary(
        monitorEmissionConcentration(frozen_observations, thresholds=frozen_thresholds)
    ) == [
        ("w", 1, "critical", Decimal("0.6000")),
        ("w", 2, "critical", Decimal("0.4000")),
    ]


def test_result_does_not_depend_on_caller_decimal_context():
    observations = [
        {"netuid": 1, "emission": Decimal("1"), "window": "w"},
        {"netuid": 2, "emission": Decimal("1"), "window": "w"},
        {"netuid": 3, "emission": Decimal("1"), "window": "w"},
    ]
    thresholds = {"warning": Decimal("0.3"), "critical": Decimal("0.5")}
    expected = monitorEmissionConcentration(observations, thresholds=thresholds)
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.Emax = 5
        ctx.Emin = -5
        assert monitorEmissionConcentration(observations, thresholds=thresholds) == expected
    with localcontext() as ctx:
        ctx.prec = 80
        assert monitorEmissionConcentration(observations, thresholds=thresholds) == expected
    # A caller that traps InvalidOperation must not change the error type.
    with localcontext() as ctx:
        ctx.traps[InvalidOperation] = True
        with pytest.raises(ValueError):
            monitorEmissionConcentration([{"netuid": 1, "emission": "not-a-number", "window": "w"}])
        with pytest.raises(ValueError):
            monitorEmissionConcentration(
                observations, thresholds={**thresholds, "critical": "NaN"}
            )


def test_repeated_observations_sum_exactly_under_any_caller_context():
    observations = [
        {"netuid": 1, "emission": Decimal("1.0000000001"), "window": "w"},
        {"netuid": 1, "emission": Decimal("1.0000000001"), "window": "w"},
        {"netuid": 2, "emission": Decimal("1"), "window": "w"},
    ]
    thresholds = {"warning": "0.2", "critical": "0.4"}
    expected = monitorEmissionConcentration(observations, thresholds=thresholds)
    assert expected[0].emission == Decimal("2.0000000002")
    assert expected[0].total_emission == Decimal("3.0000000002")
    with localcontext() as ctx:
        ctx.prec = 5
        assert monitorEmissionConcentration(observations, thresholds=thresholds) == expected


def test_very_small_and_very_large_amounts_keep_their_ratio():
    thresholds = {"warning": Decimal("0.2"), "critical": Decimal("0.4")}
    tiny = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": Decimal("1e-500"), "window": "w"},
            {"netuid": 2, "emission": Decimal("1e-500"), "window": "w"},
            {"netuid": 3, "emission": Decimal("2e-500"), "window": "w"},
        ],
        thresholds=thresholds,
    )
    assert summary(tiny) == [
        ("w", 3, "critical", Decimal("0.5000")),
        ("w", 1, "warning", Decimal("0.2500")),
        ("w", 2, "warning", Decimal("0.2500")),
    ]
    huge = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": Decimal("1e500"), "window": "w"},
            {"netuid": 2, "emission": Decimal("1e500"), "window": "w"},
            {"netuid": 3, "emission": Decimal("2e500"), "window": "w"},
        ],
        thresholds=thresholds,
    )
    assert summary(huge) == summary(tiny)


def test_high_precision_threshold_compares_without_display_rounding():
    observations = [
        {"netuid": 1, "emission": 1, "window": "w"},
        {"netuid": 2, "emission": 1, "window": "w"},
        {"netuid": 3, "emission": 1, "window": "w"},
    ]
    above = {"warning": Decimal("0.33334"), "critical": Decimal("0.9")}
    at = {"warning": Decimal("0.33333"), "critical": Decimal("0.9")}
    assert monitorEmissionConcentration(observations, thresholds=above) == []
    assert summary(monitorEmissionConcentration(observations, thresholds=at)) == [
        ("w", 1, "warning", Decimal("0.3333")),
        ("w", 2, "warning", Decimal("0.3333")),
        ("w", 3, "warning", Decimal("0.3333")),
    ]


# --------------------------------------------------------------------------
# Option handling
# --------------------------------------------------------------------------


def test_options_mapping_and_keywords_are_equivalent():
    observations = [
        {"netuid": 1, "emission": 70, "window": "a"},
        {"netuid": 2, "emission": 30, "window": "a"},
        {"netuid": 3, "emission": 90, "window": "b"},
    ]
    by_mapping = monitorEmissionConcentration(observations, options={"thresholds": TWO_TIERS})
    by_keywords = monitorEmissionConcentration(observations, thresholds=TWO_TIERS)
    assert by_mapping == by_keywords
    assert summary(by_keywords) == [
        ("a", 1, "critical", Decimal("0.7000")),
        ("a", 2, "warning", Decimal("0.3000")),
        ("b", 3, "critical", Decimal("1.0000")),
    ]


def test_window_option_limits_the_monitor_to_one_window():
    observations = [
        {"netuid": 1, "emission": 90, "window": "a"},
        {"netuid": 2, "emission": 10, "window": "a"},
        {"netuid": 3, "emission": 100, "window": "b"},
    ]
    assert summary(monitorEmissionConcentration(observations, window="a")) == [
        ("a", 1, "severe", Decimal("0.9000")),
        ("a", 2, "warning", Decimal("0.1000")),
    ]
    # The same window named by the numeric label of a numeric window.
    numeric = [
        {"netuid": 1, "emission": 100, "window": 7},
        {"netuid": 2, "emission": 100, "window": 8},
    ]
    assert windows(monitorEmissionConcentration(numeric, window="7")) == ["7"]
    # A window that is not present yields no alerts.
    assert monitorEmissionConcentration(observations, window="missing") == []


def test_include_windows_option_keeps_only_the_named_windows():
    observations = [
        {"netuid": 1, "emission": 100, "window": "a"},
        {"netuid": 2, "emission": 100, "window": "b"},
        {"netuid": 3, "emission": 100, "window": "c"},
    ]
    assert windows(monitorEmissionConcentration(observations, include_windows=["a", "c"])) == ["a", "c"]
    # The "windows" alias is accepted.
    assert windows(monitorEmissionConcentration(observations, windows=("b",))) == ["b"]
    assert monitorEmissionConcentration(observations, include_windows=[]) == []


def test_exclude_windows_option_skips_the_named_windows():
    observations = [
        {"netuid": 1, "emission": 100, "window": "a"},
        {"netuid": 2, "emission": 100, "window": "b"},
    ]
    assert windows(monitorEmissionConcentration(observations, exclude_windows={"a"})) == ["b"]
    assert monitorEmissionConcentration(observations, exclude_windows=["a", "b"]) == []


def test_keyword_arguments_win_over_the_options_mapping():
    observations = [
        {"netuid": 1, "emission": 100, "window": "a"},
        {"netuid": 2, "emission": 100, "window": "b"},
    ]
    assert windows(
        monitorEmissionConcentration(observations, {"window": "a"}, window="b")
    ) == ["b"]


def test_thresholds_accept_ints_floats_and_strings():
    observations = [
        {"netuid": 1, "emission": 70, "window": "w"},
        {"netuid": 2, "emission": 30, "window": "w"},
    ]
    thresholds = {"WARNING": "0.2", " critical ": 0.6}
    alerts = monitorEmissionConcentration(observations, thresholds=thresholds)
    assert summary(alerts) == [
        ("w", 1, "critical", Decimal("0.7000")),
        ("w", 2, "warning", Decimal("0.3000")),
    ]
    assert alerts[0].threshold == Decimal("0.6")
    assert alerts[1].threshold == Decimal("0.2")


def test_none_thresholds_select_the_defaults():
    observations = [{"netuid": 1, "emission": 3, "window": "w"}, {"netuid": 2, "emission": 1, "window": "w"}]
    assert monitorEmissionConcentration(observations, thresholds=None) == (
        monitorEmissionConcentration(observations)
    )


def test_unknown_option_is_rejected():
    observations = [{"netuid": 1, "emission": 1, "window": "w"}]
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, bogus=1)
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, {"bogus": 1})
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, options={"thresholds": TWO_TIERS}, extra=2)


def test_non_mapping_options_are_rejected():
    observations = [{"netuid": 1, "emission": 1, "window": "w"}]
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, options="thresholds=0.2")
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, options=[("thresholds", TWO_TIERS)])
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, options=42)
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, {1: TWO_TIERS})


def test_conflicting_option_aliases_are_rejected():
    observations = [{"netuid": 1, "emission": 1, "window": "w"}]
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, windows=["a"], include_windows=["a"])


def test_non_mapping_thresholds_are_rejected():
    observations = [{"netuid": 1, "emission": 1, "window": "w"}]
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, thresholds="warning=0.1,critical=0.2")
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, thresholds=[("warning", "0.1")])
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, thresholds=42)


@pytest.mark.parametrize(
    "thresholds",
    [
        {"warning": Decimal("0.1")},
        {"critical": Decimal("0.2")},
        {},
        {"warning": Decimal("0.1"), "severe": Decimal("0.5")},
        {
            "warning": Decimal("0.1"),
            "critical": Decimal("0.2"),
            "severe": Decimal("0.5"),
            "info": Decimal("0.9"),
        },
        {"warning": Decimal("0.2"), "critical": Decimal("0.2")},
        {"warning": Decimal("0.3"), "critical": Decimal("0.2")},
    ],
)
def test_invalid_thresholds_are_rejected(thresholds):
    with pytest.raises(ValueError):
        monitorEmissionConcentration(
            [{"netuid": 1, "emission": 1, "window": "w"}], thresholds=thresholds
        )


@pytest.mark.parametrize(
    "bad",
    ["0", "0.0", "-0.1", "1.0001", "2", "NaN", "Infinity", True, None, [0.1], "abc"],
)
def test_threshold_values_must_be_fractions_in_unit_interval(bad):
    with pytest.raises((TypeError, ValueError)):
        monitorEmissionConcentration(
            [{"netuid": 1, "emission": 1, "window": "w"}],
            thresholds={"warning": bad, "critical": Decimal("0.5")},
        )


def test_thresholds_are_validated_before_the_observations():
    with pytest.raises(ValueError):
        monitorEmissionConcentration(
            [{"netuid": 1, "emission": 1, "window": "w"}],
            thresholds={"warning": Decimal("0.5"), "critical": Decimal("0.5")},
        )
    # Invalid thresholds fail even when the observations would yield no alerts.
    with pytest.raises(ValueError):
        monitorEmissionConcentration([], thresholds={"warning": "0.1"})
    with pytest.raises(ValueError):
        monitorEmissionConcentration(42, thresholds={"warning": "0.1"})


def test_window_filters_reject_malformed_values():
    observations = [{"netuid": 1, "emission": 1, "window": "w"}]
    for bad in ("abc", b"abc", 5, None, {"w": 1}):
        with pytest.raises(TypeError):
            monitorEmissionConcentration(observations, include_windows=bad)
        with pytest.raises(TypeError):
            monitorEmissionConcentration(observations, exclude_windows=bad)
    for bad in ("", "  ", -1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            monitorEmissionConcentration(observations, include_windows=[bad])
    with pytest.raises(TypeError):
        monitorEmissionConcentration(observations, window=None)
    for bad in ("", "  ", True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            monitorEmissionConcentration(observations, window=bad)


# --------------------------------------------------------------------------
# Observation validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 42, "abc", b"abc", {1: 2}])
def test_non_iterable_or_text_observations_are_rejected(bad):
    with pytest.raises(TypeError):
        monitorEmissionConcentration(bad)


@pytest.mark.parametrize("bad", [1, 1.5, None, ["x"], object()])
def test_observation_items_of_the_wrong_type_are_rejected(bad):
    with pytest.raises(TypeError):
        monitorEmissionConcentration([bad])


@pytest.mark.parametrize("bad", [1.5, 0.5, True, False, None, [1], {"a": 1}, b"1", object()])
def test_emissions_reject_floats_bools_and_non_numbers(bad):
    with pytest.raises(TypeError):
        monitorEmissionConcentration([{"netuid": 1, "emission": bad, "window": "w"}])


@pytest.mark.parametrize("bad", [-1, "-0.0001", "NaN", "sNaN", "Infinity", "-Infinity", "abc", ""])
def test_emissions_reject_invalid_decimals(bad):
    with pytest.raises(ValueError):
        monitorEmissionConcentration([{"netuid": 1, "emission": bad, "window": "w"}])


@pytest.mark.parametrize("bad_netuid", [-1, True, 1.0, None, "abc", "-2", "1.5", "", "  ", b"1", (1,)])
def test_netuids_reject_bad_values(bad_netuid):
    with pytest.raises((TypeError, ValueError)):
        monitorEmissionConcentration([{"netuid": bad_netuid, "emission": 1, "window": "w"}])


@pytest.mark.parametrize(
    "record",
    [
        {"netuid": 1},
        {"emission": 1},
        {"window": "w"},
        {"netuid": 1, "window": "w"},
    ],
)
def test_observations_missing_required_fields_are_rejected(record):
    with pytest.raises(ValueError):
        monitorEmissionConcentration([record])


@pytest.mark.parametrize("bad_window", ["", "   ", True, False, 1.5, [1], object()])
def test_observation_window_labels_reject_bad_values(bad_window):
    with pytest.raises((TypeError, ValueError)):
        monitorEmissionConcentration([{"netuid": 1, "emission": 1, "window": bad_window}])


def test_a_none_window_falls_back_to_the_block_or_the_default_window():
    with_block = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 100, "window": None, "block": 9}]
    )
    assert summary(with_block) == [("9", 1, "severe", Decimal("1.0000"))]
    without_block = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 100, "window": None}]
    )
    assert summary(without_block) == [(DEFAULT_WINDOW, 1, "severe", Decimal("1.0000"))]


@pytest.mark.parametrize("bad_block", [-1, True, 1.5, "100", object()])
def test_observation_blocks_reject_bad_values(bad_block):
    with pytest.raises((TypeError, ValueError)):
        monitorEmissionConcentration([{"netuid": 1, "emission": 1, "block": bad_block}])


def test_block_is_ignored_when_window_is_present_and_validated_only_then():
    # A valid window takes precedence; the block number is not consulted.
    alerts = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 100, "window": "w", "block": -5}]
    )
    assert summary(alerts) == [("w", 1, "severe", Decimal("1.0000"))]


def test_emission_observation_records_are_validated_by_the_monitor():
    with pytest.raises(TypeError):
        monitorEmissionConcentration([EmissionObservation(True, 1)])
    with pytest.raises(ValueError):
        monitorEmissionConcentration([EmissionObservation(-1, 1)])
    with pytest.raises(TypeError):
        monitorEmissionConcentration([EmissionObservation(1, 0.5)])
    with pytest.raises(ValueError):
        monitorEmissionConcentration([EmissionObservation(1, "NaN")])
    with pytest.raises(ValueError):
        monitorEmissionConcentration([EmissionObservation(1, -1)])
    with pytest.raises(ValueError):
        monitorEmissionConcentration([EmissionObservation(1, 1, window="")])
    with pytest.raises(ValueError):
        monitorEmissionConcentration([EmissionObservation(1, 1, block=-1)])


# --------------------------------------------------------------------------
# Alert record
# --------------------------------------------------------------------------


def test_alert_is_frozen_and_equality_is_structural():
    alert = monitorEmissionConcentration(
        [{"netuid": 1, "emission": 3, "window": "w"}, {"netuid": 2, "emission": 1, "window": "w"}],
        thresholds=TWO_TIERS,
    )[0]
    with pytest.raises(FrozenInstanceError):
        alert.severity = "warning"  # type: ignore[misc]
    assert alert == ConcentrationAlert(
        window="w",
        netuid=1,
        severity="critical",
        share=Decimal("0.7500"),
        share_pct=Decimal("75.0000"),
        threshold=Decimal("0.40"),
        emission=Decimal(3),
        total_emission=Decimal(4),
        detail=(
            "Subnet 1 holds 75.0000% of emission in window 'w' "
            "(at or above the 40.0000% critical threshold)."
        ),
    )
    assert {alert} == {alert}
    assert Fraction(alert.share) == Fraction(3, 4)
    assert Fraction(alert.share_pct) == Fraction(75)


def test_alert_share_is_derived_from_the_window_total_not_the_network_total():
    alerts = monitorEmissionConcentration(
        [
            {"netuid": 1, "emission": 50, "window": "small"},
            {"netuid": 2, "emission": 50, "window": "small"},
            {"netuid": 1, "emission": 5000, "window": "large"},
            {"netuid": 3, "emission": 5000, "window": "large"},
        ],
        thresholds=TWO_TIERS,
    )
    assert summary(alerts) == [
        ("large", 1, "critical", Decimal("0.5000")),
        ("large", 3, "critical", Decimal("0.5000")),
        ("small", 1, "critical", Decimal("0.5000")),
        ("small", 2, "critical", Decimal("0.5000")),
    ]
    assert [a.total_emission for a in alerts] == [
        Decimal(10000),
        Decimal(10000),
        Decimal(100),
        Decimal(100),
    ]
