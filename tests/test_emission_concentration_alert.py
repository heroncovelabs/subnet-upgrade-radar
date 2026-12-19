from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.emission_concentration_alert import (
    DEFAULT_THRESHOLDS,
    MAX_THRESHOLD,
    SEVERITIES,
    SEVERITY_CRITICAL,
    SEVERITY_SEVERE,
    SEVERITY_WARNING,
    SHARE_DECIMALS,
    SHARE_QUANTUM,
    EmissionConcentrationAlert,
    EmissionShare,
    build_emission_concentration_alerts,
)

# 20% and 40% thresholds used throughout; the optional severe tier is at 70%.
TWO_TIERS = {
    SEVERITY_WARNING: Decimal("0.20"),
    SEVERITY_CRITICAL: Decimal("0.40"),
}
THREE_TIERS = {
    SEVERITY_WARNING: Decimal("0.20"),
    SEVERITY_CRITICAL: Decimal("0.40"),
    SEVERITY_SEVERE: Decimal("0.70"),
}


def netuids(alerts):
    return [alert.netuid for alert in alerts]


def summary(alerts):
    return [(alert.netuid, alert.severity, alert.share) for alert in alerts]


# --------------------------------------------------------------------------
# Constants and exported surface
# --------------------------------------------------------------------------


def test_public_constants():
    assert SEVERITIES == ("warning", "critical", "severe")
    assert SHARE_DECIMALS == 4
    assert SHARE_QUANTUM == Decimal("0.0001")
    assert MAX_THRESHOLD == Decimal(1)
    assert DEFAULT_THRESHOLDS == {
        "warning": Decimal("0.10"),
        "critical": Decimal("0.25"),
        "severe": Decimal("0.50"),
    }
    assert list(DEFAULT_THRESHOLDS) == list(SEVERITIES)


def test_default_thresholds_are_valid_and_inclusive():
    # Total 100, so each amount is also its own percentage.
    alerts = build_emission_concentration_alerts({1: 10, 2: 25, 3: 50, 4: 15})
    # 15 of 100 is 15%, which reaches warning but not critical.
    assert [a.severity for a in alerts] == ["severe", "critical", "warning", "warning"]
    assert alerts[0].threshold == Decimal("0.50")
    assert alerts[1].threshold == Decimal("0.25")
    assert alerts[2].threshold == Decimal("0.10")
    assert alerts[0].detail == (
        "Subnet 3 holds 50.0000% of total emission "
        "(at or above the 50.0000% severe threshold)."
    )
    # Nothing reaches the 10% default warning line here.
    assert build_emission_concentration_alerts({i: 1 for i in range(1, 21)}) == []


# --------------------------------------------------------------------------
# Happy paths
# --------------------------------------------------------------------------


def test_happy_path_alerts_are_full_records_tiered_and_ordered():
    shares = {1: 100, 2: 50, 3: 50, 4: 20, 5: 10}
    alerts = build_emission_concentration_alerts(shares, thresholds=THREE_TIERS)
    # Total 230: 100 -> 43.48% critical; 50 -> 21.74% warning; 20 -> 8.70% none.
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.4348")),
        (2, SEVERITY_WARNING, Decimal("0.2174")),
        (3, SEVERITY_WARNING, Decimal("0.2174")),
    ]
    assert 4 not in netuids(alerts) and 5 not in netuids(alerts)
    first = alerts[0]
    assert isinstance(first, EmissionConcentrationAlert)
    assert first.netuid == 1
    assert first.severity == "critical"
    assert first.share == Decimal("0.4348")
    assert first.share_pct == Decimal("43.4783")
    assert first.threshold == Decimal("0.40")
    assert first.emission == Decimal(100)
    assert isinstance(first.share, Decimal)
    assert isinstance(first.share_pct, Decimal)
    assert first.detail == (
        "Subnet 1 holds 43.4783% of total emission "
        "(at or above the 40.0000% critical threshold)."
    )


def test_dominant_subnet_reaches_the_severe_tier():
    alerts = build_emission_concentration_alerts({1: 700, 2: 200, 3: 100}, thresholds=THREE_TIERS)
    assert summary(alerts) == [
        (1, SEVERITY_SEVERE, Decimal("0.7000")),
        (2, SEVERITY_WARNING, Decimal("0.2000")),
    ]
    assert alerts[0].threshold == Decimal("0.70")
    assert alerts[0].detail == (
        "Subnet 1 holds 70.0000% of total emission "
        "(at or above the 70.0000% severe threshold)."
    )


def test_threshold_is_inclusive_at_exact_boundaries():
    # 4 of 20 is exactly 20%: it warns (the other 80% is critical).
    at_line = build_emission_concentration_alerts({1: 4, 2: 16}, thresholds=TWO_TIERS)
    assert summary(at_line) == [
        (2, SEVERITY_CRITICAL, Decimal("0.8000")),
        (1, SEVERITY_WARNING, Decimal("0.2000")),
    ]
    # A hair less than 20% stays silent, and a hair more is still warning.
    below = build_emission_concentration_alerts(
        {1: Decimal("3.999999999"), 2: Decimal("16.000000001")}, thresholds=TWO_TIERS
    )
    assert summary(below) == [(2, SEVERITY_CRITICAL, Decimal("0.8000"))]

    # 8 of 20 is exactly 40% and 12 of 20 is 60%: both are critical.
    assert summary(build_emission_concentration_alerts({1: 8, 2: 12}, thresholds=TWO_TIERS)) == [
        (2, SEVERITY_CRITICAL, Decimal("0.6000")),
        (1, SEVERITY_CRITICAL, Decimal("0.4000")),
    ]
    # 39 of 100 is below 40%: warning. 40 of 100 is critical.
    assert summary(build_emission_concentration_alerts({1: 39, 2: 61}, thresholds=TWO_TIERS)) == [
        (2, SEVERITY_CRITICAL, Decimal("0.6100")),
        (1, SEVERITY_WARNING, Decimal("0.3900")),
    ]
    assert summary(build_emission_concentration_alerts({1: 40, 2: 60}, thresholds=TWO_TIERS)) == [
        (2, SEVERITY_CRITICAL, Decimal("0.6000")),
        (1, SEVERITY_CRITICAL, Decimal("0.4000")),
    ]


@pytest.mark.parametrize(
    "records, expected",
    [
        ([EmissionShare(7, Decimal("0.1999")), EmissionShare(8, Decimal("0.8001"))], None),
        ([EmissionShare(7, Decimal("0.2")), EmissionShare(8, Decimal("0.8"))], SEVERITY_WARNING),
        ([EmissionShare(7, Decimal("0.3999")), EmissionShare(8, Decimal("0.6001"))], SEVERITY_WARNING),
        ([EmissionShare(7, Decimal("0.4")), EmissionShare(8, Decimal("0.6"))], SEVERITY_CRITICAL),
        ([EmissionShare(7, Decimal("0.6999")), EmissionShare(8, Decimal("0.3001"))], SEVERITY_CRITICAL),
        ([EmissionShare(7, Decimal("0.7")), EmissionShare(8, Decimal("0.3"))], SEVERITY_SEVERE),
        ([EmissionShare(7, Decimal("1"))], SEVERITY_SEVERE),
    ],
)
def test_three_tier_escalation_boundaries(records, expected):
    alerts = build_emission_concentration_alerts(records, thresholds=THREE_TIERS)
    found = [a.severity for a in alerts if a.netuid == 7]
    assert found == ([] if expected is None else [expected])


def test_share_below_the_first_threshold_is_never_reported():
    alerts = build_emission_concentration_alerts(
        [EmissionShare(7, Decimal("0.1999")), EmissionShare(8, Decimal("0.8001"))],
        thresholds=THREE_TIERS,
    )
    assert all(a.netuid != 7 for a in alerts)
    assert summary(alerts) == [(8, SEVERITY_SEVERE, Decimal("0.8001"))]


def test_severe_tier_is_optional():
    shares = {1: 80, 2: 20}
    capped = build_emission_concentration_alerts(shares, thresholds=TWO_TIERS)
    assert summary(capped) == [
        (1, SEVERITY_CRITICAL, Decimal("0.8000")),
        (2, SEVERITY_WARNING, Decimal("0.2000")),
    ]
    escalated = build_emission_concentration_alerts(shares, thresholds=THREE_TIERS)
    assert summary(escalated) == [
        (1, SEVERITY_SEVERE, Decimal("0.8000")),
        (2, SEVERITY_WARNING, Decimal("0.2000")),
    ]


def test_lone_subnet_holds_everything_and_gets_highest_tier():
    assert summary(build_emission_concentration_alerts({0: 1}, thresholds=TWO_TIERS)) == [
        (0, SEVERITY_CRITICAL, Decimal("1.0000"))
    ]
    assert summary(build_emission_concentration_alerts({0: "1"}, thresholds=THREE_TIERS)) == [
        (0, SEVERITY_SEVERE, Decimal("1.0000"))
    ]
    # A one-subnet snapshot always holds the whole emission, so even a
    # threshold map whose tiers sit at the top of the range reports it.
    dense = {SEVERITY_WARNING: Decimal("0.25"), SEVERITY_CRITICAL: Decimal("0.5"), SEVERITY_SEVERE: Decimal("0.9")}
    assert summary(build_emission_concentration_alerts({4: "10"}, thresholds=dense)) == [
        (4, SEVERITY_SEVERE, Decimal("1.0000"))
    ]


def test_int_decimal_and_string_amounts_are_equivalent():
    from_int = build_emission_concentration_alerts({1: 70, 2: 30}, thresholds=TWO_TIERS)
    from_str = build_emission_concentration_alerts({"1": "70", "2": "30.000"}, thresholds=TWO_TIERS)
    from_decimal = build_emission_concentration_alerts(
        {1: Decimal("70"), 2: Decimal("30")}, thresholds=TWO_TIERS
    )
    assert from_int == from_str == from_decimal
    assert summary(from_int) == [
        (1, SEVERITY_CRITICAL, Decimal("0.7000")),
        (2, SEVERITY_WARNING, Decimal("0.3000")),
    ]
    assert isinstance(from_int[0].share, Decimal)
    assert isinstance(from_str[0].share_pct, Decimal)
    assert isinstance(from_str[0].emission, Decimal)


def test_third_shares_round_half_even_for_display_and_tie_on_netuid():
    alerts = build_emission_concentration_alerts(
        {1: 1, 2: 1, 3: 1},
        thresholds={SEVERITY_WARNING: Decimal("0.3"), SEVERITY_CRITICAL: Decimal("0.5")},
    )
    assert summary(alerts) == [
        (1, SEVERITY_WARNING, Decimal("0.3333")),
        (2, SEVERITY_WARNING, Decimal("0.3333")),
        (3, SEVERITY_WARNING, Decimal("0.3333")),
    ]
    assert alerts[0].share_pct == Decimal("33.3333")
    # The rounded display values are equal and the netuid breaks the tie.
    assert alerts[0].share == alerts[1].share == alerts[2].share


def test_display_rounding_is_half_to_even():
    # 1 of 6400 is exactly 0.00015625, halfway between 0.0001 and 0.0002, and
    # rounds to the even neighbour 0.0002.
    tiny = build_emission_concentration_alerts(
        {1: 1, 2: 6399},
        thresholds={SEVERITY_WARNING: Decimal("0.0001"), SEVERITY_CRITICAL: Decimal("0.999")},
    )
    # The dominant 6399/6400 subnet is reported first at 0.9998.
    assert [(a.netuid, a.severity, a.share) for a in tiny] == [
        (2, SEVERITY_CRITICAL, Decimal("0.9998")),
        (1, SEVERITY_WARNING, Decimal("0.0002")),
    ]
    assert tiny[1].share_pct == Decimal("0.0156")

    # 1 of 64000 is 0.000015625, halfway at the fifth place; it rounds to the
    # even neighbour 0.0000, so the subnet is still flagged but displays zero.
    tie = build_emission_concentration_alerts(
        {1: 1, 2: 63999},
        thresholds={SEVERITY_WARNING: Decimal("0.00001"), SEVERITY_CRITICAL: Decimal("0.999")},
    )
    assert [(a.netuid, a.severity, a.share) for a in tie] == [
        (2, SEVERITY_CRITICAL, Decimal("1.0000")),
        (1, SEVERITY_WARNING, Decimal("0.0000")),
    ]


def test_zero_total_emissions_yield_no_alerts():
    assert build_emission_concentration_alerts(
        {1: 0, 2: Decimal(0), "3": "0"}, thresholds=TWO_TIERS
    ) == []
    assert build_emission_concentration_alerts({}, thresholds=TWO_TIERS) == []
    assert build_emission_concentration_alerts([], thresholds=TWO_TIERS) == []
    assert build_emission_concentration_alerts(
        [EmissionShare(1, 0), EmissionShare(2, 0)], thresholds=TWO_TIERS
    ) == []


# --------------------------------------------------------------------------
# Determinism and ordering
# --------------------------------------------------------------------------


def test_order_is_severity_then_share_descending_then_netuid_ascending():
    # Total 195: 70 -> 35.90% warning, 50 -> 25.64% warning; the rest is lower.
    shares = {9: 25, 4: 25, 7: 50, 1: 10, 6: 70, 8: 15}
    alerts = build_emission_concentration_alerts(shares, thresholds=TWO_TIERS)
    assert summary(alerts) == [
        (6, SEVERITY_WARNING, Decimal("0.3590")),
        (7, SEVERITY_WARNING, Decimal("0.2564")),
    ]
    assert 1 not in netuids(alerts) and 9 not in netuids(alerts)
    ordered_shares = {1: 70, 2: 50, 3: 50, 4: 20, 5: 10}
    ordered = build_emission_concentration_alerts(ordered_shares, thresholds=TWO_TIERS)
    # Total 200: 70 -> 35% warning; 50 x2 -> 25% warning; 20 -> 10% none.
    assert netuids(ordered) == [1, 2, 3]
    assert ordered[1].share == ordered[2].share == Decimal("0.2500")
    ranks = [SEVERITIES.index(alert.severity) for alert in alerts]
    assert ranks == sorted(ranks)

    # Equal shares are broken by ascending netuid, whatever the input order.
    ties = build_emission_concentration_alerts({5: 30, 2: 30, 4: 40}, thresholds=TWO_TIERS)
    assert summary(ties) == [
        (4, SEVERITY_CRITICAL, Decimal("0.4000")),
        (2, SEVERITY_WARNING, Decimal("0.3000")),
        (5, SEVERITY_WARNING, Decimal("0.3000")),
    ]


def test_order_places_severe_first_and_by_share_within_a_tier():
    alerts = build_emission_concentration_alerts({1: 29, 2: 71}, thresholds=THREE_TIERS)
    assert summary(alerts) == [
        (2, SEVERITY_SEVERE, Decimal("0.7100")),
        (1, SEVERITY_WARNING, Decimal("0.2900")),
    ]
    ordered = build_emission_concentration_alerts(
        {3: 50, 1: 22, 2: 28}, thresholds=TWO_TIERS
    )
    # 100 total: all three warn; ordered by share 0.50, 0.28, 0.22.
    assert netuids(ordered) == [3, 2, 1]


def test_ties_are_broken_by_exact_share_before_display_rounding():
    # 0.20001 and 0.20004 round to the same display value; exact share decides.
    exact = build_emission_concentration_alerts(
        [
            EmissionShare(1, Decimal("0.20001")),
            EmissionShare(2, Decimal("0.20004")),
            EmissionShare(3, Decimal("0.19995")),
            EmissionShare(4, Decimal("0.4000")),
        ],
        thresholds={"warning": Decimal("0.15"), "critical": Decimal("0.6")},
    )
    assert netuids(exact) == [4, 2, 1, 3]
    assert exact[1].share == exact[2].share == Decimal("0.2000")
    # 0.19995 rounds to 0.2000 as well but is strictly smaller than 0.20001.
    assert exact[3].share == Decimal("0.2000")


def test_output_is_independent_of_input_mapping_order():
    forward = {1: 60, 2: 30, 3: 10, 4: 5, 5: 5}
    backward = dict(reversed(list(forward.items())))
    shuffled = {3: 10, 5: 5, 1: 60, 4: 5, 2: 30}
    first = build_emission_concentration_alerts(forward, thresholds=THREE_TIERS)
    assert build_emission_concentration_alerts(backward, thresholds=THREE_TIERS) == first
    assert build_emission_concentration_alerts(shuffled, thresholds=THREE_TIERS) == first


def test_record_order_in_the_iterable_does_not_matter():
    records = [
        EmissionShare(1, Decimal("0.25")),
        EmissionShare(2, Decimal("0.25")),
        EmissionShare(3, Decimal("0.5")),
    ]
    first = build_emission_concentration_alerts(records, thresholds=TWO_TIERS)
    assert build_emission_concentration_alerts(list(reversed(records)), thresholds=TWO_TIERS) == first
    assert summary(first) == [
        (3, SEVERITY_CRITICAL, Decimal("0.5000")),
        (1, SEVERITY_WARNING, Decimal("0.2500")),
        (2, SEVERITY_WARNING, Decimal("0.2500")),
    ]


def test_repeated_calls_are_deterministic():
    shares = {1: 7, 2: 7, 3: 7, 4: 7, 5: 2}
    first = build_emission_concentration_alerts(shares, thresholds=TWO_TIERS)
    second = build_emission_concentration_alerts(shares, thresholds=TWO_TIERS)
    assert first == second
    assert first


def test_inputs_are_not_mutated():
    snapshot = {1: Decimal("60"), 2: Decimal("40")}
    thresholds = {SEVERITY_WARNING: Decimal("0.2"), SEVERITY_CRITICAL: Decimal("0.4")}
    snapshot_before = dict(snapshot)
    thresholds_before = dict(thresholds)
    build_emission_concentration_alerts(snapshot, thresholds=thresholds)
    assert snapshot == snapshot_before
    assert thresholds == thresholds_before

    frozen_snapshot = MappingProxyType({1: 60, 2: 40})
    frozen_thresholds = MappingProxyType(thresholds)
    assert summary(
        build_emission_concentration_alerts(frozen_snapshot, thresholds=frozen_thresholds)
    ) == [
        (1, SEVERITY_CRITICAL, Decimal("0.6000")),
        (2, SEVERITY_CRITICAL, Decimal("0.4000")),
    ]

    records = [EmissionShare(1, Decimal("0.6")), EmissionShare(2, Decimal("0.4"))]
    records_before = list(records)
    build_emission_concentration_alerts(records, thresholds=thresholds)
    assert records == records_before


def test_result_does_not_depend_on_caller_decimal_context():
    shares = {1: Decimal("1"), 2: Decimal("1"), 3: Decimal("1")}
    thresholds = {SEVERITY_WARNING: Decimal("0.3"), SEVERITY_CRITICAL: Decimal("0.5")}
    expected = build_emission_concentration_alerts(shares, thresholds=thresholds)
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.Emax = 5
        ctx.Emin = -5
        assert build_emission_concentration_alerts(shares, thresholds=thresholds) == expected

    with localcontext() as ctx:
        ctx.prec = 80
        assert build_emission_concentration_alerts(shares, thresholds=thresholds) == expected

    # A caller that traps InvalidOperation must not break malformed-input
    # validation or change the error type.
    with localcontext() as ctx:
        ctx.traps[InvalidOperation] = True
        with pytest.raises(ValueError):
            build_emission_concentration_alerts({1: "not-a-number"}, thresholds=thresholds)
        with pytest.raises(ValueError):
            build_emission_concentration_alerts(shares, thresholds={**thresholds, "critical": "NaN"})


def test_very_small_and_very_large_amounts_keep_their_ratio():
    thresholds = {SEVERITY_WARNING: Decimal("0.2"), SEVERITY_CRITICAL: Decimal("0.4")}
    tiny = build_emission_concentration_alerts(
        {1: Decimal("1e-500"), 2: Decimal("1e-500"), 3: Decimal("2e-500")},
        thresholds=thresholds,
    )
    assert summary(tiny) == [
        (3, SEVERITY_CRITICAL, Decimal("0.5000")),
        (1, SEVERITY_WARNING, Decimal("0.2500")),
        (2, SEVERITY_WARNING, Decimal("0.2500")),
    ]

    huge = build_emission_concentration_alerts(
        {1: Decimal("1e500"), 2: Decimal("1e500"), 3: Decimal("2e500")},
        thresholds=thresholds,
    )
    assert summary(huge) == [
        (3, SEVERITY_CRITICAL, Decimal("0.5000")),
        (1, SEVERITY_WARNING, Decimal("0.2500")),
        (2, SEVERITY_WARNING, Decimal("0.2500")),
    ]


def test_high_precision_threshold_compares_without_display_rounding():
    # Mapping amounts 1, 1 and 1 give each subnet exactly 1/3 of the total.
    records = {1: 1, 2: 1, 3: 1}
    above = {SEVERITY_WARNING: Decimal("0.33334"), SEVERITY_CRITICAL: Decimal("0.9")}
    at = {SEVERITY_WARNING: Decimal("0.33333"), SEVERITY_CRITICAL: Decimal("0.9")}
    # 1/3 < 0.33334 so nothing reaches the warning line.
    assert build_emission_concentration_alerts(records, thresholds=above) == []
    # 1/3 >= 0.33333 so it reaches the warning line even though it displays 0.3333.
    assert summary(build_emission_concentration_alerts(records, thresholds=at)) == [
        (1, SEVERITY_WARNING, Decimal("0.3333")),
        (2, SEVERITY_WARNING, Decimal("0.3333")),
        (3, SEVERITY_WARNING, Decimal("0.3333")),
    ]


# --------------------------------------------------------------------------
# EmissionShare records
# --------------------------------------------------------------------------


def test_emission_share_is_a_plain_record():
    share = EmissionShare(netuid="7", share="0.25")
    assert share.netuid == "7"
    assert share.share == "0.25"
    assert share.emission is None
    assert share == EmissionShare("7", "0.25", None)
    assert EmissionShare(3, 1, 123).emission == 123


def test_emission_share_equality_uses_field_values():
    assert EmissionShare(1, "0.5") == EmissionShare(1, "0.5")
    assert EmissionShare(1, "0.5") != EmissionShare(2, "0.5")
    assert EmissionShare(1, Decimal("0.5")) == EmissionShare(1, Decimal("0.50"))


def test_emission_share_is_frozen_and_hashable():
    share = EmissionShare(1, Decimal("0.5"))
    with pytest.raises(Exception):
        share.share = Decimal("0.6")  # type: ignore[misc]
    assert {share, EmissionShare(1, Decimal("0.5000"))} == {share}
    assert share != EmissionShare(1, Decimal("0.6"))


def test_builder_accepts_emission_share_records_and_normalizes_them():
    records = [
        EmissionShare(1, Decimal("0.4")),
        EmissionShare(2, Decimal("0.1")),
        EmissionShare(3, Decimal("0.3")),
        EmissionShare(4, Decimal("0.2")),
    ]
    alerts = build_emission_concentration_alerts(records, thresholds=TWO_TIERS)
    # Sum is 1.0, so the shares are unchanged: 0.4 critical, 0.3 and 0.2 warning.
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.4000")),
        (3, SEVERITY_WARNING, Decimal("0.3000")),
        (4, SEVERITY_WARNING, Decimal("0.2000")),
    ]
    assert alerts[0].emission is None
    assert all(isinstance(a.share, Decimal) for a in alerts)


def test_builder_accepts_mapping_records_with_optional_emission():
    alerts = build_emission_concentration_alerts(
        [
            {"netuid": 1, "share": Decimal("0.6"), "emission": 600},
            {"netuid": "2", "share": "0.4"},
        ],
        thresholds={SEVERITY_WARNING: Decimal("0.3"), SEVERITY_CRITICAL: Decimal("0.5")},
    )
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.6000")),
        (2, SEVERITY_WARNING, Decimal("0.4000")),
    ]
    assert alerts[0].emission == Decimal(600)
    assert alerts[1].emission is None


def test_builder_accepts_generators_and_tuples_of_shares():
    generator = (EmissionShare(i, Decimal(share)) for i, share in ((1, "0.5"), (2, "0.5")))
    assert summary(build_emission_concentration_alerts(generator, thresholds=TWO_TIERS)) == [
        (1, SEVERITY_CRITICAL, Decimal("0.5000")),
        (2, SEVERITY_CRITICAL, Decimal("0.5000")),
    ]
    as_tuple = (EmissionShare(3, Decimal("0.75")), EmissionShare(4, Decimal("0.25")))
    assert summary(build_emission_concentration_alerts(as_tuple, thresholds=TWO_TIERS)) == [
        (3, SEVERITY_CRITICAL, Decimal("0.7500")),
        (4, SEVERITY_WARNING, Decimal("0.2500")),
    ]


def test_supplied_shares_summing_above_one_are_still_normalized():
    # Two records each claim 0.6 of the total; normalized by their sum (1.2)
    # each holds exactly half.
    alerts = build_emission_concentration_alerts(
        [EmissionShare(1, Decimal("0.6")), EmissionShare(2, Decimal("0.6"))],
        thresholds={SEVERITY_WARNING: Decimal("0.25"), SEVERITY_CRITICAL: Decimal("0.5")},
    )
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.5000")),
        (2, SEVERITY_CRITICAL, Decimal("0.5000")),
    ]


def test_supplied_shares_are_normalized_to_their_own_total():
    # These shares sum to 0.90; relative to their total each 0.45 is exactly half.
    alerts = build_emission_concentration_alerts(
        [EmissionShare(1, Decimal("0.45")), EmissionShare(2, Decimal("0.45"))],
        thresholds={SEVERITY_WARNING: Decimal("0.25"), SEVERITY_CRITICAL: Decimal("0.5")},
    )
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.5000")),
        (2, SEVERITY_CRITICAL, Decimal("0.5000")),
    ]


def test_emission_on_a_record_is_reported_but_does_not_affect_tiering():
    alerts = build_emission_concentration_alerts(
        [EmissionShare(1, Decimal("0.3"), Decimal(1)), EmissionShare(2, Decimal("0.7"), Decimal(1))],
        thresholds=TWO_TIERS,
    )
    # The supplied shares (not the emissions) decide: 0.3 warns, 0.7 is critical.
    assert summary(alerts) == [
        (2, SEVERITY_CRITICAL, Decimal("0.7000")),
        (1, SEVERITY_WARNING, Decimal("0.3000")),
    ]
    assert [a.emission for a in alerts] == [Decimal(1), Decimal(1)]


def test_records_are_validated_by_the_builder():
    with pytest.raises(ValueError):
        build_emission_concentration_alerts([EmissionShare(1, Decimal("1.5"))], thresholds=TWO_TIERS)
    with pytest.raises(ValueError):
        build_emission_concentration_alerts([EmissionShare(-1, Decimal("0.5"))], thresholds=TWO_TIERS)
    with pytest.raises(ValueError):
        build_emission_concentration_alerts(
            [EmissionShare(1, Decimal("0.5"), Decimal(-1))], thresholds=TWO_TIERS
        )
    with pytest.raises(TypeError):
        build_emission_concentration_alerts([EmissionShare(True, Decimal("0.5"))], thresholds=TWO_TIERS)
    with pytest.raises(TypeError):
        build_emission_concentration_alerts([EmissionShare(1, 0.5)], thresholds=TWO_TIERS)
    with pytest.raises(ValueError):
        build_emission_concentration_alerts([EmissionShare(1, "NaN")], thresholds=TWO_TIERS)


@pytest.mark.parametrize(
    "records",
    [
        [EmissionShare(1, Decimal("0.5")), EmissionShare(1, Decimal("0.5"))],
        [{"netuid": 1, "share": Decimal("0.5")}, {"netuid": "1", "share": "0.5"}],
        [{"netuid": 1, "share": Decimal("0.5")}, EmissionShare(1, Decimal("0.5"))],
    ],
)
def test_duplicate_netuids_in_records_are_rejected(records):
    with pytest.raises(ValueError):
        build_emission_concentration_alerts(records, thresholds=TWO_TIERS)


@pytest.mark.parametrize(
    "records",
    [
        [{"netuid": 1}],
        [{"share": Decimal("0.5")}],
        [{"netuid": 1, "share": Decimal("0.5"), "emission": -1}],
        [{"netuid": -1, "share": Decimal("0.5")}],
        [{"netuid": 1, "share": Decimal("0.5"), "emission": 1.5}],
        [{"netuid": 1, "share": Decimal("1.5")}],
        [{"netuid": 1, "share": "abc"}],
        [{"netuid": True, "share": "0.5"}],
    ],
)
def test_malformed_records_are_rejected(records):
    with pytest.raises((TypeError, ValueError)):
        build_emission_concentration_alerts(records, thresholds=TWO_TIERS)


@pytest.mark.parametrize("bad", [5, object(), "netuid", b"bytes"])
def test_text_and_scalars_are_rejected_as_share_records(bad):
    with pytest.raises(TypeError):
        build_emission_concentration_alerts(bad, thresholds=TWO_TIERS)


def test_non_iterable_snapshot_is_rejected():
    with pytest.raises(TypeError):
        build_emission_concentration_alerts(None, thresholds=TWO_TIERS)
    with pytest.raises(TypeError):
        build_emission_concentration_alerts(42, thresholds=TWO_TIERS)


def test_records_of_unknown_type_are_rejected():
    with pytest.raises(TypeError):
        build_emission_concentration_alerts([1, 2, 3], thresholds=TWO_TIERS)


# --------------------------------------------------------------------------
# Snapshot validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [1.5, 0.5, True, False, None, [1], {"a": 1}, b"1", object()])
def test_mapping_amounts_reject_floats_bools_and_non_numbers(bad):
    with pytest.raises(TypeError):
        build_emission_concentration_alerts({1: bad}, thresholds=TWO_TIERS)


@pytest.mark.parametrize("bad", [-1, "-0.0001", "NaN", "sNaN", "Infinity", "-Infinity", "abc", "", "1e"])
def test_mapping_amounts_reject_invalid_decimals(bad):
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({1: bad}, thresholds=TWO_TIERS)


@pytest.mark.parametrize("bad_key", [-1, True, 1.0, None, "abc", "-2", "1.5", "", "  ", b"1", (1,)])
def test_mapping_keys_reject_bad_netuids(bad_key):
    with pytest.raises((TypeError, ValueError)):
        build_emission_concentration_alerts({bad_key: 1}, thresholds=TWO_TIERS)


def test_digit_string_keys_are_accepted_and_trimmed():
    alerts = build_emission_concentration_alerts({" 1 ": 70, "2": 30}, thresholds=TWO_TIERS)
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.7000")),
        (2, SEVERITY_WARNING, Decimal("0.3000")),
    ]


def test_duplicate_netuids_after_key_normalization_are_rejected():
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({1: 10, "1": 10}, thresholds=TWO_TIERS)
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({"01": 10, "1": 10}, thresholds=TWO_TIERS)


def test_non_mapping_thresholds_are_rejected():
    with pytest.raises(TypeError):
        build_emission_concentration_alerts({1: 1}, thresholds="warning=0.1,critical=0.2")
    with pytest.raises(TypeError):
        build_emission_concentration_alerts(
            {1: 1}, thresholds=[("warning", "0.1"), ("critical", "0.2")]
        )
    with pytest.raises(TypeError):
        build_emission_concentration_alerts({1: 1}, thresholds=42)


def test_none_thresholds_select_the_defaults():
    assert build_emission_concentration_alerts({1: 3, 2: 1}, thresholds=None) == (
        build_emission_concentration_alerts({1: 3, 2: 1}, thresholds=DEFAULT_THRESHOLDS)
    )


def test_thresholds_default_to_the_documented_constants():
    with pytest.raises(TypeError):
        DEFAULT_THRESHOLDS["warning"] = Decimal("0.99")  # type: ignore[index]
    alerts = build_emission_concentration_alerts({1: 3, 2: 1})
    assert summary(alerts) == [
        (1, SEVERITY_SEVERE, Decimal("0.7500")),
        (2, SEVERITY_CRITICAL, Decimal("0.2500")),
    ]
    assert alerts[0].threshold == DEFAULT_THRESHOLDS["severe"]
    assert alerts[1].threshold == DEFAULT_THRESHOLDS["critical"]


@pytest.mark.parametrize(
    "thresholds",
    [
        {SEVERITY_WARNING: Decimal("0.1")},
        {SEVERITY_CRITICAL: Decimal("0.2")},
        {},
        {SEVERITY_WARNING: Decimal("0.1"), SEVERITY_SEVERE: Decimal("0.5")},
        {
            SEVERITY_WARNING: Decimal("0.1"),
            SEVERITY_CRITICAL: Decimal("0.2"),
            SEVERITY_SEVERE: Decimal("0.5"),
            "info": Decimal("0.9"),
        },
    ],
)
def test_thresholds_reject_missing_required_or_unknown_tiers(thresholds):
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({1: 1}, thresholds=thresholds)


@pytest.mark.parametrize(
    "thresholds",
    [
        {SEVERITY_WARNING: Decimal("0.2"), SEVERITY_CRITICAL: Decimal("0.2")},
        {SEVERITY_WARNING: Decimal("0.3"), SEVERITY_CRITICAL: Decimal("0.2")},
        {
            SEVERITY_WARNING: Decimal("0.2"),
            SEVERITY_CRITICAL: Decimal("0.4"),
            SEVERITY_SEVERE: Decimal("0.4"),
        },
        {
            SEVERITY_WARNING: Decimal("0.2"),
            SEVERITY_CRITICAL: Decimal("0.4"),
            SEVERITY_SEVERE: Decimal("0.3"),
        },
    ],
)
def test_thresholds_must_strictly_increase_with_severity(thresholds):
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({1: 1}, thresholds=thresholds)


@pytest.mark.parametrize(
    "bad",
    ["0", "0.0", "-0.1", "-1", "1.0001", "2", "NaN", "Infinity", True, None, [0.1], "abc"],
)
def test_threshold_values_must_be_fractions_in_unit_interval(bad):
    with pytest.raises((TypeError, ValueError)):
        build_emission_concentration_alerts(
            {1: 1}, thresholds={SEVERITY_WARNING: bad, SEVERITY_CRITICAL: Decimal("0.5")}
        )


def test_threshold_of_one_is_allowed_and_only_flags_a_monopoly():
    impossible = {SEVERITY_WARNING: Decimal("0.4"), SEVERITY_CRITICAL: Decimal("1")}
    # A single subnet holds 100%: these thresholds are valid.
    assert summary(build_emission_concentration_alerts({1: 1}, thresholds=impossible)) == [
        (1, SEVERITY_CRITICAL, Decimal("1.0000"))
    ]
    assert summary(build_emission_concentration_alerts({1: 99, 2: 1}, thresholds=impossible)) == [
        (1, SEVERITY_WARNING, Decimal("0.9900"))
    ]


def test_thresholds_accept_ints_floats_and_strings():
    thresholds = {"WARNING": "0.2", " critical ": 0.6}
    alerts = build_emission_concentration_alerts({1: 70, 2: 30}, thresholds=thresholds)
    assert summary(alerts) == [
        (1, SEVERITY_CRITICAL, Decimal("0.7000")),
        (2, SEVERITY_WARNING, Decimal("0.3000")),
    ]
    assert alerts[0].threshold == Decimal("0.6")
    assert alerts[1].threshold == Decimal("0.2")


@pytest.mark.parametrize("bad_key", [1, None, ("warning",)])
def test_threshold_names_must_be_strings(bad_key):
    with pytest.raises(TypeError):
        build_emission_concentration_alerts(
            {1: 1}, thresholds={bad_key: "0.1", SEVERITY_CRITICAL: "0.5"}
        )


def test_thresholds_are_validated_before_the_snapshot():
    with pytest.raises(ValueError):
        build_emission_concentration_alerts(
            {1: 100, 2: 100},
            thresholds={SEVERITY_WARNING: Decimal("0.5"), SEVERITY_CRITICAL: Decimal("0.5")},
        )
    # Invalid thresholds fail even when the snapshot would yield no alerts.
    with pytest.raises(ValueError):
        build_emission_concentration_alerts({}, thresholds={SEVERITY_WARNING: "0.1"})
    with pytest.raises(ValueError):
        build_emission_concentration_alerts(42, thresholds={SEVERITY_WARNING: "0.1"})


# --------------------------------------------------------------------------
# Alert records
# --------------------------------------------------------------------------


def test_alert_is_frozen_and_equality_is_structural():
    alert = build_emission_concentration_alerts({1: 3, 2: 1}, thresholds=TWO_TIERS)[0]
    with pytest.raises(Exception):
        alert.severity = "warning"  # type: ignore[misc]
    assert alert == EmissionConcentrationAlert(
        netuid=1,
        severity=SEVERITY_CRITICAL,
        share=Decimal("0.7500"),
        share_pct=Decimal("75.0000"),
        threshold=Decimal("0.40"),
        emission=Decimal(3),
        detail=(
            "Subnet 1 holds 75.0000% of total emission "
            "(at or above the 40.0000% critical threshold)."
        ),
    )
    assert {alert} == {alert}
    assert Fraction(alert.share) == Fraction(3, 4)
    assert Fraction(alert.share_pct) == Fraction(75)
