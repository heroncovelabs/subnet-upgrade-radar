from decimal import Decimal

import pytest

from subnet_upgrade_radar.finney_era_emission_tracker import (
    EmissionAlert,
    SubnetEmissionPoint,
    analyze_emission_trends,
    format_emission_alert_md,
)


def pt(netuid, block, tao, alpha=None, registered=0, immunity=0):
    return SubnetEmissionPoint(
        netuid=netuid,
        block=block,
        tao_emission=tao,
        alpha_emission=tao if alpha is None else alpha,
        registered_at_block=registered,
        immunity_period=immunity,
    )


def kinds(alerts):
    return [(a.netuid, a.kind, a.severity) for a in alerts]


def test_point_coerces_emissions_to_decimal():
    p = pt(1, 10, "1.5", 2)
    assert p.tao_emission == Decimal("1.5")
    assert p.alpha_emission == Decimal(2)
    assert isinstance(p.alpha_emission, Decimal)


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_point_rejects_inexact_emission_types(bad):
    with pytest.raises(TypeError):
        pt(1, 10, bad)


@pytest.mark.parametrize("bad", ["-1", "NaN", "Infinity", "abc"])
def test_point_rejects_invalid_emission_values(bad):
    with pytest.raises(ValueError):
        pt(1, 10, bad)


def test_point_rejects_negative_block_and_netuid():
    with pytest.raises(ValueError):
        pt(-1, 10, 1)
    with pytest.raises(ValueError):
        pt(1, -10, 1)


def test_immunity_helpers():
    p = pt(3, 100, 1, registered=50, immunity=100)
    assert p.immunity_expires_at == 150
    assert p.is_immune(149)
    assert not p.is_immune(150)


def test_stable_emissions_only_flag_lowest_prunable_subnet():
    prev = [pt(1, 100, 50), pt(2, 100, 30), pt(3, 100, 20)]
    curr = [pt(1, 200, 50), pt(2, 200, 30), pt(3, 200, 20)]
    alerts = analyze_emission_trends(prev, curr)
    assert kinds(alerts) == [(3, "deregistration_risk", "critical")]
    assert alerts[0].tao_share == Decimal("20.0000")
    assert alerts[0].tao_share_delta == Decimal("0.0000")


def test_emission_drop_warning_and_critical():
    prev = [pt(0, 100, 10), pt(1, 100, 40), pt(2, 100, 40), pt(3, 100, 10, immunity=10_000)]
    # Netuid 1 share 40% -> 30% (25% relative), netuid 2 share 40% -> 10% (75% relative).
    curr = [pt(0, 200, 10), pt(1, 200, 30), pt(2, 200, 10), pt(3, 200, 50, immunity=10_000)]
    alerts = analyze_emission_trends(prev, curr)
    drops = [a for a in alerts if a.kind == "emission_drop"]
    assert [(a.netuid, a.severity) for a in drops] == [(1, "warning"), (2, "critical")]
    assert drops[0].tao_share_delta == Decimal("-10.0000")
    assert drops[1].tao_share_delta == Decimal("-30.0000")
    assert drops[1].alpha_share_delta == Decimal("-30.0000")


def test_alpha_only_drop_is_flagged():
    prev = [pt(1, 100, 50, 50, immunity=10_000), pt(2, 100, 50, 50, immunity=10_000)]
    curr = [pt(1, 200, 50, 10, immunity=10_000), pt(2, 200, 50, 90, immunity=10_000)]
    alerts = analyze_emission_trends(prev, curr)
    assert kinds(alerts) == [(1, "emission_drop", "critical")]
    assert alerts[0].tao_share_delta == Decimal("0.0000")
    assert alerts[0].alpha_share_delta == Decimal("-40.0000")


def test_drop_below_threshold_is_ignored_and_threshold_is_configurable():
    prev = [pt(1, 100, 50, immunity=10_000), pt(2, 100, 50, immunity=10_000)]
    curr = [pt(1, 200, 45, immunity=10_000), pt(2, 200, 55, immunity=10_000)]
    assert analyze_emission_trends(prev, curr) == []
    alerts = analyze_emission_trends(prev, curr, drop_threshold_pct="8")
    assert kinds(alerts) == [(1, "emission_drop", "warning")]
    alerts = analyze_emission_trends(prev, curr, drop_threshold_pct="5")
    assert kinds(alerts) == [(1, "emission_drop", "critical")]


def test_drop_to_zero_share_is_critical():
    prev = [pt(1, 100, 50, immunity=10_000), pt(2, 100, 50, immunity=10_000)]
    curr = [pt(1, 200, 0, immunity=10_000), pt(2, 200, 100, immunity=10_000)]
    alerts = analyze_emission_trends(prev, curr)
    assert kinds(alerts) == [(1, "emission_drop", "critical")]
    assert alerts[0].tao_share == Decimal("0.0000")


def test_new_and_removed_subnets_are_not_drops():
    prev = [pt(1, 100, 50, immunity=10_000), pt(2, 100, 50, immunity=10_000)]
    curr = [pt(1, 200, 50, immunity=10_000), pt(4, 200, 50, registered=150, immunity=10_000)]
    assert analyze_emission_trends(prev, curr) == []


def test_zero_total_emission_yields_zero_shares():
    prev = [pt(1, 100, 0, immunity=10_000)]
    curr = [pt(1, 200, 0, immunity=10_000)]
    assert analyze_emission_trends(prev, curr) == []


def test_immunity_expiry_window_bounds():
    prev = [pt(1, 100, 10, immunity=10_000), pt(2, 100, 10, registered=0, immunity=100),
            pt(3, 100, 10, registered=0, immunity=200), pt(4, 100, 70, registered=0, immunity=201)]
    curr = [pt(1, 200, 10, immunity=10_000), pt(2, 200, 10, registered=0, immunity=100),
            pt(3, 200, 10, registered=0, immunity=200), pt(4, 200, 70, registered=0, immunity=201)]
    alerts = analyze_emission_trends(prev, curr)
    # Expiry at 100 is outside (100, 200]; 200 is inside; 201 is still immune.
    expired = [a for a in alerts if a.kind == "immunity_expired"]
    assert [(a.netuid, a.severity) for a in expired] == [(3, "info")]
    assert "block 200" in expired[0].detail


def test_deregistration_risk_lowest_and_watch_line():
    prev = [pt(1, 100, "9.0"), pt(2, 100, "0.3"), pt(3, 100, "0.2"), pt(4, 100, "90.5")]
    curr = [pt(1, 200, "9.0"), pt(2, 200, "0.3"), pt(3, 200, "0.2"), pt(4, 200, "90.5")]
    alerts = analyze_emission_trends(prev, curr)
    assert kinds(alerts) == [
        (2, "deregistration_risk", "warning"),
        (3, "deregistration_risk", "critical"),
    ]


def test_deregistration_skips_root_and_immune_subnets():
    prev = [pt(0, 100, 1), pt(1, 100, 2, registered=50, immunity=1000), pt(2, 100, 97)]
    curr = [pt(0, 200, 1), pt(1, 200, 2, registered=50, immunity=1000), pt(2, 200, 97)]
    alerts = analyze_emission_trends(prev, curr)
    assert kinds(alerts) == [(2, "deregistration_risk", "critical")]


def test_deregistration_tie_breaks_on_lowest_netuid():
    prev = [pt(5, 100, 10), pt(3, 100, 10), pt(4, 100, 80)]
    curr = [pt(5, 200, 10), pt(3, 200, 10), pt(4, 200, 80)]
    alerts = analyze_emission_trends(prev, curr, dereg_share_threshold_pct=0)
    assert kinds(alerts) == [(3, "deregistration_risk", "critical")]


def test_results_are_order_independent_and_deterministic():
    prev = [pt(1, 100, 40), pt(2, 100, 40), pt(3, 100, 20, immunity=150)]
    curr = [pt(1, 200, 10), pt(2, 200, 60), pt(3, 200, 30, immunity=150)]
    first = analyze_emission_trends(prev, curr)
    second = analyze_emission_trends(list(reversed(prev)), tuple(reversed(curr)))
    assert first == second
    assert [(a.netuid, a.kind) for a in first] == [
        (1, "emission_drop"),
        (1, "deregistration_risk"),
        (3, "immunity_expired"),
    ]


def test_decimal_shares_are_exact_for_thirds():
    prev = [pt(1, 100, 1, immunity=10_000), pt(2, 100, 1, immunity=10_000), pt(3, 100, 1, immunity=10_000)]
    curr = [pt(1, 200, 0, immunity=10_000), pt(2, 200, 1, immunity=10_000), pt(3, 200, 1, immunity=10_000)]
    alerts = analyze_emission_trends(prev, curr)
    assert alerts[0].tao_share_delta == Decimal("-33.3333")
    assert "33.3333% -> 0.0000%" in alerts[0].detail


@pytest.mark.parametrize(
    "prev, curr, message",
    [
        ([], [pt(1, 200, 1)], "prev_block must contain"),
        ([pt(1, 100, 1)], [], "curr_block must contain"),
        ([pt(1, 100, 1), pt(1, 100, 2)], [pt(1, 200, 1)], "duplicate netuid"),
        ([pt(1, 100, 1), pt(2, 101, 2)], [pt(1, 200, 1)], "share one block"),
        ([pt(1, 200, 1)], [pt(1, 200, 1)], "later than"),
        ([pt(1, 300, 1)], [pt(1, 200, 1)], "later than"),
    ],
)
def test_invalid_samples_raise_value_error(prev, curr, message):
    with pytest.raises(ValueError, match=message):
        analyze_emission_trends(prev, curr)


def test_non_point_items_raise_type_error():
    with pytest.raises(TypeError):
        analyze_emission_trends([{"netuid": 1}], [pt(1, 200, 1)])


@pytest.mark.parametrize("threshold", [0, "0", 101, "-5"])
def test_invalid_drop_threshold(threshold):
    with pytest.raises(ValueError):
        analyze_emission_trends([pt(1, 100, 1)], [pt(1, 200, 1)], drop_threshold_pct=threshold)


def test_float_threshold_rejected():
    with pytest.raises(TypeError):
        analyze_emission_trends([pt(1, 100, 1)], [pt(1, 200, 1)], drop_threshold_pct=25.0)


def test_format_empty_alerts():
    assert format_emission_alert_md([]) == "# Finney emission alerts\n\nNo emission anomalies detected.\n"


def test_format_renders_sorted_table():
    prev = [pt(1, 100, 40), pt(2, 100, 40), pt(3, 100, 20, immunity=150)]
    curr = [pt(1, 200, 10), pt(2, 200, 60), pt(3, 200, 30, immunity=150)]
    alerts = analyze_emission_trends(prev, curr)
    md = format_emission_alert_md(list(reversed(alerts)))
    lines = md.splitlines()
    assert lines[0] == "# Finney emission alerts"
    assert lines[2] == "3 alert(s), 2 critical."
    assert lines[4].startswith("| Netuid | Severity | Kind |")
    rows = lines[6:]
    assert [row.split(" | ")[2] for row in rows] == [
        "emission_drop",
        "deregistration_risk",
        "immunity_expired",
    ]
    assert rows[0].startswith("| 1 | critical | emission_drop | 10.0000 | -30.0000 | -30.0000 |")
    assert rows[2].startswith("| 3 | info | immunity_expired | 30.0000 | +10.0000 | +10.0000 |")
    assert md.endswith("\n")
    assert format_emission_alert_md(alerts) == md


def test_format_escapes_pipes_in_detail():
    alert = EmissionAlert(
        netuid=7,
        kind="emission_drop",
        severity="warning",
        tao_share=Decimal("1.0000"),
        tao_share_delta=Decimal("-1.0000"),
        alpha_share_delta=Decimal("0.0000"),
        detail="a|b\nc",
    )
    md = format_emission_alert_md([alert])
    assert "a\\|b c |" in md
