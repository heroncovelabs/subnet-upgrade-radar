from decimal import Decimal

import pytest

from subnet_upgrade_radar.breaking_call_index import find_call_index_shifts
from subnet_upgrade_radar.html_dashboard import render_upgrade_dashboard_html
from subnet_upgrade_radar.risk_scorer import score_upgrade_risk
from subnet_upgrade_radar.rollback_plan import generate_rollback_checklist


def _report(**overrides):
    report = {
        "from_spec": 505,
        "to_spec": 506,
        "risk": score_upgrade_risk(
            {
                "breaking_calls_count": 3,
                "storage_migrations": 2,
                "lead_time_hours": 48,
                "active_subnet_count": 32,
            }
        ),
        "fleet": [
            {"name": "validators", "ready": 3, "total": 4},
            {"name": "miners", "ready": 0, "total": 10},
        ],
        "breaking_calls": [
            {
                "kind": "call_removed",
                "pallet": "SubtensorModule",
                "item": "sudo_set_subnet_emission_weights",
                "severity": "breaking",
                "detail": "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
            }
        ],
        "rollback": generate_rollback_checklist(
            "v1.2.0",
            "v1.3.0",
            storage_migrations=[{"name": "EmissionV2", "reversible": False}],
        ),
    }
    report.update(overrides)
    return report


def test_renders_complete_self_contained_page():
    html = render_upgrade_dashboard_html(_report())
    assert html.startswith("<!DOCTYPE html>\n")
    assert html.endswith("</html>\n")
    assert "<title>Bittensor Subnet Upgrade Radar</title>" in html
    assert "Runtime spec 505 &rarr; 506" in html
    for heading in ("Risk", "Fleet readiness", "Breaking calls", "Rollback checklist"):
        assert f"<h2>{heading}</h2>" in html


def test_has_no_external_resources_or_scripts():
    html = render_upgrade_dashboard_html(_report()).lower()
    for forbidden in ("<script", "<link", "http://", "https://", "src=", "@import"):
        assert forbidden not in html


def test_is_deterministic():
    assert render_upgrade_dashboard_html(_report()) == render_upgrade_dashboard_html(_report())


def test_risk_badge_reflects_severity_and_factors():
    html = render_upgrade_dashboard_html(_report())
    # 3*8 + 2*6 + 12 + 32//4 = 56 -> high
    assert '<span class="badge risk-high">Risk: high</span> Score 56/100' in html
    assert "<tr><td>breaking_calls</td><td>3</td><td>24/40</td></tr>" in html


@pytest.mark.parametrize("severity", ["low", "medium", "high", "critical"])
def test_risk_badge_class_per_severity(severity):
    html = render_upgrade_dashboard_html({"risk": {"severity": severity, "score": 1}})
    assert f'class="badge risk-{severity}"' in html


def test_unknown_severity_uses_neutral_badge_and_is_escaped():
    html = render_upgrade_dashboard_html({"risk": {"severity": "<b>x</b>", "score": 5}})
    assert 'class="badge risk-unknown"' in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<b>x</b>" not in html


def test_fleet_readiness_bars():
    html = render_upgrade_dashboard_html(_report())
    assert "<td>3/4 (75%)</td>" in html
    assert '<div class="bar-fill" style="width:75%"></div>' in html
    assert "<td>0/10 (0%)</td>" in html
    assert '<div class="bar-fill" style="width:0%"></div>' in html


def test_fleet_accepts_decimal_and_handles_empty_group():
    html = render_upgrade_dashboard_html(
        {"fleet": [{"name": "a", "ready": Decimal("1.5"), "total": 3}, {"name": "b", "ready": 0, "total": 0}]}
    )
    assert 'style="width:50%"' in html
    assert "<td>0/0 (0%)</td>" in html


@pytest.mark.parametrize(
    "group, message",
    [
        ({"name": "a", "ready": 5, "total": 4}, "must not exceed"),
        ({"name": "a", "ready": -1, "total": 4}, "non-negative"),
        ({"name": "a", "ready": True, "total": 4}, "must be a number"),
        ({"name": "a", "ready": 1, "total": float("nan")}, "finite"),
        ({"name": "a", "total": 4}, "must be a number"),
        ("validators", "must be a mapping"),
    ],
)
def test_invalid_fleet_group_raises(group, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_dashboard_html({"fleet": [group]})


def test_breaking_calls_table_from_metadata_changes():
    html = render_upgrade_dashboard_html(_report())
    assert (
        "<tr><td>SubtensorModule</td><td>sudo_set_subnet_emission_weights</td>"
        "<td>call_removed</td>"
    ) in html


def test_breaking_calls_table_from_call_index_shifts():
    before = {"pallets": {"Balances": {"index": 5, "calls": ["transfer", "burn"]}}}
    after = {"pallets": {"Balances": {"index": 5, "calls": ["burn", "transfer"]}}}
    shifts = find_call_index_shifts(before, after)
    html = render_upgrade_dashboard_html({"breaking_calls": shifts})
    assert "<td>Balances</td><td>burn</td><td>call_index_shifted</td>" in html
    assert "<td>Balances</td><td>transfer</td><td>call_index_shifted</td>" in html


def test_rollback_checklist_renders_verdict_commands_and_gates():
    html = render_upgrade_dashboard_html(_report())
    assert 'Rollback v1.3.0 &rarr; v1.2.0: <span class="irreversible">irreversible</span>' in html
    assert "<h3>Irreversibility reasons</h3>" in html
    assert "<li><code>systemctl stop subnet-node</code></li>" in html
    assert "<li>&#9744; chain head is advancing (no stalled sync)</li>" in html


def test_reversible_rollback_omits_empty_lists():
    plan = generate_rollback_checklist("v1.2.0", "v1.3.0")
    html = render_upgrade_dashboard_html({"rollback": plan})
    assert '<span class="reversible">reversible</span>' in html
    assert "Irreversibility reasons" not in html
    assert "<h3>Warnings</h3>" not in html


def test_empty_report_renders_placeholders():
    html = render_upgrade_dashboard_html({})
    assert "Runtime spec - &rarr; -" in html
    assert '<span class="badge risk-unknown">Risk: unknown</span>' in html
    assert "<p>No fleet readiness data provided.</p>" in html
    assert "<p>No breaking calls detected.</p>" in html
    assert "<p>No rollback plan provided.</p>" in html


def test_title_and_values_are_escaped():
    report = _report(
        fleet=[{"name": "<script>alert(1)</script>", "ready": 1, "total": 1}],
        breaking_calls=[{"pallet": "P&Q", "call": '"x"', "detail": "<img>"}],
    )
    html = render_upgrade_dashboard_html(report, title="Ops <Radar> & \"co\"")
    assert "<title>Ops &lt;Radar&gt; &amp; &quot;co&quot;</title>" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<td>P&amp;Q</td><td>&quot;x&quot;</td>" in html
    assert "<script" not in html
    assert "<img>" not in html


@pytest.mark.parametrize(
    "report, message",
    [
        (None, "impact_report must be a mapping"),
        ([], "impact_report must be a mapping"),
        ({"risk": "high"}, "'risk'.*Mapping"),
        ({"fleet": "validators"}, "'fleet'.*Sequence"),
        ({"breaking_calls": {"a": 1}}, "'breaking_calls'.*Sequence"),
        ({"breaking_calls": ["call"]}, r"breaking_calls\[0\] must be a mapping"),
        ({"rollback": ["step"]}, "'rollback'.*Mapping"),
    ],
)
def test_invalid_report_shapes_raise(report, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_dashboard_html(report)
