"""Deterministic unit tests for the multi-subnet upgrade risk matrix."""

import pytest

from subnet_upgrade_radar.multi_subnet_upgrade_risk_matrix import (
    SubnetRisk,
    build_risk_matrix,
    render_risk_matrix,
)


def _row(subnet_id, breaking, additive):
    return {"subnet_id": subnet_id, "breaking_changes": breaking, "additive_changes": additive}


def test_scoring_weights_breaking_changes_three_times():
    [risk] = build_risk_matrix([_row("sn1", 2, 5)])
    assert risk == SubnetRisk(
        subnet_id="sn1",
        breaking_changes=2,
        additive_changes=5,
        risk_score=11.0,
        tier="high",
    )


def test_zero_changes_score_zero_and_low():
    [risk] = build_risk_matrix([_row("sn0", 0, 0)])
    assert risk.risk_score == 0
    assert risk.tier == "low"


@pytest.mark.parametrize(
    ("breaking", "additive", "score", "tier"),
    [
        (1, 0, 3, "low"),
        (0, 3, 3, "low"),
        (1, 1, 4, "medium"),
        (0, 4, 4, "medium"),
        (2, 2, 8, "medium"),
        (0, 8, 8, "medium"),
        (3, 0, 9, "high"),
        (0, 9, 9, "high"),
    ],
)
def test_tier_boundaries(breaking, additive, score, tier):
    [risk] = build_risk_matrix([_row("sn", breaking, additive)])
    assert risk.risk_score == score
    assert risk.tier == tier


def test_sorted_by_descending_score_then_ascending_subnet_id():
    risks = build_risk_matrix(
        [
            _row("sn9", 0, 1),
            _row("sn3", 1, 1),
            _row("sn2", 0, 4),
            _row("sn7", 3, 0),
            _row("sn1", 0, 1),
        ]
    )
    assert [(risk.subnet_id, risk.risk_score) for risk in risks] == [
        ("sn7", 9),
        ("sn2", 4),
        ("sn3", 4),
        ("sn1", 1),
        ("sn9", 1),
    ]


def test_ordering_is_independent_of_input_order():
    rows = [_row("b", 1, 0), _row("a", 0, 3), _row("c", 2, 0)]
    assert build_risk_matrix(rows) == build_risk_matrix(list(reversed(rows)))


def test_render_markdown_table():
    risks = build_risk_matrix([_row("sn1", 0, 2), _row("sn18", 3, 1), _row("sn4", 1, 2)])
    assert render_risk_matrix(risks) == (
        "| Subnet | Breaking | Additive | Risk score | Tier |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| sn18 | 3 | 1 | 10.00 | high |\n"
        "| sn4 | 1 | 2 | 5.00 | medium |\n"
        "| sn1 | 0 | 2 | 2.00 | low |\n"
    )


def test_render_empty_matrix_has_only_header():
    assert render_risk_matrix([]) == (
        "| Subnet | Breaking | Additive | Risk score | Tier |\n"
        "| --- | --- | --- | --- | --- |\n"
    )


def test_render_escapes_pipes_in_subnet_id():
    risks = build_risk_matrix([_row("a|b", 0, 0)])
    assert render_risk_matrix(risks).splitlines()[2] == "| a\\|b | 0 | 0 | 0.00 | low |"


@pytest.mark.parametrize(
    "row",
    [
        "sn1",
        {"breaking_changes": 1, "additive_changes": 0},
        _row("  ", 1, 0),
        _row("sn1", -1, 0),
        _row("sn1", 1, 1.5),
        _row("sn1", True, 0),
    ],
)
def test_malformed_rows_raise_value_error(row):
    with pytest.raises(ValueError):
        build_risk_matrix([row])
