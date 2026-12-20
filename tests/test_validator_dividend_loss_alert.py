import dataclasses
import math

import pytest

from subnet_upgrade_radar.validator_dividend_loss_alert import (
    CRITICAL_THRESHOLD_PCT,
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARN,
    WARN_THRESHOLD_PCT,
    LossAlert,
    classify,
    loss_pct,
    render_alerts,
)


def _alert(observed, expected=100, validator_id="5Fval", subnet_id=1):
    return LossAlert(validator_id, subnet_id, expected, observed)


# --- loss_pct -------------------------------------------------------------


def test_loss_pct_basic_math():
    assert loss_pct(_alert(75)) == 25.0
    assert loss_pct(_alert(100)) == 0.0
    assert loss_pct(_alert(0)) == 100.0


def test_loss_pct_rounds_to_two_decimals():
    assert loss_pct(_alert(2, expected=3)) == 33.33
    assert loss_pct(_alert(1, expected=3)) == 66.67
    assert loss_pct(_alert(0.5, expected=1.5)) == 66.67


def test_loss_pct_zero_expected_is_zero():
    assert loss_pct(_alert(0, expected=0)) == 0.0
    assert loss_pct(_alert(10, expected=0)) == 0.0


def test_loss_pct_negative_when_observed_exceeds_expected():
    assert loss_pct(_alert(110)) == -10.0


def test_loss_pct_never_returns_negative_zero():
    pct = loss_pct(_alert(100.00001))
    assert pct == 0.0
    assert math.copysign(1.0, pct) == 1.0


# --- classify -------------------------------------------------------------


def test_threshold_constants():
    assert WARN_THRESHOLD_PCT == 5.0
    assert CRITICAL_THRESHOLD_PCT == 20.0


@pytest.mark.parametrize(
    ("observed", "severity"),
    [
        (100, SEVERITY_INFO),
        (110, SEVERITY_INFO),
        (95.01, SEVERITY_INFO),  # 4.99%
        (95, SEVERITY_WARN),  # exactly 5%
        (80.01, SEVERITY_WARN),  # 19.99%
        (80, SEVERITY_CRITICAL),  # exactly 20%
        (0, SEVERITY_CRITICAL),
    ],
)
def test_classify_boundaries(observed, severity):
    assert classify(_alert(observed)) == severity


def test_classify_uses_rounded_percentage():
    # 4.999% rounds to 5.00%, so the alert is a warning as displayed.
    assert loss_pct(_alert(95.001)) == 5.0
    assert classify(_alert(95.001)) == SEVERITY_WARN


def test_classify_zero_expected_is_info():
    assert classify(_alert(0, expected=0)) == SEVERITY_INFO


# --- validation -----------------------------------------------------------


def test_loss_alert_is_frozen():
    alert = _alert(50)
    with pytest.raises(dataclasses.FrozenInstanceError):
        alert.observed_dividends = 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validator_id": 7},
        {"subnet_id": "1"},
        {"subnet_id": True},
        {"subnet_id": 1.0},
        {"expected": "100"},
        {"observed": None},
        {"observed": False},
    ],
)
def test_loss_alert_rejects_bad_types(kwargs):
    with pytest.raises(TypeError):
        _alert(kwargs.pop("observed", 50), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validator_id": ""},
        {"validator_id": "   "},
        {"subnet_id": -1},
        {"expected": -1},
        {"observed": -0.5},
        {"expected": float("nan")},
        {"observed": float("inf")},
    ],
)
def test_loss_alert_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        _alert(kwargs.pop("observed", 50), **kwargs)


def test_render_rejects_non_alert_items():
    with pytest.raises(TypeError):
        render_alerts([_alert(50), ("v", 1, 100, 50)])


# --- render_alerts --------------------------------------------------------


def test_render_empty():
    assert render_alerts([]) == "# Validator dividend loss alerts\n\n_No dividend loss alerts._\n"


def test_render_full_table():
    alerts = [
        LossAlert("5Fbeta", 3, 100, 97),
        LossAlert("5Falpha", 1, 200, 150),
        LossAlert("5Fgamma", 18, 50, 45),
    ]
    assert render_alerts(alerts) == (
        "# Validator dividend loss alerts\n"
        "\n"
        "| Validator | Subnet | Expected | Observed | Loss % | Severity |\n"
        "| --- | ---: | ---: | ---: | ---: | --- |\n"
        "| 5Falpha | 1 | 200.0000 | 150.0000 | 25.00 | critical |\n"
        "| 5Fgamma | 18 | 50.0000 | 45.0000 | 10.00 | warn |\n"
        "| 5Fbeta | 3 | 100.0000 | 97.0000 | 3.00 | info |\n"
    )


def _validator_subnet_rows(markdown):
    rows = markdown.splitlines()[4:]
    return [tuple(cell.strip() for cell in row.strip("|").split("|")[:2]) for row in rows]


def test_render_sort_ties_by_validator_then_subnet():
    alerts = [
        LossAlert("b", 2, 100, 90),
        LossAlert("a", 9, 100, 90),
        LossAlert("b", 1, 100, 90),
        LossAlert("a", 2, 100, 90),
        LossAlert("c", 1, 100, 50),
    ]
    assert _validator_subnet_rows(render_alerts(alerts)) == [
        ("c", "1"),
        ("a", "2"),
        ("a", "9"),
        ("b", "1"),
        ("b", "2"),
    ]


def test_render_sorts_on_rounded_loss():
    # 10.001% and 10.004% both round to 10.00%, so the validator id decides.
    alerts = [LossAlert("z", 1, 100, 89.996), LossAlert("y", 1, 100, 89.999)]
    assert _validator_subnet_rows(render_alerts(alerts)) == [("y", "1"), ("z", "1")]


def test_render_is_deterministic_regardless_of_input_order():
    alerts = [
        LossAlert("v1", 4, 10, 1),
        LossAlert("v2", 4, 10, 9),
        LossAlert("v3", 0, 0, 0),
        LossAlert("v1", 2, 10, 5),
    ]
    expected = render_alerts(alerts)
    assert render_alerts(reversed(alerts)) == expected
    assert render_alerts(iter(sorted(alerts, key=lambda a: a.subnet_id))) == expected


def test_render_escapes_pipes_in_validator_id():
    markdown = render_alerts([LossAlert("hot|key", 1, 100, 100)])
    assert "| hot\\|key | 1 |" in markdown


def test_render_does_not_mutate_input():
    alerts = [LossAlert("b", 1, 100, 99), LossAlert("a", 1, 100, 1)]
    snapshot = list(alerts)
    render_alerts(alerts)
    assert alerts == snapshot
