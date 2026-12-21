from fractions import Fraction

import pytest

from subnet_upgrade_radar.miner_cap_utilization_alert import (
    CapAlert,
    MinerUsage,
    coerce_usage,
    find_cap_alerts,
    render_alerts,
)


def usage(miner_id="m1", **kw):
    base = dict(
        miner_id=miner_id, token_claims=10, token_cap=100, org_claims=10,
        org_cap=100, concurrent=1, concurrency_cap=10, accepted=9, graded=10,
    )
    base.update(kw)
    return MinerUsage(**base)


def as_mapping(u):
    return {k: getattr(u, k) for k in MinerUsage.__dataclass_fields__}


def test_no_alerts_when_low():
    assert find_cap_alerts([usage()]) == []


def test_warning_and_critical_thresholds():
    a = find_cap_alerts([usage(token_claims=80, org_claims=95)])
    assert [(x.ceiling, x.severity) for x in a] == [
        ("org_claims", "critical"),
        ("token_claims", "warning"),
    ]


def test_low_acceptance_skipped():
    assert find_cap_alerts([usage(token_claims=99, accepted=7)]) == []


def test_zero_graded_not_flagged():
    assert find_cap_alerts([usage(token_claims=99, accepted=0, graded=0)]) == []


def test_concurrency_alert_and_ordering():
    a = find_cap_alerts([
        usage("b", concurrent=9),
        usage("a", concurrent=9),
        usage("c", token_claims=100),
    ])
    assert [(x.miner_id, x.ceiling) for x in a] == [
        ("c", "token_claims"), ("a", "concurrency"), ("b", "concurrency"),
    ]


def test_custom_thresholds():
    a = find_cap_alerts([usage(token_claims=50)], warn=Fraction(1, 2), critical=1)
    assert len(a) == 1 and a[0].severity == "warning"


def test_mapping_input():
    d = as_mapping(usage())
    d["token_claims"] = 96
    assert find_cap_alerts([d])[0].severity == "critical"


def test_coerce_errors():
    with pytest.raises(TypeError):
        coerce_usage(5)
    with pytest.raises(ValueError):
        coerce_usage({"miner_id": "x"})
    d = as_mapping(usage())
    d["extra"] = 1
    with pytest.raises(ValueError):
        coerce_usage(d)


@pytest.mark.parametrize("kw,exc", [
    ({"miner_id": " "}, ValueError),
    ({"token_cap": 0}, ValueError),
    ({"token_claims": -1}, ValueError),
    ({"token_claims": True}, TypeError),
    ({"org_cap": 1.5}, TypeError),
    ({"accepted": 11}, ValueError),
])
def test_invalid_usage(kw, exc):
    with pytest.raises(exc):
        usage(**kw)


def test_invalid_args():
    with pytest.raises(ValueError):
        find_cap_alerts([usage(), usage()])
    with pytest.raises(ValueError):
        find_cap_alerts([], warn=1, critical=Fraction(1, 2))
    with pytest.raises(ValueError):
        find_cap_alerts([], warn=0)
    with pytest.raises(TypeError):
        find_cap_alerts([], warn=0.5)
    with pytest.raises(ValueError):
        find_cap_alerts([], min_acceptance=2)
    with pytest.raises(TypeError):
        find_cap_alerts("abc")


def test_render_exact():
    out = render_alerts(find_cap_alerts([usage(token_claims=99)]))
    assert out == (
        "Miner cap utilization alerts (Graded acceptance)\n"
        "- [critical] m1 token_claims at 99.0% (acceptance 90.0%)\n"
        "\nThe Ormas team\n"
    )


def test_render_empty():
    assert "- none" in render_alerts([])


def test_pct_rounding():
    a = CapAlert("m", "org_claims", "warning", Fraction(1, 3), Fraction(1))
    assert a.utilization_pct == "33.3%"
