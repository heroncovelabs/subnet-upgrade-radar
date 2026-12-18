import pytest

from subnet_upgrade_radar.risk_scorer import score_upgrade_risk, severity_for_score


def _event(**overrides):
    base = {
        "breaking_calls_count": 0,
        "storage_migrations": 0,
        "lead_time_hours": 500,
        "active_subnet_count": 0,
    }
    base.update(overrides)
    return base


def test_zero_risk_event_is_low():
    result = score_upgrade_risk(_event())
    assert result["score"] == 0
    assert result["severity"] == "low"
    assert [f["name"] for f in result["factors"]] == [
        "breaking_calls",
        "storage_migrations",
        "lead_time",
        "active_subnets",
    ]


def test_maximum_inputs_cap_at_100_critical():
    result = score_upgrade_risk(
        _event(
            breaking_calls_count=1000,
            storage_migrations=1000,
            lead_time_hours=0,
            active_subnet_count=10000,
        )
    )
    assert result["score"] == 100
    assert result["severity"] == "critical"
    for factor in result["factors"]:
        assert factor["points"] <= factor["max_points"]


def test_breaking_calls_points_and_cap():
    assert score_upgrade_risk(_event(breaking_calls_count=2))["factors"][0]["points"] == 16
    assert score_upgrade_risk(_event(breaking_calls_count=5))["factors"][0]["points"] == 40
    assert score_upgrade_risk(_event(breaking_calls_count=50))["factors"][0]["points"] == 40


def test_storage_migrations_points_and_cap():
    assert score_upgrade_risk(_event(storage_migrations=3))["factors"][1]["points"] == 18
    assert score_upgrade_risk(_event(storage_migrations=10))["factors"][1]["points"] == 25


@pytest.mark.parametrize(
    "hours, expected",
    [(0, 20), (23.9, 20), (24, 12), (71, 12), (72, 6), (167, 6), (168, 0), (1000, 0)],
)
def test_lead_time_tiers(hours, expected):
    result = score_upgrade_risk(_event(lead_time_hours=hours))
    assert result["factors"][2]["points"] == expected


def test_active_subnets_points():
    assert score_upgrade_risk(_event(active_subnet_count=3))["factors"][3]["points"] == 0
    assert score_upgrade_risk(_event(active_subnet_count=4))["factors"][3]["points"] == 1
    assert score_upgrade_risk(_event(active_subnet_count=1000))["factors"][3]["points"] == 15


def test_score_is_sum_of_factor_points():
    result = score_upgrade_risk(
        _event(breaking_calls_count=2, storage_migrations=1, lead_time_hours=30, active_subnet_count=8)
    )
    # 16 + 6 + 12 + 2
    assert result["score"] == 36
    assert sum(f["points"] for f in result["factors"]) == 36
    assert result["severity"] == "medium"


def test_deterministic_output():
    event = _event(breaking_calls_count=3, storage_migrations=2, lead_time_hours=10, active_subnet_count=20)
    assert score_upgrade_risk(event) == score_upgrade_risk(dict(event))


def test_input_not_mutated():
    event = _event(breaking_calls_count=1)
    snapshot = dict(event)
    score_upgrade_risk(event)
    assert event == snapshot


@pytest.mark.parametrize(
    "score, severity",
    [(0, "low"), (24, "low"), (25, "medium"), (49, "medium"), (50, "high"), (74, "high"), (75, "critical"), (100, "critical")],
)
def test_severity_boundaries(score, severity):
    assert severity_for_score(score) == severity


@pytest.mark.parametrize(
    "field", ["breaking_calls_count", "storage_migrations", "lead_time_hours", "active_subnet_count"]
)
def test_missing_field_raises(field):
    event = _event()
    del event[field]
    with pytest.raises(ValueError):
        score_upgrade_risk(event)


@pytest.mark.parametrize(
    "bad",
    [-1, float("nan"), float("inf"), "3", None, True],
)
def test_invalid_values_raise(bad):
    with pytest.raises(ValueError):
        score_upgrade_risk(_event(breaking_calls_count=bad))


def test_non_mapping_raises():
    with pytest.raises(ValueError):
        score_upgrade_risk(["not", "a", "mapping"])
