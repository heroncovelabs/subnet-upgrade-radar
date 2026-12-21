import pytest

from subnet_upgrade_radar.miner_slot_capacity_auditor import (
    RUNTIME_PROFILES,
    RuntimeCoverage,
    audit_miner_slot_capacity,
    render_capacity_summary,
)


def _miner(hotkey, slots, runtimes, active=True):
    return {"hotkey": hotkey, "slots": slots, "runtimes": runtimes, "active": active}


FLEET = [
    _miner("hk-a", 4, ["python", "node"]),
    _miner("hk-b", 3, ["python"]),
    _miner("hk-c", 2, ["Go"]),
    _miner("hk-d", 6, ["rust", "python"], active=False),
    _miner("hk-e", 0, ["rust"]),
]


def _by_runtime(report):
    return {item.runtime: item for item in report.runtimes}


def test_per_runtime_capacity_and_under_served_flags():
    report = audit_miner_slot_capacity(FLEET)
    assert report.active_miner_count == 3
    assert report.total_slots == 9
    assert [item.runtime for item in report.runtimes] == list(RUNTIME_PROFILES)
    assert report.runtimes[0] == RuntimeCoverage(
        runtime="python",
        miner_count=2,
        slot_capacity=7,
        dedicated_slots=3,
        demand=0,
        coverage_ratio=None,
        under_served=False,
        reasons=(),
    )
    coverage = _by_runtime(report)
    assert coverage["node"].reasons == ("1 miner(s) serving, below minimum 2",)
    assert coverage["go"].reasons == (
        "1 miner(s) serving, below minimum 2",
        "2 slot(s) available, below minimum 4",
    )
    assert coverage["rust"].miner_count == 0
    assert coverage["rust"].slot_capacity == 0
    assert report.under_served == ("node", "go", "rust")


def test_inactive_and_zero_slot_miners_do_not_serve():
    report = audit_miner_slot_capacity(
        [_miner("hk-a", 5, ["rust"], active=False), _miner("hk-b", 0, ["rust"])],
        min_miners=0,
        min_slots=0,
    )
    assert report.active_miner_count == 0
    assert report.total_slots == 0
    assert report.under_served == ()


def test_active_defaults_to_true():
    report = audit_miner_slot_capacity([{"hotkey": "hk-a", "slots": 2, "runtimes": ["go"]}])
    assert _by_runtime(report)["go"].slot_capacity == 2


def test_demand_sets_coverage_ratio_and_flags_shortfall():
    report = audit_miner_slot_capacity(
        FLEET, min_miners=1, min_slots=0, demand={"python": 8, "node": 2, "GoLang": 3}
    )
    coverage = _by_runtime(report)
    assert coverage["python"].coverage_ratio == 0.875
    assert coverage["python"].reasons == ("7 slot(s) available, below demand 8",)
    assert coverage["node"].coverage_ratio == 2.0
    assert not coverage["node"].under_served
    assert coverage["go"].demand == 3
    assert coverage["go"].coverage_ratio == 0.6667
    assert coverage["rust"].coverage_ratio is None
    assert report.under_served == ("python", "go", "rust")


def test_aliases_and_case_are_normalised():
    report = audit_miner_slot_capacity(
        [
            _miner("hk-a", 2, ["PY", " nodejs "]),
            _miner("hk-b", 2, ["node.js", "node"]),
            _miner("hk-c", 2, ["golang"]),
        ]
    )
    coverage = _by_runtime(report)
    assert coverage["python"].slot_capacity == 2
    assert coverage["node"].miner_count == 2
    assert coverage["node"].dedicated_slots == 2
    assert coverage["go"].dedicated_slots == 2


def test_report_is_independent_of_miner_order():
    forward = audit_miner_slot_capacity(FLEET, demand={"rust": 1})
    backward = audit_miner_slot_capacity(list(reversed(FLEET)), demand={"rust": 1})
    assert forward == backward
    assert render_capacity_summary(forward) == render_capacity_summary(backward)


def test_empty_fleet_flags_every_runtime():
    report = audit_miner_slot_capacity([])
    assert report.active_miner_count == 0
    assert report.under_served == RUNTIME_PROFILES


def test_summary_lists_reasons_and_signature():
    text = render_capacity_summary(audit_miner_slot_capacity(FLEET))
    assert "| python | 2 | 7 | 3 | 0 | ok |" in text
    assert "| rust | 0 | 0 | 0 | 0 | under-served |" in text
    assert "- node: 1 miner(s) serving, below minimum 2" in text
    assert text.endswith("-- The Ormas team\n")


def test_summary_when_fully_covered():
    fleet = [_miner(f"hk-{i}", 4, list(RUNTIME_PROFILES)) for i in range(2)]
    text = render_capacity_summary(audit_miner_slot_capacity(fleet))
    assert "All runtime profiles meet coverage thresholds." in text
    assert "Under-served" not in text


@pytest.mark.parametrize(
    "miners, error",
    [
        ("python", TypeError),
        ({"hotkey": "hk-a"}, TypeError),
        (None, TypeError),
        ([["hk-a", 1]], TypeError),
        ([{"slots": 1, "runtimes": []}], ValueError),
        ([{"hotkey": "hk-a", "runtimes": []}], ValueError),
        ([{"hotkey": "hk-a", "slots": 1}], ValueError),
        ([_miner("", 1, [])], ValueError),
        ([_miner(7, 1, [])], ValueError),
        ([_miner("hk-a", 1, []), _miner("hk-a", 2, [])], ValueError),
        ([_miner("hk-a", 1, [], active="yes")], TypeError),
        ([_miner("hk-a", -1, [])], ValueError),
        ([_miner("hk-a", True, [])], ValueError),
        ([_miner("hk-a", 1.5, [])], ValueError),
        ([_miner("hk-a", 1, "python")], TypeError),
        ([_miner("hk-a", 1, None)], TypeError),
        ([_miner("hk-a", 1, [3])], TypeError),
        ([_miner("hk-a", 1, ["java"])], ValueError),
    ],
)
def test_invalid_miners_are_rejected(miners, error):
    with pytest.raises(error):
        audit_miner_slot_capacity(miners)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"min_miners": -1}, ValueError),
        ({"min_slots": 2.0}, ValueError),
        ({"min_slots": False}, ValueError),
        ({"demand": [("python", 1)]}, TypeError),
        ({"demand": {"ruby": 1}}, ValueError),
        ({"demand": {"python": -2}}, ValueError),
        ({"demand": {"python": 1, "py": 2}}, ValueError),
    ],
)
def test_invalid_options_are_rejected(kwargs, error):
    with pytest.raises(error):
        audit_miner_slot_capacity(FLEET, **kwargs)
