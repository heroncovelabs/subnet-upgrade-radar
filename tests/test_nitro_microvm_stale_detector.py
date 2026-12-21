import math

import pytest

from subnet_upgrade_radar.nitro_microvm_stale_detector import (
    STATUS_FRESH,
    STATUS_LAGGING,
    STATUS_MISSING,
    STATUS_PENDING,
    STATUS_STALE,
    Ec2Instance,
    MicroVmFinding,
    MicroVmHeartbeat,
    StaleThresholds,
    format_report,
    reconcile_microvm_heartbeats,
)

NOW = 10_000.0
THRESHOLDS = StaleThresholds(lagging_after_s=60, stale_after_s=300, launch_grace_s=120)


def _reconcile(instances, heartbeats, now=NOW, thresholds=THRESHOLDS):
    return reconcile_microvm_heartbeats(instances, heartbeats, now, thresholds)


def test_classifies_fresh_lagging_and_stale_microvms():
    report = _reconcile(
        [Ec2Instance("i-a", "running")],
        [
            MicroVmHeartbeat("vm-1", "i-a", NOW - 10),
            MicroVmHeartbeat("vm-2", "i-a", NOW - 60),
            MicroVmHeartbeat("vm-3", "i-a", NOW - 300),
        ],
    )
    assert report.findings == (
        MicroVmFinding("i-a", "vm-1", STATUS_FRESH, 10.0),
        MicroVmFinding("i-a", "vm-2", STATUS_LAGGING, 60.0),
        MicroVmFinding("i-a", "vm-3", STATUS_STALE, 300.0),
    )
    assert report.flagged_instance_ids == ("i-a",)
    assert report.has_stale


def test_all_fresh_flags_nothing():
    report = _reconcile(
        [Ec2Instance("i-a", "running")],
        [MicroVmHeartbeat("vm-1", "i-a", NOW - 5)],
    )
    assert report.flagged_instance_ids == ()
    assert not report.has_stale


def test_running_instance_without_heartbeat_is_missing_after_grace():
    report = _reconcile([Ec2Instance("i-a", "running", launched_at=NOW - 500)], [])
    assert report.findings == (MicroVmFinding("i-a", None, STATUS_MISSING, None),)
    assert report.flagged_instance_ids == ("i-a",)


def test_running_instance_without_launch_time_is_missing_immediately():
    report = _reconcile([Ec2Instance("i-a", "running")], [])
    assert report.findings[0].status == STATUS_MISSING


def test_recently_launched_instance_is_pending_not_flagged():
    report = _reconcile([Ec2Instance("i-a", "running", launched_at=NOW - 30)], [])
    assert report.findings == (MicroVmFinding("i-a", None, STATUS_PENDING, None),)
    assert report.flagged_instance_ids == ()


def test_non_running_instances_are_ignored():
    report = _reconcile(
        [Ec2Instance("i-stopped", "stopped"), Ec2Instance("i-term", "terminated")],
        [MicroVmHeartbeat("vm-1", "i-stopped", NOW - 9999)],
    )
    assert report.findings == ()
    assert report.flagged_instance_ids == ()
    assert report.orphan_heartbeats == ()


def test_heartbeats_for_unknown_instances_are_orphans_sorted():
    report = _reconcile(
        [],
        [
            MicroVmHeartbeat("vm-2", "i-z", NOW - 1),
            MicroVmHeartbeat("vm-1", "i-y", NOW - 1),
        ],
    )
    assert [h.microvm_id for h in report.orphan_heartbeats] == ["vm-1", "vm-2"]


def test_latest_heartbeat_wins_for_duplicate_microvm():
    report = _reconcile(
        [Ec2Instance("i-a", "running")],
        [
            MicroVmHeartbeat("vm-1", "i-a", NOW - 400),
            MicroVmHeartbeat("vm-1", "i-a", NOW - 20),
            MicroVmHeartbeat("vm-1", "i-a", NOW - 900),
        ],
    )
    assert report.findings == (MicroVmFinding("i-a", "vm-1", STATUS_FRESH, 20.0),)


def test_output_is_independent_of_input_order():
    instances = [Ec2Instance("i-b", "running"), Ec2Instance("i-a", "running")]
    heartbeats = [
        MicroVmHeartbeat("vm-9", "i-b", NOW - 500),
        MicroVmHeartbeat("vm-1", "i-a", NOW - 1),
        MicroVmHeartbeat("vm-2", "i-b", NOW - 1),
    ]
    first = _reconcile(instances, heartbeats)
    second = _reconcile(list(reversed(instances)), list(reversed(heartbeats)))
    assert first == second
    assert [(f.instance_id, f.microvm_id) for f in first.findings] == [
        ("i-a", "vm-1"),
        ("i-b", "vm-2"),
        ("i-b", "vm-9"),
    ]
    assert first.flagged_instance_ids == ("i-b",)


def test_accepts_generators_and_default_thresholds():
    report = reconcile_microvm_heartbeats(
        (i for i in [Ec2Instance("i-a", "running")]),
        (h for h in [MicroVmHeartbeat("vm-1", "i-a", NOW - 301)]),
        NOW,
    )
    assert report.findings[0].status == STATUS_STALE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lagging_after_s": -1},
        {"stale_after_s": 0, "lagging_after_s": 0},
        {"lagging_after_s": 400, "stale_after_s": 300},
        {"launch_grace_s": math.inf},
        {"stale_after_s": math.nan},
    ],
)
def test_invalid_thresholds_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        StaleThresholds(**kwargs)


@pytest.mark.parametrize("value", [True, "60", None])
def test_non_numeric_thresholds_raise_type_error(value):
    with pytest.raises(TypeError):
        StaleThresholds(stale_after_s=value)


def test_invalid_now_raises():
    with pytest.raises(TypeError):
        _reconcile([], [], now="now")
    with pytest.raises(ValueError):
        _reconcile([], [], now=math.nan)


def test_thresholds_must_be_dataclass():
    with pytest.raises(TypeError):
        _reconcile([], [], thresholds={"stale_after_s": 1})


def test_unknown_state_raises():
    with pytest.raises(ValueError, match="unknown EC2 state"):
        _reconcile([Ec2Instance("i-a", "RUNNING")], [])


def test_duplicate_instance_raises():
    with pytest.raises(ValueError, match="duplicate"):
        _reconcile([Ec2Instance("i-a", "running"), Ec2Instance("i-a", "stopped")], [])


@pytest.mark.parametrize("bad_id", ["", "   "])
def test_blank_ids_raise_value_error(bad_id):
    with pytest.raises(ValueError):
        _reconcile([Ec2Instance(bad_id, "running")], [])
    with pytest.raises(ValueError):
        _reconcile([], [MicroVmHeartbeat(bad_id, "i-a", NOW)])


def test_non_string_ids_raise_type_error():
    with pytest.raises(TypeError):
        _reconcile([Ec2Instance(7, "running")], [])
    with pytest.raises(TypeError):
        _reconcile([], [MicroVmHeartbeat("vm-1", None, NOW)])


def test_wrong_record_types_raise_type_error():
    with pytest.raises(TypeError):
        _reconcile([{"instance_id": "i-a", "state": "running"}], [])
    with pytest.raises(TypeError):
        _reconcile([], [("vm-1", "i-a", NOW)])


def test_invalid_timestamps_raise():
    with pytest.raises(ValueError, match="later than now"):
        _reconcile([], [MicroVmHeartbeat("vm-1", "i-a", NOW + 1)])
    with pytest.raises(TypeError):
        _reconcile([], [MicroVmHeartbeat("vm-1", "i-a", "yesterday")])
    with pytest.raises(ValueError):
        _reconcile([Ec2Instance("i-a", "running", launched_at=math.inf)], [])


def test_microvm_on_two_instances_raises():
    with pytest.raises(ValueError, match="both"):
        _reconcile(
            [],
            [
                MicroVmHeartbeat("vm-1", "i-a", NOW - 1),
                MicroVmHeartbeat("vm-1", "i-b", NOW - 1),
            ],
        )


def test_format_report_lists_flagged_and_is_signed():
    report = _reconcile(
        [Ec2Instance("i-a", "running"), Ec2Instance("i-b", "running")],
        [
            MicroVmHeartbeat("vm-1", "i-a", NOW - 450),
            MicroVmHeartbeat("vm-x", "i-gone", NOW - 1),
        ],
    )
    assert format_report(report) == "\n".join(
        [
            "Nitro microVM heartbeat reconciliation at t=10000",
            "2 running instance(s) with stale microVMs:",
            "- i-a/vm-1: last heartbeat 450s ago",
            "- i-b: no microVM heartbeat",
            "1 heartbeat(s) from unknown instances.",
            "-- The Ormas team",
        ]
    )


def test_format_report_all_fresh():
    report = _reconcile([Ec2Instance("i-a", "running")], [MicroVmHeartbeat("vm-1", "i-a", NOW)])
    text = format_report(report)
    assert "All running instances have fresh microVM heartbeats." in text
    assert text.endswith("-- The Ormas team")
