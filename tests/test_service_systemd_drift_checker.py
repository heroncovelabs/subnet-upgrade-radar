import pytest

from subnet_upgrade_radar.service_systemd_drift_checker import (
    UnitDrift,
    check_fleet_drift,
    check_unit_drift,
    parse_unit,
)

SERVICE_TEMPLATE = """\
# Canonical radar poller service from the public repo.
[Unit]
Description=Subnet upgrade radar poller
After=network-online.target

[Service]
Type=oneshot
User=radar
ExecStart=/opt/radar/bin/poll \\
    --network finney
NoNewPrivileges=yes
"""

TIMER_TEMPLATE = """\
[Unit]
Description=Run radar poller every 5 minutes

[Timer]
OnCalendar=*:0/5
Persistent=true
Unit=radar-poll.service

[Install]
WantedBy=timers.target
"""


def test_parse_unit_handles_comments_continuations_and_repeats():
    parsed = parse_unit(
        "; private repo override\n"
        "[Service]\n"
        "Environment=A=1\n"
        "Environment=B=2\n"
        "ExecStart=/bin/run \\\n"
        "  --flag\n"
    )
    assert parsed == {
        "Service": {
            "Environment": ("A=1", "B=2"),
            "ExecStart": ("/bin/run --flag",),
        }
    }


def test_parse_unit_empty_assignment_resets_values():
    parsed = parse_unit("[Service]\nExecStartPre=/bin/a\nExecStartPre=\nExecStartPre=/bin/b\n")
    assert parsed["Service"]["ExecStartPre"] == ("/bin/b",)


@pytest.mark.parametrize(
    "text, message",
    [
        ("Key=value\n", "outside of any section"),
        ("[Service\n", "malformed section header"),
        ("[]\n", "malformed section header"),
        ("[ ]\n", "empty section name"),
        ("[Service]\nnot an assignment\n", "expected Key=Value"),
        ("[Service]\n=value\n", "invalid key"),
        ("[Service]\nBad Key=1\n", "invalid key"),
        ("[Service]\n[Service]\n", "duplicate section"),
    ],
)
def test_parse_unit_rejects_malformed_text(text, message):
    with pytest.raises(ValueError, match=message):
        parse_unit(text)


def test_parse_unit_rejects_non_string():
    with pytest.raises(TypeError):
        parse_unit(b"[Service]\n")  # type: ignore[arg-type]


def test_identical_units_have_no_drift():
    assert check_unit_drift("radar-poll.service", SERVICE_TEMPLATE, SERVICE_TEMPLATE) == []
    assert check_unit_drift("radar-poll.timer", TIMER_TEMPLATE, TIMER_TEMPLATE) == []


def test_boolean_and_whitespace_normalization_is_not_drift():
    deployed = TIMER_TEMPLATE.replace("Persistent=true", "Persistent = yes")
    assert check_unit_drift("radar-poll.timer", deployed, TIMER_TEMPLATE) == []


def test_value_mismatch_on_timer_schedule_is_high_severity():
    deployed = TIMER_TEMPLATE.replace("OnCalendar=*:0/5", "OnCalendar=hourly")
    assert check_unit_drift("radar-poll.timer", deployed, TIMER_TEMPLATE) == [
        UnitDrift(
            unit="radar-poll.timer",
            kind="value_mismatch",
            section="Timer",
            key="OnCalendar",
            expected=("*:0/5",),
            actual=("hourly",),
            severity="high",
            detail="radar-poll.timer: [Timer] OnCalendar is ['hourly'], expected ['*:0/5'].",
        )
    ]


def test_missing_and_unexpected_keys_and_sections():
    deployed = (
        "[Unit]\nDescription=Subnet upgrade radar poller\nAfter=network-online.target\n"
        "[Service]\nType=oneshot\nUser=radar\n"
        "ExecStart=/opt/radar/bin/poll --network finney\nRestart=always\n"
        "[Install]\nWantedBy=multi-user.target\n"
    )
    drifts = check_unit_drift("radar-poll.service", deployed, SERVICE_TEMPLATE)
    assert [(d.kind, d.section, d.key, d.severity) for d in drifts] == [
        ("unexpected_section", "Install", "", "low"),
        ("missing_key", "Service", "NoNewPrivileges", "medium"),
        ("unexpected_key", "Service", "Restart", "low"),
    ]


def test_allow_extra_keys_and_ignore_keys():
    deployed = SERVICE_TEMPLATE.replace("User=radar", "User=root\nRestart=always")
    deployed += "[Install]\nWantedBy=multi-user.target\n"
    drifts = check_unit_drift(
        "radar-poll.service", deployed, SERVICE_TEMPLATE, allow_extra_keys=True
    )
    assert [(d.kind, d.key) for d in drifts] == [("value_mismatch", "User")]
    assert check_unit_drift(
        "radar-poll.service", deployed, SERVICE_TEMPLATE,
        ignore_keys=["User"], allow_extra_keys=True,
    ) == []


def test_missing_section_is_reported():
    deployed = "[Service]\nType=oneshot\nUser=radar\n" \
        "ExecStart=/opt/radar/bin/poll --network finney\nNoNewPrivileges=yes\n"
    drifts = check_unit_drift("radar-poll.service", deployed, SERVICE_TEMPLATE)
    assert [(d.kind, d.section, d.severity) for d in drifts] == [
        ("missing_section", "Unit", "high")
    ]


def test_value_order_is_significant():
    expected = "[Service]\nEnvironment=A=1\nEnvironment=B=2\n"
    deployed = "[Service]\nEnvironment=B=2\nEnvironment=A=1\n"
    drifts = check_unit_drift("radar.service", deployed, expected)
    assert [(d.kind, d.key, d.severity) for d in drifts] == [
        ("value_mismatch", "Environment", "high")
    ]


@pytest.mark.parametrize("unit", ["", "  ", "radar-poll.socket", ".service", None])
def test_invalid_unit_names_are_rejected(unit):
    with pytest.raises(ValueError):
        check_unit_drift(unit, SERVICE_TEMPLATE, SERVICE_TEMPLATE)  # type: ignore[arg-type]


def test_template_must_match_unit_type():
    with pytest.raises(ValueError, match=r"no \[Timer\] section"):
        check_unit_drift("radar-poll.timer", SERVICE_TEMPLATE, SERVICE_TEMPLATE)
    with pytest.raises(ValueError, match=r"no \[Service\] section"):
        check_unit_drift("radar-poll.service", TIMER_TEMPLATE, TIMER_TEMPLATE)


def test_fleet_drift_reports_missing_and_unexpected_units():
    expected = {
        "radar-poll.service": SERVICE_TEMPLATE,
        "radar-poll.timer": TIMER_TEMPLATE,
        "radar-digest.timer": TIMER_TEMPLATE,
    }
    deployed = {
        "radar-poll.service": SERVICE_TEMPLATE,
        "radar-poll.timer": TIMER_TEMPLATE.replace("Persistent=true", "Persistent=false"),
        "legacy-sync.service": SERVICE_TEMPLATE,
    }
    report = check_fleet_drift(deployed, expected)
    assert report["drifted"] is True
    assert report["units_checked"] == 2
    assert report["severity_counts"] == {"high": 2, "medium": 1, "low": 0}
    assert [(d.unit, d.kind, d.key) for d in report["drifts"]] == [
        ("legacy-sync.service", "unexpected_unit", ""),
        ("radar-digest.timer", "missing_unit", ""),
        ("radar-poll.timer", "value_mismatch", "Persistent"),
    ]


def test_fleet_drift_is_deterministic_and_clean_when_matching():
    units = {"radar-poll.timer": TIMER_TEMPLATE, "radar-poll.service": SERVICE_TEMPLATE}
    first = check_fleet_drift(units, dict(reversed(list(units.items()))))
    second = check_fleet_drift(units, units)
    assert first == second == {
        "drifted": False,
        "units_checked": 2,
        "severity_counts": {"high": 0, "medium": 0, "low": 0},
        "drifts": [],
    }


def test_fleet_drift_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        check_fleet_drift([], {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_fleet_drift({"radar.path": "[Path]\n"}, {})
