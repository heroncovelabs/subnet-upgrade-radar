import copy
import re

import pytest

from subnet_upgrade_radar.operator_brief import render_operator_brief


def _section(markdown, heading):
    marker = f"## {heading}"
    _, sep, rest = markdown.partition(marker)
    assert sep, f"missing section {heading!r}"
    next_heading = rest.find("\n## ")
    return rest if next_heading == -1 else rest[:next_heading]


def _checklist_items(markdown):
    return [
        line
        for line in _section(markdown, "Action checklist").splitlines()
        if line.startswith("- [ ] ")
    ]


def _window(markdown):
    return _section(markdown, "Safe maintenance window")


def _verdict(report):
    return render_operator_brief(report).splitlines()[0]


def _assert_envelope(markdown):
    assert isinstance(markdown, str)
    assert markdown.endswith("\n")
    assert not markdown.endswith("\n\n")
    assert not markdown.startswith("#")
    lines = markdown.splitlines()
    assert lines[0] in {"VERDICT: GO", "VERDICT: NO-GO", "VERDICT: HOLD"}
    assert lines[1].startswith("Scope: spec ")
    assert lines[2].startswith("Reason: ")
    assert lines[3].startswith("Affected netuids: ")


def test_breaking_report_renders_verdict_scope_netuids_actions_and_window():
    report = {
        "before_spec": 505,
        "after_spec": 507,
        "affected_netuids": [19, 1, 3, 1],
        "changes": [
            {
                "kind": "call_removed",
                "pallet": "SubtensorModule",
                "item": "sudo_set_subnet_emission_weights",
                "severity": "breaking",
                "detail": "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
            },
            {
                "kind": "storage_type_changed",
                "pallet": "SubtensorModule",
                "item": "SubnetEmissionWeights",
                "severity": "breaking",
                "detail": "Storage SubtensorModule.SubnetEmissionWeights changed type.",
            },
            {
                "kind": "pallet_removed",
                "pallet": "InfoOnlyPallet",
                "item": None,
                "severity": "info",
                "detail": "Informational only.",
            },
        ],
        "migration_guidance": [
            {
                "rule_id": "FINNEY-507-EMISSION-WEIGHTS-V2-CALL",
                "guidance": "Submit sudo_set_subnet_emission_weights_v2 with u64 weights.",
            }
        ],
        "maintenance_window": {
            "start_block": 1000,
            "end_block": 1060,
            "gap_blocks": 60,
            "block_time_s": 12,
        },
    }

    markdown = render_operator_brief(report)

    _assert_envelope(markdown)
    lines = markdown.splitlines()
    assert lines[0] == "VERDICT: NO-GO"
    assert lines[1] == "Scope: spec 505 -> 507"
    assert lines[3] == "Affected netuids: 1, 3, 19"
    assert "## Action checklist" in markdown
    items = _checklist_items(markdown)
    assert items
    assert all(line.startswith("- [ ] ") for line in items)
    assert any("sudo_set_subnet_emission_weights" in item for item in items)
    assert any("SubnetEmissionWeights" in item for item in items)
    assert any(
        "FINNEY-507-EMISSION-WEIGHTS-V2-CALL" in item
        or "Submit sudo_set_subnet_emission_weights_v2" in item
        for item in items
    )
    assert not any("InfoOnlyPallet" in item for item in items)

    window = _window(markdown)
    assert "1000" in window
    assert "1060" in window
    assert any(
        token in window
        for token in ("720", "12 minutes", "12.0 minutes", "12 min", "12.0 min", "0:12:00")
    )


def test_non_breaking_report_is_go_and_reason_says_no_breaking_changes():
    markdown = render_operator_brief({"before_spec": 506, "after_spec": 507})

    _assert_envelope(markdown)
    lines = markdown.splitlines()
    assert lines[0] == "VERDICT: GO"
    assert "no breaking changes" in lines[2].lower()


def test_explicit_verdict_overrides_breaking_signal():
    markdown = render_operator_brief({"decision": "hold", "breaking": True})

    _assert_envelope(markdown)
    assert markdown.splitlines()[0] == "VERDICT: HOLD"


def test_boolean_safety_false_is_no_go():
    markdown = render_operator_brief({"safe_to_upgrade": False, "breaking": False})

    _assert_envelope(markdown)
    assert markdown.splitlines()[0] == "VERDICT: NO-GO"


@pytest.mark.parametrize("key", ["verdict", "decision", "recommendation", "status", "upgrade_verdict"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [("go", "GO"), ("no-go", "NO-GO"), ("hold", "HOLD")],
)
def test_explicit_verdict_aliases(key, value, expected):
    assert _verdict({key: value}) == f"VERDICT: {expected}"


@pytest.mark.parametrize(
    "key",
    ["safe_to_upgrade", "safe", "proceed", "approved", "go", "upgrade_allowed"],
)
@pytest.mark.parametrize(("value", "expected"), [(True, "GO"), (False, "NO-GO")])
def test_boolean_safety_aliases(key, value, expected):
    assert _verdict({key: value}) == f"VERDICT: {expected}"


@pytest.mark.parametrize(
    ("severity", "expected"),
    [("critical", "NO-GO"), ("medium", "HOLD"), ("low", "GO")],
)
def test_severity_derived_verdicts(severity, expected):
    assert _verdict({"severity": severity}) == f"VERDICT: {expected}"


@pytest.mark.parametrize(
    ("severity", "expected"),
    [("critical", "NO-GO"), ("medium", "HOLD"), ("low", "GO")],
)
def test_risk_severity_alias(severity, expected):
    assert _verdict({"risk_severity": severity}) == f"VERDICT: {expected}"


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ({"breaking": 1}, "NO-GO"),
        ({"breaking_changes": 2}, "NO-GO"),
        ({"breaking_sdk_findings": 1}, "NO-GO"),
        ({"severity_counts": {"critical": 1}}, "NO-GO"),
        ({"severity_counts": {"medium": 1}}, "HOLD"),
        ({"severity_counts": {"low": 1}}, "GO"),
    ],
)
def test_summary_counts_drive_verdict(summary, expected):
    assert _verdict({"summary": summary}) == f"VERDICT: {expected}"


def test_breaking_flag_drives_verdict():
    assert _verdict({"breaking": True}) == "VERDICT: NO-GO"
    assert _verdict({"breaking": False}) == "VERDICT: GO"


def test_digest_shaped_report_extracts_netuids_and_window_bounds():
    report = {
        "severity_counts": {"critical": 0, "high": 1, "medium": 0, "low": 2},
        "netuids": [
            {"netuid": 19, "total_events": 3, "severity_counts": {"high": 1}},
            {"netuid": 1, "total_events": 1, "severity_counts": {"low": 1}},
        ],
        "window_start": "2026-12-07T00:00:00Z",
        "window_end": "2026-12-13T23:59:59Z",
    }

    markdown = render_operator_brief(report)

    _assert_envelope(markdown)
    assert markdown.splitlines()[3] == "Affected netuids: 1, 19"
    window = _window(markdown)
    assert "2026-12-07T00:00:00Z" in window
    assert "2026-12-13T23:59:59Z" in window


def test_roles_mapping_actions_appear_and_dedupe():
    report = {
        "roles": {
            "validator": {
                "pre_upgrade": [
                    {"action": "Stage validator build", "refs": ["a"]},
                    {"action": "Stage validator build", "refs": ["b"]},
                ]
            },
            "miner": {
                "cutover": [
                    {"action": "Restart miner", "refs": []},
                ]
            },
        }
    }

    markdown = render_operator_brief(report)

    _assert_envelope(markdown)
    items = _checklist_items(markdown)
    assert sum("Stage validator build" in item for item in items) == 1
    assert sum("Restart miner" in item for item in items) == 1


def test_duplicate_actions_across_sources_render_once():
    report = {
        "actions": ["Repeat this action"],
        "checklist": ["Repeat this action"],
        "next_steps": [{"step": "Repeat this action"}],
    }

    items = _checklist_items(render_operator_brief(report))

    assert sum("Repeat this action" in item for item in items) == 1


def test_empty_mapping_is_go_with_baseline_actions_and_fallback_window():
    markdown = render_operator_brief({})

    _assert_envelope(markdown)
    lines = markdown.splitlines()
    assert lines[0] == "VERDICT: GO"
    assert lines[1] == "Scope: spec unknown -> unknown"
    assert lines[3] == "Affected netuids: none reported"
    assert _checklist_items(markdown)
    window = _window(markdown)
    assert "60" in window
    assert "block" in window.lower()


def test_empty_netuids_and_actions_are_graceful():
    markdown = render_operator_brief({"affected_netuids": [], "actions": []})

    _assert_envelope(markdown)
    assert markdown.splitlines()[3] == "Affected netuids: none reported"
    assert _checklist_items(markdown)
    assert "## Safe maintenance window" in markdown


def test_repeated_calls_are_deterministic_and_input_is_not_mutated():
    report = {
        "before_spec": 505,
        "after_spec": 507,
        "affected_netuids": [19, 1, 3, 1],
        "subnets": [{"netuid": 7}, {"netuid": 2}],
        "actions": ["Announce the window", "Verify finality"],
        "changes": [
            {
                "kind": "call_removed",
                "pallet": "SubtensorModule",
                "item": "old_call",
                "severity": "breaking",
            }
        ],
        "maintenance_window": {"start_block": 100, "end_block": 200, "block_time_s": 12},
    }
    snapshot = copy.deepcopy(report)

    first = render_operator_brief(report)
    second = render_operator_brief(report)

    assert first == second
    assert report == snapshot


def test_netuid_and_subnet_input_order_does_not_change_output():
    def build(netuids, subnets):
        return {
            "before_spec": 505,
            "after_spec": 507,
            "affected_netuids": netuids,
            "subnets": subnets,
            "actions": ["Announce the window"],
        }

    first = render_operator_brief(
        build([19, 1, 3, 1], [{"netuid": 7}, {"netuid": 2}, {"netuid": 7}])
    )
    second = render_operator_brief(
        build([3, 1, 19], [{"netuid": 2}, {"netuid": 7}])
    )

    assert first == second


def test_whitespace_and_newline_injection_is_collapsed():
    report = {
        "actions": [
            "  Announce the upgrade\n## Injected heading\nnow  ",
            {
                "action": "First line\r\nSecond line\t end ",
                "command": "echo hi\n## Command heading",
            },
        ],
        "affected_netuids": [" 19\n", "1\t"],
        "affected_subnets": [{"netuid": 7, "name": "Alpha\n## Fake heading"}],
    }

    markdown = render_operator_brief(report)

    _assert_envelope(markdown)
    assert markdown.splitlines()[3] == "Affected netuids: 1, 7, 19"
    assert "\n## Injected heading" not in markdown
    assert "\n## Command heading" not in markdown
    assert "\n## Fake heading" not in markdown
    for line in markdown.splitlines():
        assert not line.startswith("## Injected heading")
        assert not line.startswith("## Command heading")
        assert not line.startswith("## Fake heading")


@pytest.mark.parametrize("bad", [None, [], "report", 42])
def test_non_mapping_report_is_rejected(bad):
    with pytest.raises(ValueError):
        render_operator_brief(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("before_spec", -1),
        ("after_spec", True),
        ("before_spec", "505"),
        ("from_spec", -5),
        ("to_spec", "507"),
    ],
)
def test_bad_specs_are_rejected(key, value):
    with pytest.raises(ValueError):
        render_operator_brief({key: value})


@pytest.mark.parametrize("bad", [-1, 65536, True, "abc"])
def test_bad_netuids_are_rejected(bad):
    with pytest.raises(ValueError):
        render_operator_brief({"affected_netuids": [bad]})


def test_bad_netuid_on_change_is_rejected():
    report = {
        "changes": [
            {
                "kind": "call_removed",
                "pallet": "P",
                "item": "x",
                "severity": "breaking",
                "netuid": 70000,
            }
        ]
    }
    with pytest.raises(ValueError):
        render_operator_brief(report)


def test_malformed_explicit_verdict_type_is_rejected():
    with pytest.raises(ValueError):
        render_operator_brief({"verdict": 123})


def test_malformed_maintenance_window_type_is_rejected():
    with pytest.raises(ValueError):
        render_operator_brief({"maintenance_window": 123})


def test_large_action_list_is_capped_at_twenty_with_truncation_note():
    actions = [f"Action {index:02d}" for index in range(25)]

    markdown = render_operator_brief({"actions": actions})

    _assert_envelope(markdown)
    items = _checklist_items(markdown)
    assert len(items) == 20
    assert any("Action 00" in item for item in items)
    assert any("Action 19" in item for item in items)
    assert not any("Action 20" in item for item in items)
    assert "... and 5 more action(s) in the impact report." in markdown


def test_large_netuid_list_shows_fifty_and_total_note():
    markdown = render_operator_brief({"affected_netuids": list(range(60))})

    _assert_envelope(markdown)
    line = markdown.splitlines()[3]
    numbers = [int(value) for value in re.findall(r"\d+", line)]
    assert numbers[:50] == list(range(50))
    netuid_block = markdown.split("Affected netuids: ", 1)[1].split("## Action checklist")[0]
    assert "60" in netuid_block


def test_explicit_start_end_window_strings_are_rendered():
    report = {
        "maintenance_window": {
            "start": "2026-12-18T00:00:00Z",
            "end": "2026-12-18T01:00:00Z",
        }
    }

    window = _window(render_operator_brief(report))

    assert "2026-12-18T00:00:00Z" in window
    assert "2026-12-18T01:00:00Z" in window


def test_found_false_window_does_not_present_supplied_blocks():
    report = {
        "maintenance_window": {
            "found": False,
            "start_block": 424242,
            "end_block": 434343,
        }
    }

    markdown = render_operator_brief(report)
    window = _window(markdown)

    assert "424242" not in window
    assert "434343" not in window
    assert "60" in window


@pytest.mark.parametrize("key", ["schedules", "epoch_boundaries", "boundaries"])
def test_schedule_boundaries_use_find_maintenance_window_semantics(key):
    report = {
        key: [
            {"netuid": 1, "block": 100},
            {"netuid": 1, "block": 200},
        ],
        "min_gap_blocks": 60,
    }

    window = _window(render_operator_brief(report))

    assert "100" in window
    assert "200" in window


def test_no_window_fallback_does_not_invent_exact_block_range():
    markdown = render_operator_brief({})
    window = _window(markdown)

    assert "60" in window
    assert "start_block" not in window
    assert "end_block" not in window
    assert not re.search(r"\b\d+\s*(?:-|–|—|->|to)\s*\d+\b", window)


@pytest.mark.parametrize(
    ("before_key", "after_key"),
    [
        ("before_spec", "after_spec"),
        ("from_spec", "to_spec"),
        ("current_spec", "target_spec"),
        ("source_spec", "new_spec"),
        ("old_spec", "spec_version"),
    ],
)
def test_spec_aliases(before_key, after_key):
    markdown = render_operator_brief({before_key: 1, after_key: 2})

    assert markdown.splitlines()[1] == "Scope: spec 1 -> 2"


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"impacted_netuids": ["3", 1]}, "1, 3"),
        ({"subnet_netuids": [9, 8]}, "8, 9"),
        (
            {
                "affected_subnets": [
                    1,
                    {"netuid": 2},
                    {"subnet_uid": 3},
                    {"net_uid": "4"},
                    {"uid": 5},
                    {"id": 6},
                ]
            },
            "1, 2, 3, 4, 5, 6",
        ),
        ({"netuids": {5: {"events": 1}, "2": {"events": 2}}}, "2, 5"),
        ({"subnets": {"1": {"netuid": 1}, "3": {}}}, "1, 3"),
        ({"impacts": [{"netuid": 4}]}, "4"),
        ({"affected": [{"uid": 6}]}, "6"),
        (
            {
                "changes": [
                    {
                        "kind": "call_removed",
                        "pallet": "P",
                        "item": "x",
                        "severity": "breaking",
                        "netuid": 11,
                    },
                    {
                        "kind": "storage_removed",
                        "pallet": "P",
                        "item": "y",
                        "severity": "breaking",
                        "netuid": "12",
                    },
                ]
            },
            "11, 12",
        ),
        (
            {
                "findings": [
                    {
                        "rule_id": "SDK999",
                        "relpath": "a.py",
                        "line": 1,
                        "migration_hint": "Migrate it.",
                        "netuid": 13,
                    }
                ]
            },
            "13",
        ),
    ],
)
def test_netuid_sources_and_forms(report, expected):
    markdown = render_operator_brief(report)

    _assert_envelope(markdown)
    assert markdown.splitlines()[3] == f"Affected netuids: {expected}"


@pytest.mark.parametrize(
    "key",
    [
        "action_checklist",
        "actions",
        "action_items",
        "checklist",
        "recommended_actions",
        "next_steps",
    ],
)
def test_action_source_aliases(key):
    markdown = render_operator_brief({key: [f"Do {key}"]})

    assert any(f"Do {key}" in item for item in _checklist_items(markdown))


@pytest.mark.parametrize("field", ["action", "step", "text", "description", "title", "name"])
def test_action_mapping_text_fields(field):
    report = {"actions": [{field: f"Do {field}", "refs": ["ref-1"]}]}

    items = _checklist_items(render_operator_brief(report))

    assert any(f"Do {field}" in item for item in items)


def test_migration_guidance_and_sdk_findings_become_actions():
    report = {
        "migration_guidance": [
            {"rule_id": "RULE-1", "guidance": "Do the documented migration."}
        ],
        "sdk_findings": [
            {
                "rule_id": "SDK001",
                "relpath": "owner/emit.py",
                "line": 12,
                "migration_hint": "Use the new API.",
            }
        ],
    }

    items = _checklist_items(render_operator_brief(report))

    assert any("RULE-1" in item and "Do the documented migration." in item for item in items)
    assert any(
        "SDK001" in item and "owner/emit.py" in item and "Use the new API." in item
        for item in items
    )


@pytest.mark.parametrize(
    "key",
    [
        "safe_maintenance_window",
        "maintenance_window",
        "safe_window",
        "maintenance",
        "window",
    ],
)
@pytest.mark.parametrize(
    ("start_key", "end_key"),
    [
        ("start", "end"),
        ("start_utc", "end_utc"),
        ("window_start", "window_end"),
        ("start_time", "end_time"),
    ],
)
def test_maintenance_window_aliases_and_bound_fields(key, start_key, end_key):
    start = f"{start_key}-value"
    end = f"{end_key}-value"
    report = {key: {start_key: start, end_key: end}}

    window = _window(render_operator_brief(report))

    assert start in window
    assert end in window


@pytest.mark.parametrize(
    "key",
    [
        "safe_maintenance_window",
        "maintenance_window",
        "safe_window",
        "maintenance",
        "window",
    ],
)
def test_maintenance_window_string_form(key):
    report = {key: "Saturday 00:00-01:00 UTC"}

    window = _window(render_operator_brief(report))

    assert "Saturday 00:00-01:00 UTC" in window


def test_top_level_block_window_is_rendered():
    report = {"start_block": 50, "end_block": 110, "block_time_s": 6}

    window = _window(render_operator_brief(report))

    assert "50" in window
    assert "110" in window


@pytest.mark.parametrize("key", ["allowed_at", "next_allowed_window"])
def test_allowed_window_aliases(key):
    report = {key: "2026-12-25T00:00:00Z"}

    window = _window(render_operator_brief(report))

    assert "2026-12-25T00:00:00Z" in window