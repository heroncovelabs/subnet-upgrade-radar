import copy

import pytest

from subnet_upgrade_radar.runtime_upgrade_compat_diff import (
    CompatFinding,
    diff_runtime_compat,
    render_upstream_pr_reproducer,
)


BEFORE = {
    "spec_version": 505,
    "pallets": {
        "Balances": {
            "calls": ["transfer_allow_death", "force_transfer"],
            "storage": {"TotalIssuance": "u128"},
        },
        "SubtensorModule": {
            "calls": ["set_weights", "burned_register"],
            "storage": {"SubnetEmissionWeights": "Vec<u16>", "TotalStake": "u64"},
        },
    },
}


def _after():
    return {
        "spec_version": 506,
        "pallets": {
            "Balances": {
                "calls": ["transfer_allow_death", "force_transfer"],
                "storage": {"TotalIssuance": "u128"},
            },
            "SubtensorModule": {
                "calls": ["set_weights", "burned_register", "commit_weights"],
                "storage": {"SubnetEmissionWeights": "Vec<u64>", "StakeWeight": "Vec<u16>"},
            },
        },
    }


def _by_path(findings):
    return {finding.path: finding for finding in findings}


def test_noop_diff_is_empty():
    assert diff_runtime_compat(BEFORE, copy.deepcopy(BEFORE)) == []
    assert diff_runtime_compat({}, {}) == []
    assert diff_runtime_compat(BEFORE, BEFORE) == []


def test_mapping_order_does_not_change_findings():
    shuffled = {
        "pallets": {
            "SubtensorModule": {
                "storage": {"TotalStake": "u64", "SubnetEmissionWeights": "Vec<u16>"},
                "calls": ["burned_register", "set_weights"],
            },
            "Balances": {
                "storage": {"TotalIssuance": "u128"},
                "calls": ["force_transfer", "transfer_allow_death"],
            },
        },
        "spec_version": 505,
    }
    assert diff_runtime_compat(shuffled, BEFORE) == []


def test_additive_changes_are_classified_as_additive():
    findings = diff_runtime_compat(BEFORE, _after())
    additive = {f.path: f for f in findings if f.severity == "additive"}
    assert additive == {
        "pallets.SubtensorModule.calls.commit_weights": CompatFinding(
            path="pallets.SubtensorModule.calls.commit_weights",
            before=None,
            after=True,
            severity="additive",
        ),
        "pallets.SubtensorModule.storage.StakeWeight": CompatFinding(
            path="pallets.SubtensorModule.storage.StakeWeight",
            before=None,
            after="Vec<u16>",
            severity="additive",
        ),
    }


def test_breaking_changes_cover_storage_type_changes_and_removals():
    findings = diff_runtime_compat(BEFORE, _after())
    breaking = {f.path: f for f in findings if f.severity == "breaking"}
    assert breaking == {
        "spec_version": CompatFinding(
            path="spec_version", before=505, after=506, severity="breaking"
        ),
        "pallets.SubtensorModule.storage.SubnetEmissionWeights": CompatFinding(
            path="pallets.SubtensorModule.storage.SubnetEmissionWeights",
            before="Vec<u16>",
            after="Vec<u64>",
            severity="breaking",
        ),
        "pallets.SubtensorModule.storage.TotalStake": CompatFinding(
            path="pallets.SubtensorModule.storage.TotalStake",
            before="u64",
            after=None,
            severity="breaking",
        ),
    }


def test_removed_call_is_breaking():
    after = _after()
    after["pallets"]["SubtensorModule"]["calls"] = ["set_weights"]
    findings = diff_runtime_compat(BEFORE, after)
    removed = _by_path(findings)["pallets.SubtensorModule.calls.burned_register"]
    assert removed == CompatFinding(
        path="pallets.SubtensorModule.calls.burned_register",
        before=True,
        after=None,
        severity="breaking",
    )


def test_changed_call_signature_is_breaking():
    before = {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": {"set_weights": ["u16", "Vec<u16>"]},
                "storage": {},
            }
        },
    }
    after = {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": {"set_weights": ["u16", "Vec<u64>"], "commit_weights": ["Vec<u16>"]},
                "storage": {},
            }
        },
    }
    findings = diff_runtime_compat(before, after)
    by_path = _by_path(findings)
    assert by_path["pallets.SubtensorModule.calls.set_weights.1"] == CompatFinding(
        path="pallets.SubtensorModule.calls.set_weights.1",
        before="Vec<u16>",
        after="Vec<u64>",
        severity="breaking",
    )
    assert by_path["pallets.SubtensorModule.calls.commit_weights"] == CompatFinding(
        path="pallets.SubtensorModule.calls.commit_weights",
        before=None,
        after=["Vec<u16>"],
        severity="additive",
    )


def test_list_and_mapping_spellings_of_pallets_agree():
    before_list = {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": [{"name": "set_weights", "args": ["u16", "Vec<u16>"]}, "burned_register"],
                "storage": [{"name": "SubnetEmissionWeights", "type": "Vec<u16>"}],
            }
        },
    }
    after_mapping = {
        "spec_version": 506,
        "pallets": {
            "SubtensorModule": {
                "calls": {"set_weights": ["u16", "Vec<u64>"], "burned_register": True},
                "storage": {"SubnetEmissionWeights": "Vec<u64>", "StakeWeight": "Vec<u16>"},
            }
        },
    }
    paths = [(f.path, f.severity) for f in diff_runtime_compat(before_list, after_mapping)]
    assert paths == [
        ("pallets.SubtensorModule.calls.set_weights.1", "breaking"),
        ("pallets.SubtensorModule.storage.StakeWeight", "additive"),
        ("pallets.SubtensorModule.storage.SubnetEmissionWeights", "breaking"),
        ("spec_version", "breaking"),
    ]


def test_new_pallet_is_reported_at_pallet_path():
    after = _after()
    after["pallets"]["Crowdloan"] = {"calls": ["contribute"], "storage": {"Funds": "u128"}}
    findings = diff_runtime_compat(BEFORE, after)
    crowdloan = _by_path(findings)["pallets.Crowdloan"]
    assert crowdloan == CompatFinding(
        path="pallets.Crowdloan",
        before=None,
        after={"calls": ["contribute"], "storage": {"Funds": "u128"}},
        severity="additive",
    )


def test_findings_are_sorted_by_path():
    findings = diff_runtime_compat(BEFORE, _after())
    paths = [f.path for f in findings]
    assert paths == sorted(paths)
    assert paths == [
        "pallets.SubtensorModule.calls.commit_weights",
        "pallets.SubtensorModule.storage.StakeWeight",
        "pallets.SubtensorModule.storage.SubnetEmissionWeights",
        "pallets.SubtensorModule.storage.TotalStake",
        "spec_version",
    ]


def test_render_reproducer_matches_expected_markdown():
    findings = diff_runtime_compat(BEFORE, _after())
    markdown = render_upstream_pr_reproducer(findings, "Runtime 505 -> 506 compat")
    assert markdown == (
        "# Runtime 505 -> 506 compat\n"
        "\n"
        "- Findings: 5\n"
        "- Breaking: 3\n"
        "- Additive: 2\n"
        "\n"
        "## 1. `pallets.SubtensorModule.calls.commit_weights`\n"
        "\n"
        "- Path: `pallets.SubtensorModule.calls.commit_weights`\n"
        "- Severity: **additive**\n"
        "\n"
        "### Before\n"
        "\n"
        "```json\n"
        "null\n"
        "```\n"
        "\n"
        "### After\n"
        "\n"
        "```json\n"
        "true\n"
        "```\n"
        "\n"
        "## 2. `pallets.SubtensorModule.storage.StakeWeight`\n"
        "\n"
        "- Path: `pallets.SubtensorModule.storage.StakeWeight`\n"
        "- Severity: **additive**\n"
        "\n"
        "### Before\n"
        "\n"
        "```json\n"
        "null\n"
        "```\n"
        "\n"
        "### After\n"
        "\n"
        "```json\n"
        '"Vec<u16>"\n'
        "```\n"
        "\n"
        "## 3. `pallets.SubtensorModule.storage.SubnetEmissionWeights`\n"
        "\n"
        "- Path: `pallets.SubtensorModule.storage.SubnetEmissionWeights`\n"
        "- Severity: **breaking**\n"
        "\n"
        "### Before\n"
        "\n"
        "```json\n"
        '"Vec<u16>"\n'
        "```\n"
        "\n"
        "### After\n"
        "\n"
        "```json\n"
        '"Vec<u64>"\n'
        "```\n"
        "\n"
        "## 4. `pallets.SubtensorModule.storage.TotalStake`\n"
        "\n"
        "- Path: `pallets.SubtensorModule.storage.TotalStake`\n"
        "- Severity: **breaking**\n"
        "\n"
        "### Before\n"
        "\n"
        "```json\n"
        '"u64"\n'
        "```\n"
        "\n"
        "### After\n"
        "\n"
        "```json\n"
        "null\n"
        "```\n"
        "\n"
        "## 5. `spec_version`\n"
        "\n"
        "- Path: `spec_version`\n"
        "- Severity: **breaking**\n"
        "\n"
        "### Before\n"
        "\n"
        "```json\n"
        "505\n"
        "```\n"
        "\n"
        "### After\n"
        "\n"
        "```json\n"
        "506\n"
        "```\n"
    )


def test_render_reproducer_is_order_independent():
    findings = diff_runtime_compat(BEFORE, _after())
    forward = render_upstream_pr_reproducer(findings, "Runtime 505 -> 506 compat")
    backward = render_upstream_pr_reproducer(list(reversed(findings)), "Runtime 505 -> 506 compat")
    assert forward == backward
    # Findings also appear sorted by path inside the document.
    positions = [forward.index(f"`{finding.path}`") for finding in findings]
    assert positions == sorted(positions)


def test_render_reproducer_accepts_mapping_findings_and_empty_list():
    finding = CompatFinding(
        path="pallets.SubtensorModule.storage.SubnetEmissionWeights",
        before="Vec<u16>",
        after="Vec<u64>",
        severity="breaking",
    )
    as_mapping = {
        "path": finding.path,
        "before": finding.before,
        "after": finding.after,
        "severity": finding.severity,
    }
    assert render_upstream_pr_reproducer([as_mapping], "Compat") == render_upstream_pr_reproducer(
        [finding], "Compat"
    )
    empty = render_upstream_pr_reproducer([], "No changes")
    assert empty.startswith("# No changes\n")
    assert "```json" not in empty


def test_render_reproducer_formats_nested_values_as_json():
    finding = CompatFinding(
        path="pallets.Crowdloan",
        before=None,
        after={"storage": {"Funds": "u128"}, "calls": ["contribute"]},
        severity="additive",
    )
    markdown = render_upstream_pr_reproducer([finding], "Nested")
    assert (
        "### After\n"
        "\n"
        "```json\n"
        "{\n"
        '  "calls": [\n'
        '    "contribute"\n'
        "  ],\n"
        '  "storage": {\n'
        '    "Funds": "u128"\n'
        "  }\n"
        "}\n"
        "```\n"
    ) in markdown


@pytest.mark.parametrize("title", ["", "   ", None])
def test_render_reproducer_rejects_empty_title(title):
    with pytest.raises(ValueError):
        render_upstream_pr_reproducer([], title)
