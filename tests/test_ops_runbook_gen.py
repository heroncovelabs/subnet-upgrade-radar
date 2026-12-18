import pytest

from subnet_upgrade_radar.ops_runbook_gen import render_upgrade_runbook

RELEASE = {
    "version": "v2.1.0",
    "network": "finney",
    "spec_version": 506,
    "previous_version": "v2.0.3",
}
FLEET = [
    {"id": "val-2", "role": "validator", "current_version": "v2.0.3"},
    {"id": "miner-1", "role": "miner", "current_version": "v2.0.3"},
    {"id": "val-1", "role": "validator", "current_version": "v2.0.3", "canary": True},
]


def _section(runbook, title):
    body = runbook.split(f"## {title}\n", 1)[1]
    return body.split("\n## ", 1)[0]


def test_renders_full_runbook():
    assert render_upgrade_runbook(RELEASE, FLEET) == (
        "# Upgrade runbook: finney v2.1.0\n"
        "\n"
        "- Target version: v2.1.0\n"
        "- Target spec_version: 506\n"
        "- Rollback version: v2.0.3\n"
        "- Breaking release: no\n"
        "- Fleet: 3 nodes (3 to upgrade, 0 already on target)\n"
        "\n"
        "## Pre-flight\n"
        "\n"
        "- [ ] Announce the finney upgrade window to v2.1.0 to affected operators.\n"
        "- [ ] Stage the v2.1.0 binary on every node and verify its checksum.\n"
        "- [ ] Snapshot node configuration and chain data so a rollback can restore them.\n"
        "- [ ] Confirm monitoring and alerting are healthy before touching any node.\n"
        "- [ ] Keep the v2.0.3 binary available for rollback.\n"
        "\n"
        "## Rolling upgrade\n"
        "\n"
        "### Step 1: `val-1` (validator, canary)\n"
        "\n"
        "- [ ] Drain `val-1` from serving traffic.\n"
        "- [ ] Stop the node, install v2.1.0 (from v2.0.3) and restart it.\n"
        "- [ ] Confirm `val-1` is synced and healthy before continuing.\n"
        "- [ ] Soak canary `val-1` and review metrics before proceeding.\n"
        "\n"
        "### Step 2: `miner-1` (miner)\n"
        "\n"
        "- [ ] Drain `miner-1` from serving traffic.\n"
        "- [ ] Stop the node, install v2.1.0 (from v2.0.3) and restart it.\n"
        "- [ ] Confirm `miner-1` is synced and healthy before continuing.\n"
        "\n"
        "### Step 3: `val-2` (validator)\n"
        "\n"
        "- [ ] Drain `val-2` from serving traffic.\n"
        "- [ ] Stop the node, install v2.1.0 (from v2.0.3) and restart it.\n"
        "- [ ] Confirm `val-2` is synced and healthy before continuing.\n"
        "\n"
        "## Verification\n"
        "\n"
        "- [ ] Confirm `val-1` reports version v2.1.0.\n"
        "- [ ] Confirm `miner-1` reports version v2.1.0.\n"
        "- [ ] Confirm `val-2` reports version v2.1.0.\n"
        "- [ ] Confirm the chain reports spec_version 506.\n"
        "- [ ] Confirm every node is peering and keeping up with the chain head.\n"
        "- [ ] Confirm error rates and alerts are back to their pre-upgrade baseline.\n"
        "\n"
        "## Rollback\n"
        "\n"
        "- [ ] Halt the rolling upgrade; do not upgrade any further nodes.\n"
        "- [ ] Reinstall v2.0.3 on `val-2`, restore its snapshot if needed, and restart it.\n"
        "- [ ] Reinstall v2.0.3 on `miner-1`, restore its snapshot if needed, and restart it.\n"
        "- [ ] Reinstall v2.0.3 on `val-1`, restore its snapshot if needed, and restart it.\n"
        "- [ ] Confirm every rolled-back node reports v2.0.3 and is synced.\n"
        "- [ ] Record the failure and notify operators that the upgrade was rolled back.\n"
    )


def test_output_is_independent_of_input_order():
    expected = render_upgrade_runbook(RELEASE, FLEET)
    assert render_upgrade_runbook(RELEASE, list(reversed(FLEET))) == expected
    assert render_upgrade_runbook(RELEASE, iter(FLEET)) == expected
    assert render_upgrade_runbook(RELEASE, FLEET) == expected


def test_does_not_mutate_inputs():
    release = dict(RELEASE)
    fleet = [dict(node) for node in FLEET]
    render_upgrade_runbook(release, fleet)
    assert release == RELEASE
    assert fleet == FLEET


def test_nodes_already_on_target_are_skipped():
    fleet = FLEET + [{"id": "miner-0", "role": "miner", "current_version": "v2.1.0"}]
    runbook = render_upgrade_runbook(RELEASE, fleet)
    assert "- Fleet: 4 nodes (3 to upgrade, 1 already on target)" in runbook
    assert "- Skipped (already on v2.1.0): `miner-0` (miner)" in runbook
    assert "`miner-0`" not in _section(runbook, "Verification")
    assert "`miner-0`" not in _section(runbook, "Rollback")
    assert "### Step 4" not in runbook


def test_all_nodes_on_target():
    fleet = [{"id": "a", "current_version": "v2.1.0"}]
    runbook = render_upgrade_runbook(RELEASE, fleet)
    assert "- No nodes require an upgrade." in _section(runbook, "Rolling upgrade")
    assert _section(runbook, "Rollback") == "\n- Nothing to roll back.\n"
    assert "reports version" not in _section(runbook, "Verification")


def test_empty_fleet():
    runbook = render_upgrade_runbook({"version": "1.0"}, [])
    assert "- Fleet: 0 nodes (0 to upgrade, 0 already on target)" in runbook
    assert "- No nodes require an upgrade." in runbook
    assert "- Skipped" not in runbook
    assert runbook.endswith("- Nothing to roll back.\n")


def test_minimal_release_uses_defaults():
    runbook = render_upgrade_runbook({"version": "1.0"}, [{"id": "n1"}])
    assert runbook.startswith("# Upgrade runbook: finney 1.0\n")
    assert "- Target spec_version: unknown" in runbook
    assert "- Rollback version: unknown" in runbook
    assert "### Step 1: `n1` (node)" in runbook
    assert "install 1.0 (from unknown)" in runbook
    assert "Record the last known-good version; none was provided for rollback." in runbook
    assert "Record the current version of: n1." in runbook
    assert "spec_version" not in _section(runbook, "Verification")
    assert "Reinstall the last known-good version on `n1`" in runbook


def test_breaking_release_adds_preflight_step():
    runbook = render_upgrade_runbook(dict(RELEASE, breaking=True), FLEET)
    assert "- Breaking release: yes" in runbook
    assert "Review the breaking changes" in _section(runbook, "Pre-flight")
    assert "Review the breaking changes" not in render_upgrade_runbook(RELEASE, FLEET)


def test_sections_appear_in_order():
    runbook = render_upgrade_runbook(RELEASE, FLEET)
    positions = [
        runbook.index(f"## {title}\n")
        for title in ("Pre-flight", "Rolling upgrade", "Verification", "Rollback")
    ]
    assert positions == sorted(positions)


def test_whitespace_in_values_cannot_break_layout():
    release = {"version": " v2.1.0\n## Injected ", "network": "  test\nnet "}
    fleet = [{"id": "node\n# x", "role": "  "}]
    runbook = render_upgrade_runbook(release, fleet)
    assert runbook.startswith("# Upgrade runbook: test net v2.1.0 ## Injected\n")
    assert "### Step 1: `node # x` (node)" in runbook
    assert "\n## Injected" not in runbook
    assert "\n# x" not in runbook


@pytest.mark.parametrize(
    "release, message",
    [
        (None, "release_info must be a mapping"),
        ({}, "non-empty string version"),
        ({"version": "   "}, "non-empty string version"),
        ({"version": 2}, "version must be a string"),
        ({"version": "1", "spec_version": -1}, "spec_version"),
        ({"version": "1", "spec_version": True}, "spec_version"),
        ({"version": "1", "spec_version": "506"}, "spec_version"),
        ({"version": "1", "breaking": "yes"}, "breaking must be a bool"),
        ({"version": "1", "network": 7}, "network must be a string"),
    ],
)
def test_rejects_malformed_release(release, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_runbook(release, [])


@pytest.mark.parametrize(
    "fleet, message",
    [
        (None, "fleet_nodes must be a sequence"),
        ("node-1", "fleet_nodes must be a sequence"),
        ({"id": "n1"}, "fleet_nodes must be a sequence"),
        (["n1"], r"fleet_nodes\[0\] must be a mapping"),
        ([{}], r"fleet_nodes\[0\] must have a non-empty string id"),
        ([{"id": "a"}, {"id": " a "}], r"fleet_nodes\[1\] has a duplicate id"),
        ([{"id": "a", "canary": 1}], "canary must be a bool"),
        ([{"id": "a", "current_version": 2}], "current_version must be a string"),
    ],
)
def test_rejects_malformed_fleet(fleet, message):
    with pytest.raises(ValueError, match=message):
        render_upgrade_runbook(RELEASE, fleet)


def test_errors_do_not_echo_values():
    secret = "hunter2"
    with pytest.raises(ValueError) as excinfo:
        render_upgrade_runbook(RELEASE, [{"id": secret}, {"id": secret}])
    assert secret not in str(excinfo.value)
