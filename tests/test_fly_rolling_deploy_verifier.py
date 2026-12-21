"""Deterministic tests for the multi-machine rolling deploy verifier."""

from __future__ import annotations

import json

import pytest

from subnet_upgrade_radar.fly_rolling_deploy_verifier import (
    MachineCheck,
    RollingDeployReport,
    verify_rolling_deploy,
)

TARGET_TAG = "v2.8.0"
TARGET_SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"


def _machine(
    name: str = "node-a",
    *,
    release_tag: str = TARGET_TAG,
    git_sha: str = TARGET_SHA,
    ready: bool = True,
    reachable: bool = True,
    readiness_checks: dict[str, bool] | None = None,
):
    record = {
        "machine": name,
        "release_tag": release_tag,
        "git_sha": git_sha,
        "ready": ready,
        "reachable": reachable,
    }
    if readiness_checks is not None:
        record["readiness_checks"] = readiness_checks
    return record


def _verify(machines, **overrides):
    kwargs = {"target_release_tag": TARGET_TAG, "target_git_sha": TARGET_SHA}
    kwargs.update(overrides)
    return verify_rolling_deploy(machines, **kwargs)


def test_all_machines_converged_is_healthy_and_passed():
    report = _verify([_machine("node-b"), _machine("node-a")])

    assert isinstance(report, RollingDeployReport)
    assert report.converged is True
    assert report.passed is True
    assert report.total_machines == 2
    assert report.healthy_count == 2
    assert report.unhealthy_count == 0
    assert report.healthy_machines == ("node-a", "node-b")
    assert report.unhealthy_machines == ()
    assert report.reasons == ()
    assert all(isinstance(machine, MachineCheck) and machine.healthy for machine in report.machines)


def test_machine_results_are_sorted_by_machine_id_for_any_input_order():
    machines = [
        _machine("zone-9"),
        _machine("zone-2"),
        _machine("zone-5"),
    ]
    forward = _verify(machines)
    backward = _verify(list(reversed(machines)))

    assert [machine.machine for machine in forward.machines] == [
        "zone-2",
        "zone-5",
        "zone-9",
    ]
    assert forward == backward


def test_release_tag_is_trimmed_and_whitespace_normalized():
    report = _verify([_machine(release_tag="  v2.8.0  ")])
    assert report.converged is True
    assert report.machines[0].release_tag == "v2.8.0"


def test_wrong_release_tag_is_reported_with_exact_reason():
    report = _verify([_machine("node-a", release_tag="v2.7.0")])

    assert report.converged is False
    assert report.passed is False
    assert report.unhealthy_machines == ("node-a",)
    machine = report.machines[0]
    assert machine.reasons == (
        "release_tag 'v2.7.0' does not match target 'v2.8.0'",
    )
    assert report.reasons == (
        "node-a: release_tag 'v2.7.0' does not match target 'v2.8.0'",
    )


def test_wrong_git_sha_is_reported():
    report = _verify([_machine("node-a", git_sha=OTHER_SHA)])

    assert report.converged is False
    assert report.machines[0].reasons == (
        f"git_sha {OTHER_SHA!r} does not match target {TARGET_SHA!r}",
    )


def test_git_sha_comparison_is_case_insensitive():
    report = _verify([_machine("node-a", git_sha=TARGET_SHA.upper())])
    assert report.converged is True
    assert report.machines[0].git_sha == TARGET_SHA


def test_full_64_character_git_sha_is_supported_for_both_target_and_machine():
    sha256 = "a" * 64
    report = _verify([_machine("node-a", git_sha=sha256)], target_git_sha=sha256)
    assert report.converged is True
    assert report.target_git_sha == sha256


def test_short_machine_git_sha_matches_target_prefix():
    report = _verify([_machine("node-a", git_sha=TARGET_SHA[:12])])
    assert report.converged is True
    assert report.machines[0].git_sha == TARGET_SHA[:12]


def test_short_machine_git_sha_that_is_not_a_target_prefix_fails():
    report = _verify([_machine("node-a", git_sha=TARGET_SHA[:12].replace("0", "f"))])
    assert report.converged is False
    assert "does not match target" in report.machines[0].reasons[0]


def test_ready_false_is_reported_even_when_identity_matches():
    report = _verify([_machine("node-a", ready=False)])

    assert report.converged is False
    assert report.machines[0].reasons == ("readiness probe did not pass",)


def test_failed_readiness_checks_are_reported_sorted():
    report = _verify(
        [
            _machine(
                "node-a",
                readiness_checks={"peer_sync": False, "rpc_health": True, "axon": False},
            )
        ]
    )

    assert report.converged is False
    assert report.machines[0].readiness_checks == (
        ("axon", False),
        ("peer_sync", False),
        ("rpc_health", True),
    )
    assert report.machines[0].reasons == (
        "readiness checks failed: axon, peer_sync",
    )


def test_all_passing_readiness_checks_remain_healthy():
    report = _verify(
        [_machine("node-a", readiness_checks={"rpc": True, "axon": True})]
    )
    assert report.converged is True
    assert report.machines[0].reasons == ()


def test_unreachable_machine_fails_even_when_other_fields_are_valid():
    report = _verify([_machine("node-a", reachable=False)])

    assert report.converged is False
    assert report.machines[0].reasons == ("machine is unreachable",)
    assert report.machines[0].reachable is False


def test_multiple_failures_keep_a_fixed_reason_order():
    report = _verify(
        [
            _machine(
                "node-a",
                release_tag="v2.7.0",
                git_sha=OTHER_SHA,
                ready=False,
                reachable=False,
                readiness_checks={"axon": False},
            )
        ]
    )

    assert report.machines[0].reasons == (
        "machine is unreachable",
        "release_tag 'v2.7.0' does not match target 'v2.8.0'",
        f"git_sha {OTHER_SHA!r} does not match target {TARGET_SHA!r}",
        "readiness probe did not pass",
        "readiness checks failed: axon",
    )


def test_mixed_fleet_reports_healthy_and_unhealthy_machine_lists():
    report = _verify(
        [
            _machine("node-c", release_tag="v2.7.0"),
            _machine("node-a"),
            _machine("node-b", ready=False),
        ]
    )

    assert report.total_machines == 3
    assert report.healthy_count == 1
    assert report.unhealthy_count == 2
    assert report.healthy_machines == ("node-a",)
    assert report.unhealthy_machines == ("node-b", "node-c")
    assert [machine.machine for machine in report.machines] == [
        "node-a",
        "node-b",
        "node-c",
    ]
    assert len(report.reasons) == 2


def test_generator_input_is_supported():
    report = _verify(_machine(name) for name in ("node-a", "node-b"))
    assert report.converged is True


def test_release_tag_and_git_sha_alias_keywords_are_supported():
    report = verify_rolling_deploy(
        [_machine()],
        release_tag=TARGET_TAG,
        git_sha=TARGET_SHA,
    )
    assert report.converged is True
    assert report.target_release_tag == TARGET_TAG
    assert report.target_git_sha == TARGET_SHA


def test_conflicting_target_aliases_raise_value_error():
    with pytest.raises(ValueError, match="not both"):
        _verify(
            [_machine()],
            target_release_tag=TARGET_TAG,
            release_tag=TARGET_TAG,
        )
    with pytest.raises(ValueError, match="not both"):
        _verify(
            [_machine()],
            target_git_sha=TARGET_SHA,
            git_sha=TARGET_SHA,
        )


def test_to_dict_is_json_serializable_and_stable():
    report = _verify(
        [_machine("node-b", readiness_checks={"rpc": True, "axon": False})]
    )

    data = report.to_dict()
    assert data["target_release_tag"] == TARGET_TAG
    assert data["target_git_sha"] == TARGET_SHA
    assert data["total_machines"] == 1
    assert data["healthy_count"] == 0
    assert data["unhealthy_count"] == 1
    assert data["converged"] is False
    assert data["healthy_machines"] == []
    assert data["unhealthy_machines"] == ["node-b"]
    assert data["machines"][0]["readiness_checks"] == {"axon": False, "rpc": True}
    assert json.loads(json.dumps(data)) == data


def test_dataclasses_are_frozen():
    report = _verify([_machine()])
    with pytest.raises(AttributeError):
        report.converged = False  # type: ignore[misc]
    with pytest.raises(AttributeError):
        report.machines[0].healthy = False  # type: ignore[misc]


def test_empty_machine_list_is_rejected_by_default():
    with pytest.raises(ValueError, match="at least one machine"):
        _verify([])


def test_empty_machine_list_can_return_unconverged_reason_when_allowed():
    report = _verify([], require_non_empty=False)
    assert report.total_machines == 0
    assert report.healthy_count == 0
    assert report.unhealthy_count == 0
    assert report.converged is False
    assert report.passed is False
    assert report.machines == ()
    assert report.reasons == ("no machines provided",)


@pytest.mark.parametrize("bad_target_tag", ["", "   ", None, 7])
def test_invalid_target_release_tag_raises_value_error(bad_target_tag):
    with pytest.raises(ValueError):
        _verify([_machine()], target_release_tag=bad_target_tag)


@pytest.mark.parametrize(
    "bad_target_sha",
    ["", "xyz", "abc123", "g" * 40, "a" * 39, "a" * 65, None, 123],
)
def test_invalid_target_git_sha_raises_value_error(bad_target_sha):
    with pytest.raises(ValueError):
        _verify([_machine()], target_git_sha=bad_target_sha)


@pytest.mark.parametrize("bad_machines", ["not-a-list", b"bytes", {"machine": "node-a"}, 42])
def test_non_iterable_or_mapping_machines_input_raises_type_error(bad_machines):
    with pytest.raises(TypeError):
        _verify(bad_machines)


def test_non_bool_require_non_empty_raises_type_error():
    with pytest.raises(TypeError):
        _verify([_machine()], require_non_empty="yes")


@pytest.mark.parametrize("bad_machine", ["node-a", None, 42, ["node-a"]])
def test_non_mapping_machine_entry_raises_value_error(bad_machine):
    with pytest.raises(ValueError, match="must be a mapping"):
        _verify([bad_machine])


def test_missing_machine_id_raises_value_error():
    machine = _machine()
    del machine["machine"]
    with pytest.raises(ValueError, match="must be a non-empty string"):
        _verify([machine])


@pytest.mark.parametrize("field", ["release_tag", "git_sha", "ready"])
def test_missing_required_machine_field_raises_value_error(field):
    machine = _machine()
    del machine[field]
    with pytest.raises(ValueError, match="missing required field"):
        _verify([machine])


@pytest.mark.parametrize("bad_name", ["", "   ", None, 7])
def test_invalid_machine_id_raises_value_error(bad_name):
    with pytest.raises(ValueError):
        _verify([_machine(bad_name)])


def test_duplicate_machine_id_raises_value_error():
    with pytest.raises(ValueError, match="duplicate machine id"):
        _verify([_machine("node-a"), _machine("node-a")])


def test_duplicate_machine_id_after_trimming_raises_value_error():
    with pytest.raises(ValueError, match="duplicate machine id"):
        _verify([_machine("node-a"), _machine("  node-a  ")])


@pytest.mark.parametrize("bad_tag", ["", "   ", None, 9])
def test_invalid_machine_release_tag_raises_value_error(bad_tag):
    with pytest.raises(ValueError):
        _verify([_machine(release_tag=bad_tag)])


@pytest.mark.parametrize(
    "bad_sha",
    ["", "xyz1234", "abc123", "a" * 6, "g" * 40, "a" * 65, "0x" + "a" * 40, None, 123],
)
def test_invalid_machine_git_sha_raises_value_error(bad_sha):
    with pytest.raises(ValueError):
        _verify([_machine(git_sha=bad_sha)])


@pytest.mark.parametrize("bad_ready", ["true", 1, 0, None])
def test_non_bool_ready_raises_value_error(bad_ready):
    with pytest.raises(ValueError):
        _verify([_machine(ready=bad_ready)])


@pytest.mark.parametrize("bad_reachable", ["false", 1, 0, None])
def test_non_bool_reachable_raises_value_error(bad_reachable):
    with pytest.raises(ValueError):
        _verify([_machine(reachable=bad_reachable)])


@pytest.mark.parametrize("bad_checks", [[], "rpc", "1", 7])
def test_invalid_readiness_checks_container_raises_value_error(bad_checks):
    with pytest.raises(ValueError):
        _verify([_machine(readiness_checks=bad_checks)])


@pytest.mark.parametrize(
    "bad_checks",
    [
        {"": True},
        {"   ": True},
        {7: True},
        {"rpc": "yes"},
        {"rpc": 1},
        {"rpc": None},
        {"RPC": True, "rpc": True},
    ],
)
def test_invalid_readiness_check_entries_raise_value_error(bad_checks):
    with pytest.raises(ValueError):
        _verify([_machine(readiness_checks=bad_checks)])
