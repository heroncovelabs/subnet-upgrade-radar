import copy

import pytest

from subnet_upgrade_radar.capability_map.supplier_swap_verifier import (
    SwapIssue,
    verify_supplier_swap,
)


def _run(status="passed", workflow="wf-1", output="out-1"):
    return {"status": status, "workflow_digest": workflow, "output_digest": output}


def _test(name="scan_finney", baseline=None, candidate=None):
    return {
        "name": name,
        "baseline": baseline if baseline is not None else _run(),
        "candidate": candidate if candidate is not None else _run(),
    }


def _report(**overrides):
    report = {
        "phase": 1,
        "capability": "metadata.fetch",
        "baseline_provider": {"name": "rpc-a", "capabilities": ["metadata.fetch"]},
        "candidate_provider": {
            "name": "rpc-b",
            "capabilities": ["metadata.fetch", "blocks.stream"],
        },
        "tests": [_test(), _test("diff_runtime", _run(output="out-2"), _run(output="out-2"))],
    }
    report.update(overrides)
    return report


def _codes(verdict):
    return [issue.code for issue in verdict.issues]


def test_compatible_swap_is_verified():
    verdict = verify_supplier_swap(_report())
    assert verdict.verified is True
    assert verdict.issues == ()
    assert verdict.capability == "metadata.fetch"
    assert verdict.baseline_provider == "rpc-a"
    assert verdict.candidate_provider == "rpc-b"
    assert verdict.tests_checked == 2


def test_to_dict_round_trip():
    verdict = verify_supplier_swap(_report(tests=[_test(candidate=_run(status="failed"))]))
    assert verdict.to_dict() == {
        "verified": False,
        "capability": "metadata.fetch",
        "baseline_provider": "rpc-a",
        "candidate_provider": "rpc-b",
        "tests_checked": 1,
        "issues": [
            {
                "code": "candidate_not_passed",
                "subject": "scan_finney",
                "detail": "candidate run status is failed.",
            }
        ],
    }


def test_modified_workflow_code_fails():
    report = _report(tests=[_test(candidate=_run(workflow="wf-2"))])
    verdict = verify_supplier_swap(report)
    assert verdict.verified is False
    assert verdict.issues == (
        SwapIssue(
            "workflow_modified",
            "scan_finney",
            "Client workflow digest changed from wf-1 to wf-2.",
        ),
    )


def test_output_mismatch_fails():
    verdict = verify_supplier_swap(_report(tests=[_test(candidate=_run(output="out-x"))]))
    assert _codes(verdict) == ["output_mismatch"]


@pytest.mark.parametrize("role", ["baseline", "candidate"])
def test_missing_output_digest_fails(role):
    test = _test(**{role: _run(output=None)})
    verdict = verify_supplier_swap(_report(tests=[test]))
    assert _codes(verdict) == ["output_missing"]


@pytest.mark.parametrize("status", ["failed", "skipped"])
def test_non_passing_runs_fail(status):
    test = _test(baseline=_run(status=status), candidate=_run(status=status))
    verdict = verify_supplier_swap(_report(tests=[test]))
    assert _codes(verdict) == ["baseline_not_passed", "candidate_not_passed"]


def test_same_provider_fails():
    report = _report(candidate_provider={"name": "rpc-a", "capabilities": ["metadata.fetch"]})
    assert _codes(verify_supplier_swap(report)) == ["same_provider"]


def test_candidate_without_capability_fails():
    report = _report(candidate_provider={"name": "rpc-b", "capabilities": ["blocks.stream"]})
    verdict = verify_supplier_swap(report)
    assert verdict.issues == (
        SwapIssue(
            "capability_missing",
            "rpc-b",
            "Provider rpc-b does not declare capability metadata.fetch.",
        ),
    )


def test_missing_capabilities_key_means_none_declared():
    report = _report(baseline_provider={"name": "rpc-a"})
    assert _codes(verify_supplier_swap(report)) == ["capability_missing"]


def test_wrong_phase_fails():
    verdict = verify_supplier_swap(_report(phase=2))
    assert _codes(verdict) == ["unsupported_phase"]


def test_no_tests_fails():
    verdict = verify_supplier_swap(_report(tests=[]))
    assert verdict.verified is False
    assert verdict.tests_checked == 0
    assert _codes(verdict) == ["no_tests"]


def test_duplicate_test_names_fail():
    verdict = verify_supplier_swap(_report(tests=[_test(), _test()]))
    assert _codes(verdict) == ["duplicate_test"]


def test_issues_are_sorted_and_deterministic():
    report = _report(
        phase=3,
        tests=[
            _test("z_case", candidate=_run(workflow="wf-9", output="out-9")),
            _test("a_case", baseline=_run(status="failed")),
        ],
    )
    first = verify_supplier_swap(report)
    second = verify_supplier_swap(copy.deepcopy(report))
    assert first == second
    assert list(first.issues) == sorted(first.issues)
    assert _codes(first) == [
        "baseline_not_passed",
        "output_mismatch",
        "unsupported_phase",
        "workflow_modified",
    ]


def test_input_is_not_mutated():
    report = _report()
    snapshot = copy.deepcopy(report)
    verify_supplier_swap(report)
    assert report == snapshot


def test_tuple_inputs_accepted():
    report = _report(
        baseline_provider={"name": "rpc-a", "capabilities": ("metadata.fetch",)},
        tests=(_test(),),
    )
    assert verify_supplier_swap(report).verified is True


@pytest.mark.parametrize(
    "report, exc",
    [
        ("not a mapping", TypeError),
        (_report(phase="1"), TypeError),
        (_report(phase=True), TypeError),
        (_report(capability=""), ValueError),
        (_report(capability=None), TypeError),
        (_report(baseline_provider=None), TypeError),
        (_report(baseline_provider={"capabilities": []}), TypeError),
        (_report(candidate_provider={"name": "  "}), ValueError),
        (_report(candidate_provider={"name": "b", "capabilities": "metadata.fetch"}), TypeError),
        (_report(candidate_provider={"name": "b", "capabilities": [1]}), TypeError),
        (_report(tests=None), TypeError),
        (_report(tests=["bad"]), TypeError),
        (_report(tests=[{"baseline": _run(), "candidate": _run()}]), TypeError),
        (_report(tests=[{"name": "t", "baseline": _run()}]), TypeError),
        (_report(tests=[_test(baseline=_run(status="unknown"))]), ValueError),
        (_report(tests=[_test(baseline=_run(workflow=""))]), ValueError),
        (_report(tests=[_test(candidate=_run(output=7))]), TypeError),
    ],
)
def test_malformed_input_raises(report, exc):
    with pytest.raises(exc):
        verify_supplier_swap(report)
