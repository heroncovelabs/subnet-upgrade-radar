"""Supplier swap verifier: validate Phase-1 provider interoperability reports.

Pure stdlib. A Phase-1 interoperability report runs the same client workflows
twice: once against a baseline provider and once against a swapped-in
candidate provider that claims the same capability. The swap is proven when:

* the report is for phase 1 and names exactly two distinct providers;
* both providers declare the capability under test;
* at least one test case is present and test names are unique;
* every test case ran unmodified client workflow code on both providers
  (identical ``workflow_digest``);
* every test case passed on both providers with identical ``output_digest``.

Malformed input raises ``TypeError``/``ValueError``; semantic failures are
reported as sorted :class:`SwapIssue` entries on the returned
:class:`SwapVerdict`.

Report shape::

    {
        "phase": 1,
        "capability": "metadata.fetch",
        "baseline_provider": {"name": "rpc-a", "capabilities": ["metadata.fetch"]},
        "candidate_provider": {"name": "rpc-b", "capabilities": ["metadata.fetch"]},
        "tests": [
            {
                "name": "scan_finney",
                "baseline": {"status": "passed", "workflow_digest": "w1", "output_digest": "o1"},
                "candidate": {"status": "passed", "workflow_digest": "w1", "output_digest": "o1"},
            },
        ],
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["SUPPORTED_PHASE", "SwapIssue", "SwapVerdict", "verify_supplier_swap"]

SUPPORTED_PHASE = 1
VALID_STATUSES = ("failed", "passed", "skipped")
_ROLES = ("baseline", "candidate")


@dataclass(frozen=True, order=True)
class SwapIssue:
    code: str
    subject: str
    detail: str


@dataclass(frozen=True)
class SwapVerdict:
    verified: bool
    capability: str
    baseline_provider: str
    candidate_provider: str
    tests_checked: int
    issues: tuple[SwapIssue, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "verified": self.verified,
            "capability": self.capability,
            "baseline_provider": self.baseline_provider,
            "candidate_provider": self.candidate_provider,
            "tests_checked": self.tests_checked,
            "issues": [
                {"code": i.code, "subject": i.subject, "detail": i.detail}
                for i in self.issues
            ],
        }


def _require_mapping(name: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _require_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _provider(role: str, value: Any) -> tuple[str, frozenset[str]]:
    data = _require_mapping(f"{role}_provider", value)
    name = _require_str(f"{role}_provider.name", data.get("name"))
    capabilities = data.get("capabilities", ())
    if isinstance(capabilities, (str, bytes)) or not isinstance(
        capabilities, (list, tuple, set, frozenset)
    ):
        raise TypeError(f"{role}_provider.capabilities must be a list of strings")
    caps = frozenset(
        _require_str(f"{role}_provider.capabilities[]", c) for c in capabilities
    )
    return name, caps


def _run(test_name: str, role: str, value: Any) -> tuple[str, str, str | None]:
    data = _require_mapping(f"tests[{test_name}].{role}", value)
    status = _require_str(f"tests[{test_name}].{role}.status", data.get("status"))
    if status not in VALID_STATUSES:
        raise ValueError(
            f"tests[{test_name}].{role}.status must be one of {', '.join(VALID_STATUSES)}"
        )
    workflow = _require_str(
        f"tests[{test_name}].{role}.workflow_digest", data.get("workflow_digest")
    )
    output = data.get("output_digest")
    if output is not None:
        output = _require_str(f"tests[{test_name}].{role}.output_digest", output)
    return status, workflow, output


def _check_test(test: Any, index: int) -> tuple[str, list[SwapIssue]]:
    data = _require_mapping(f"tests[{index}]", test)
    name = _require_str(f"tests[{index}].name", data.get("name"))
    runs = {role: _run(name, role, data.get(role)) for role in _ROLES}
    issues: list[SwapIssue] = []

    for role in _ROLES:
        status = runs[role][0]
        if status != "passed":
            issues.append(
                SwapIssue(f"{role}_not_passed", name, f"{role} run status is {status}.")
            )

    base_workflow, cand_workflow = runs["baseline"][1], runs["candidate"][1]
    if base_workflow != cand_workflow:
        issues.append(
            SwapIssue(
                "workflow_modified",
                name,
                f"Client workflow digest changed from {base_workflow} to {cand_workflow}.",
            )
        )

    base_output, cand_output = runs["baseline"][2], runs["candidate"][2]
    if base_output is None or cand_output is None:
        issues.append(
            SwapIssue("output_missing", name, "Both runs must record an output_digest.")
        )
    elif base_output != cand_output:
        issues.append(
            SwapIssue(
                "output_mismatch",
                name,
                f"Output digest differs: baseline {base_output}, candidate {cand_output}.",
            )
        )
    return name, issues


def verify_supplier_swap(report: Mapping[str, Any]) -> SwapVerdict:
    """Verify a Phase-1 interoperability report proves a provider swap."""
    data = _require_mapping("report", report)
    phase = data.get("phase")
    if isinstance(phase, bool) or not isinstance(phase, int):
        raise TypeError("phase must be an integer")
    capability = _require_str("capability", data.get("capability"))
    base_name, base_caps = _provider("baseline", data.get("baseline_provider"))
    cand_name, cand_caps = _provider("candidate", data.get("candidate_provider"))
    tests = data.get("tests")
    if not isinstance(tests, (list, tuple)):
        raise TypeError("tests must be a list")

    issues: list[SwapIssue] = []
    if phase != SUPPORTED_PHASE:
        issues.append(
            SwapIssue(
                "unsupported_phase",
                "report",
                f"Report phase {phase} is not phase {SUPPORTED_PHASE}.",
            )
        )
    if base_name == cand_name:
        issues.append(
            SwapIssue(
                "same_provider",
                cand_name,
                "Candidate provider must differ from baseline provider.",
            )
        )
    for name, caps in ((base_name, base_caps), (cand_name, cand_caps)):
        if capability not in caps:
            issues.append(
                SwapIssue(
                    "capability_missing",
                    name,
                    f"Provider {name} does not declare capability {capability}.",
                )
            )
    if not tests:
        issues.append(
            SwapIssue("no_tests", "report", "Report contains no interoperability tests.")
        )

    seen: set[str] = set()
    for index, test in enumerate(tests):
        name, test_issues = _check_test(test, index)
        if name in seen:
            issues.append(
                SwapIssue("duplicate_test", name, f"Test {name} appears more than once.")
            )
        seen.add(name)
        issues.extend(test_issues)

    unique_issues = tuple(sorted(set(issues)))
    return SwapVerdict(
        verified=not unique_issues,
        capability=capability,
        baseline_provider=base_name,
        candidate_provider=cand_name,
        tests_checked=len(tests),
        issues=unique_issues,
    )
