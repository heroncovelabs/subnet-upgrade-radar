"""Audit Capability Map workflow records for centralized-dependency disclosure.

Each workflow record is a mapping shaped like::

    {
        "id": "sn1-validator-weights",
        "dependencies": [
            {"name": "OpenAI API", "centralized": True, "fallback": "local-llm"},
            {"name": "subtensor", "centralized": False},
        ],
        "disclosures": ["OpenAI API"],
    }

Rules:

* ``DDA001`` -- a centralized dependency that is not explicitly listed in the
  workflow's ``disclosures``.
* ``DDA002`` -- a centralized dependency without a non-empty ``fallback``.
* ``DDA003`` -- a disclosure naming a dependency the workflow does not declare
  (stale or misspelled disclosure).

Dependency names are matched case-insensitively after trimming whitespace.
Structurally invalid records raise ``ValueError`` rather than producing
findings, so a malformed map can never pass the audit silently.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# rule_id -> (severity, message template, remediation)
_RULES: dict[str, tuple[str, str, str]] = {
    "DDA001": (
        "error",
        "Centralized dependency {name!r} is not explicitly disclosed.",
        "Add the dependency name to the workflow's disclosures list.",
    ),
    "DDA002": (
        "warning",
        "Centralized dependency {name!r} has no fallback.",
        "Declare a fallback that keeps the workflow running if the dependency is unavailable.",
    ),
    "DDA003": (
        "warning",
        "Disclosure {name!r} does not match any declared dependency.",
        "Remove the stale disclosure or declare the dependency it refers to.",
    ),
}


@dataclass(frozen=True)
class DisclosureFinding:
    """A single audit finding for one workflow dependency or disclosure."""

    rule_id: str
    severity: str  # "error" | "warning"
    workflow_id: str
    dependency: str
    message: str
    remediation: str


@dataclass(frozen=True)
class DisclosureAuditReport:
    """Aggregate result of auditing a set of workflow records."""

    workflows_audited: int
    centralized_dependencies: int
    disclosed_dependencies: int
    fallback_covered_dependencies: int
    findings: tuple[DisclosureFinding, ...]

    @property
    def passed(self) -> bool:
        """True when no finding has ``error`` severity."""
        return not any(f.severity == "error" for f in self.findings)

    @property
    def disclosure_coverage(self) -> float:
        """Share of centralized dependencies that are disclosed (1.0 if none)."""
        return _ratio(self.disclosed_dependencies, self.centralized_dependencies)

    @property
    def fallback_coverage(self) -> float:
        """Share of centralized dependencies with a fallback (1.0 if none)."""
        return _ratio(self.fallback_covered_dependencies, self.centralized_dependencies)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary of the report."""
        return {
            "passed": self.passed,
            "workflows_audited": self.workflows_audited,
            "centralized_dependencies": self.centralized_dependencies,
            "disclosed_dependencies": self.disclosed_dependencies,
            "fallback_covered_dependencies": self.fallback_covered_dependencies,
            "disclosure_coverage": self.disclosure_coverage,
            "fallback_coverage": self.fallback_coverage,
            "findings": [
                {
                    "rule_id": f.rule_id,
                    "severity": f.severity,
                    "workflow_id": f.workflow_id,
                    "dependency": f.dependency,
                    "message": f.message,
                    "remediation": f.remediation,
                }
                for f in self.findings
            ],
        }


def _ratio(numerator: int, denominator: int) -> float:
    return 1.0 if denominator == 0 else round(numerator / denominator, 4)


def _normalize(name: str) -> str:
    return name.strip().lower()


def _finding(rule_id: str, workflow_id: str, name: str) -> DisclosureFinding:
    severity, template, remediation = _RULES[rule_id]
    return DisclosureFinding(
        rule_id=rule_id,
        severity=severity,
        workflow_id=workflow_id,
        dependency=name,
        message=template.format(name=name),
        remediation=remediation,
    )


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value.strip()


def _require_list(record: Mapping[str, object], key: str, workflow_id: str) -> list[object]:
    value = record.get(key, [])
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"workflow {workflow_id!r}: {key} must be a list")
    return list(value)


def _audit_workflow(
    record: Mapping[str, object],
) -> tuple[str, int, int, int, list[DisclosureFinding]]:
    workflow_id = _require_name(record.get("id"), "workflow id")
    dependencies = _require_list(record, "dependencies", workflow_id)
    disclosures = _require_list(record, "disclosures", workflow_id)

    disclosed: dict[str, str] = {}
    for entry in disclosures:
        name = _require_name(entry, f"workflow {workflow_id!r}: disclosure")
        disclosed.setdefault(_normalize(name), name)

    declared: set[str] = set()
    centralized = disclosed_count = fallback_count = 0
    findings: list[DisclosureFinding] = []
    for dep in dependencies:
        if not isinstance(dep, Mapping):
            raise ValueError(f"workflow {workflow_id!r}: dependency must be a mapping")
        name = _require_name(dep.get("name"), f"workflow {workflow_id!r}: dependency name")
        key = _normalize(name)
        if key in declared:
            raise ValueError(f"workflow {workflow_id!r}: duplicate dependency {name!r}")
        declared.add(key)

        is_centralized = dep.get("centralized", False)
        if not isinstance(is_centralized, bool):
            raise ValueError(
                f"workflow {workflow_id!r}: dependency {name!r} centralized must be a bool"
            )
        if not is_centralized:
            continue

        centralized += 1
        if key in disclosed:
            disclosed_count += 1
        else:
            findings.append(_finding("DDA001", workflow_id, name))
        fallback = dep.get("fallback")
        if isinstance(fallback, str) and fallback.strip():
            fallback_count += 1
        else:
            findings.append(_finding("DDA002", workflow_id, name))

    for key, name in disclosed.items():
        if key not in declared:
            findings.append(_finding("DDA003", workflow_id, name))

    return workflow_id, centralized, disclosed_count, fallback_count, findings


def audit_dependency_disclosures(
    records: Iterable[Mapping[str, object]],
) -> DisclosureAuditReport:
    """Audit workflow records and return a deterministic report.

    Findings are sorted by workflow id, dependency name and rule id so the
    output does not depend on input ordering. Raises ``ValueError`` for
    malformed records or duplicate workflow ids.
    """
    seen: set[str] = set()
    centralized = disclosed = covered = 0
    findings: list[DisclosureFinding] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("workflow record must be a mapping")
        workflow_id, c, d, f, wf_findings = _audit_workflow(record)
        if workflow_id in seen:
            raise ValueError(f"duplicate workflow id {workflow_id!r}")
        seen.add(workflow_id)
        centralized += c
        disclosed += d
        covered += f
        findings.extend(wf_findings)

    findings.sort(key=lambda f: (f.workflow_id, _normalize(f.dependency), f.rule_id))
    return DisclosureAuditReport(
        workflows_audited=len(seen),
        centralized_dependencies=centralized,
        disclosed_dependencies=disclosed,
        fallback_covered_dependencies=covered,
        findings=tuple(findings),
    )
