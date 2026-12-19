import json

import pytest

from subnet_upgrade_radar.capability_map.dependency_disclosure_audit import (
    DisclosureAuditReport,
    DisclosureFinding,
    audit_dependency_disclosures,
)


def _keys(report):
    return [(f.workflow_id, f.dependency, f.rule_id) for f in report.findings]


def test_fully_disclosed_workflow_passes():
    report = audit_dependency_disclosures([
        {
            "id": "sn1-weights",
            "dependencies": [
                {"name": "OpenAI API", "centralized": True, "fallback": "local-llm"},
                {"name": "subtensor", "centralized": False},
            ],
            "disclosures": ["OpenAI API"],
        }
    ])
    assert report.passed
    assert report.findings == ()
    assert report.workflows_audited == 1
    assert report.centralized_dependencies == 1
    assert report.disclosed_dependencies == 1
    assert report.fallback_covered_dependencies == 1
    assert report.disclosure_coverage == 1.0
    assert report.fallback_coverage == 1.0


def test_undisclosed_centralized_dependency_is_error():
    report = audit_dependency_disclosures([
        {
            "id": "wf",
            "dependencies": [{"name": "S3", "centralized": True, "fallback": "ipfs"}],
        }
    ])
    assert not report.passed
    assert _keys(report) == [("wf", "S3", "DDA001")]
    finding = report.findings[0]
    assert finding.severity == "error"
    assert "'S3'" in finding.message
    assert report.disclosure_coverage == 0.0
    assert report.fallback_coverage == 1.0


def test_missing_or_blank_fallback_is_warning_only():
    report = audit_dependency_disclosures([
        {
            "id": "wf",
            "dependencies": [
                {"name": "A", "centralized": True},
                {"name": "B", "centralized": True, "fallback": "   "},
                {"name": "C", "centralized": True, "fallback": None},
            ],
            "disclosures": ["A", "B", "C"],
        }
    ])
    assert report.passed
    assert _keys(report) == [("wf", "A", "DDA002"), ("wf", "B", "DDA002"), ("wf", "C", "DDA002")]
    assert all(f.severity == "warning" for f in report.findings)
    assert report.fallback_coverage == 0.0


def test_stale_disclosure_is_reported():
    report = audit_dependency_disclosures([
        {"id": "wf", "dependencies": [], "disclosures": ["Ghost Service"]}
    ])
    assert report.passed
    assert _keys(report) == [("wf", "Ghost Service", "DDA003")]


def test_disclosure_matching_is_case_and_whitespace_insensitive():
    report = audit_dependency_disclosures([
        {
            "id": "wf",
            "dependencies": [{"name": "HuggingFace Hub", "centralized": True, "fallback": "mirror"}],
            "disclosures": ["  huggingface hub "],
        }
    ])
    assert report.findings == ()
    assert report.disclosed_dependencies == 1


def test_disclosing_decentralized_dependency_is_not_stale():
    report = audit_dependency_disclosures([
        {
            "id": "wf",
            "dependencies": [{"name": "subtensor", "centralized": False}],
            "disclosures": ["subtensor"],
        }
    ])
    assert report.findings == ()
    assert report.centralized_dependencies == 0


def test_no_records_and_no_centralized_deps_yield_full_coverage():
    empty = audit_dependency_disclosures([])
    assert empty.workflows_audited == 0
    assert empty.passed
    assert empty.disclosure_coverage == 1.0
    assert empty.fallback_coverage == 1.0

    bare = audit_dependency_disclosures([{"id": "wf"}])
    assert bare.workflows_audited == 1
    assert bare.findings == ()


def test_findings_sorted_deterministically_across_input_orders():
    records = [
        {"id": "zeta", "dependencies": [{"name": "b", "centralized": True}]},
        {
            "id": "alpha",
            "dependencies": [
                {"name": "Zed", "centralized": True},
                {"name": "api", "centralized": True},
            ],
            "disclosures": ["unused"],
        },
    ]
    forward = audit_dependency_disclosures(records)
    backward = audit_dependency_disclosures(list(reversed(records)))
    assert forward == backward
    assert _keys(forward) == [
        ("alpha", "api", "DDA001"),
        ("alpha", "api", "DDA002"),
        ("alpha", "unused", "DDA003"),
        ("alpha", "Zed", "DDA001"),
        ("alpha", "Zed", "DDA002"),
        ("zeta", "b", "DDA001"),
        ("zeta", "b", "DDA002"),
    ]


def test_coverage_ratios_across_workflows():
    report = audit_dependency_disclosures([
        {
            "id": "one",
            "dependencies": [
                {"name": "a", "centralized": True, "fallback": "x"},
                {"name": "b", "centralized": True},
            ],
            "disclosures": ["a"],
        },
        {
            "id": "two",
            "dependencies": [{"name": "c", "centralized": True, "fallback": "y"}],
            "disclosures": ["c"],
        },
    ])
    assert report.centralized_dependencies == 3
    assert report.disclosed_dependencies == 2
    assert report.fallback_covered_dependencies == 2
    assert report.disclosure_coverage == 0.6667
    assert report.fallback_coverage == 0.6667


def test_to_dict_is_json_serialisable():
    report = audit_dependency_disclosures([
        {"id": "wf", "dependencies": [{"name": "S3", "centralized": True}]}
    ])
    payload = report.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["passed"] is False
    assert [f["rule_id"] for f in payload["findings"]] == ["DDA001", "DDA002"]


def test_dataclasses_are_frozen():
    finding = DisclosureFinding("DDA001", "error", "wf", "S3", "msg", "fix")
    with pytest.raises(AttributeError):
        finding.severity = "warning"  # type: ignore[misc]
    report = DisclosureAuditReport(0, 0, 0, 0, ())
    with pytest.raises(AttributeError):
        report.workflows_audited = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("records", "match"),
    [
        (["not-a-mapping"], "record must be a mapping"),
        ([{"dependencies": []}], "workflow id"),
        ([{"id": "  "}], "workflow id"),
        ([{"id": "wf"}, {"id": "wf"}], "duplicate workflow id"),
        ([{"id": "wf", "dependencies": "S3"}], "dependencies must be a list"),
        ([{"id": "wf", "disclosures": "S3"}], "disclosures must be a list"),
        ([{"id": "wf", "disclosures": [""]}], "disclosure"),
        ([{"id": "wf", "dependencies": ["S3"]}], "dependency must be a mapping"),
        ([{"id": "wf", "dependencies": [{"centralized": True}]}], "dependency name"),
        (
            [{"id": "wf", "dependencies": [{"name": "a"}, {"name": " A "}]}],
            "duplicate dependency",
        ),
        (
            [{"id": "wf", "dependencies": [{"name": "a", "centralized": "yes"}]}],
            "centralized must be a bool",
        ),
    ],
)
def test_malformed_records_raise(records, match):
    with pytest.raises(ValueError, match=match):
        audit_dependency_disclosures(records)
