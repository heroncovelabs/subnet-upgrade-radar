from datetime import date, datetime

import pytest

from subnet_upgrade_radar.protocol_deprecation_scanner import (
    EXEMPT_DATED_CITATION,
    EXEMPT_WIRE_SCHEMA,
    KIND_ENDPOINT,
    KIND_MODE,
    DeprecationFinding,
    DeprecationRule,
    scan_protocol_deprecations,
)

RULES = [
    DeprecationRule("commit_reveal_v1", KIND_MODE, replacement="commit_reveal_v3"),
    DeprecationRule("/v1/weights", KIND_ENDPOINT, replacement="/v2/weights"),
]


def scan(documents, rules=RULES, **kwargs):
    return scan_protocol_deprecations(documents, rules, **kwargs)


def test_flags_mode_and_endpoint_with_position_and_replacement():
    report = scan({"docs/guide.md": "Intro\nSet mode commit_reveal_v1 and POST https://api.example/v1/weights.\n"})
    assert report.findings == (
        DeprecationFinding(
            path="docs/guide.md",
            line=2,
            column=10,
            term="commit_reveal_v1",
            kind=KIND_MODE,
            replacement="commit_reveal_v3",
            excerpt="Set mode commit_reveal_v1 and POST https://api.example/v1/weights.",
        ),
        DeprecationFinding(
            path="docs/guide.md",
            line=2,
            column=55,
            term="/v1/weights",
            kind=KIND_ENDPOINT,
            replacement="/v2/weights",
            excerpt="Set mode commit_reveal_v1 and POST https://api.example/v1/weights.",
        ),
    )
    assert report.exempted == ()
    assert not report.clean


def test_word_boundaries_prevent_partial_mode_matches():
    report = scan({"README.md": "commit_reveal_v10 and xcommit_reveal_v1 are different modes."})
    assert report.findings == ()
    assert report.clean


def test_only_user_facing_docs_are_scanned():
    documents = {
        "src/radar.py": "MODE = 'commit_reveal_v1'",
        "schema/wire.json": '{"mode": "commit_reveal_v1"}',
        "docs/notes.rst": "Use commit_reveal_v1.",
        "CHANGES.TXT": "Use /v1/weights.",
        ".hidden": "commit_reveal_v1",
    }
    report = scan(documents)
    assert report.scanned_paths == ("CHANGES.TXT", "docs/notes.rst")
    assert [finding.path for finding in report.findings] == ["CHANGES.TXT", "docs/notes.rst"]


def test_schema_fence_is_exempt_but_other_fences_are_flagged():
    text = "\n".join(
        [
            "```proto",
            "enum Mode {",
            "  commit_reveal_v1 = 0;",
            "}",
            "```",
            "```bash",
            "radar --mode commit_reveal_v1",
            "```",
        ]
    )
    report = scan({"docs/wire.md": text})
    assert [(f.line, f.exemption) for f in report.exempted] == [(3, EXEMPT_WIRE_SCHEMA)]
    assert [f.line for f in report.findings] == [7]


def test_inline_enum_declarations_are_wire_schema_exempt():
    text = '"enum": ["commit_reveal_v1", "commit_reveal_v3"]\nenum Mode { commit_reveal_v1 }\n'
    report = scan({"docs/schema.md": text})
    assert report.findings == ()
    assert [f.exemption for f in report.exempted] == [EXEMPT_WIRE_SCHEMA] * 2


def test_unclosed_schema_fence_exempts_rest_of_document():
    report = scan({"docs/a.md": "~~~schema\ncommit_reveal_v1\n```\ncommit_reveal_v1"})
    assert report.findings == ()
    assert len(report.exempted) == 2


def test_historical_dated_citations_are_exempt():
    text = "2024-03-01: commit_reveal_v1 was retired.\nStill documented: commit_reveal_v1\n"
    report = scan({"docs/history.md": text})
    assert [(f.line, f.exemption) for f in report.exempted] == [(1, EXEMPT_DATED_CITATION)]
    assert [f.line for f in report.findings] == [2]


def test_future_dates_relative_to_as_of_are_not_exempt():
    text = "Retire /v1/weights on 2027-06-01.\nRetired /v1/weights on 2026-01-15.\n"
    report = scan({"docs/plan.md": text}, as_of=date(2026, 12, 21))
    assert [f.line for f in report.findings] == [1]
    assert [f.line for f in report.exempted] == [2]


def test_invalid_calendar_dates_do_not_exempt():
    report = scan({"docs/a.md": "2024-13-40 commit_reveal_v1"})
    assert len(report.findings) == 1


def test_case_insensitive_rule_and_mapping_rules():
    rules = [{"term": "Legacy_Mode", "kind": "mode", "case_sensitive": False}]
    report = scan({"docs/a.md": "legacy_mode and LEGACY_MODE"}, rules=rules)
    assert [f.column for f in report.findings] == [1, 17]
    assert all(f.term == "Legacy_Mode" and f.replacement is None for f in report.findings)


def test_output_is_deterministic_regardless_of_input_order():
    docs = {"b.md": "commit_reveal_v1", "a.md": "/v1/weights commit_reveal_v1"}
    first = scan(docs)
    second = scan(dict(reversed(list(docs.items()))), rules=list(reversed(RULES)))
    assert first == second
    assert [(f.path, f.column) for f in first.findings] == [("a.md", 1), ("a.md", 13), ("b.md", 1)]


def test_paths_are_normalised():
    report = scan({".\\docs\\guide.md": "commit_reveal_v1"})
    assert report.scanned_paths == ("docs/guide.md",)


def test_to_dict_is_json_friendly():
    report = scan({"docs/a.md": "2020-01-01 commit_reveal_v1\n/v1/weights"})
    payload = report.to_dict()
    assert payload["clean"] is False
    assert payload["scanned_paths"] == ["docs/a.md"]
    assert payload["findings"][0]["term"] == "/v1/weights"
    assert payload["exempted"][0]["exemption"] == EXEMPT_DATED_CITATION


def test_empty_documents_give_clean_report():
    report = scan({})
    assert report.clean
    assert report.to_dict() == {"clean": True, "findings": [], "exempted": [], "scanned_paths": []}


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"term": 5, "kind": "mode"}, TypeError),
        ({"term": "  ", "kind": "mode"}, ValueError),
        ({"term": " x", "kind": "mode"}, ValueError),
        ({"term": "a\nb", "kind": "mode"}, ValueError),
        ({"term": "x", "kind": "rpc"}, ValueError),
        ({"term": "x", "kind": None}, TypeError),
        ({"term": "x", "kind": "mode", "replacement": 3}, TypeError),
        ({"term": "x", "kind": "mode", "case_sensitive": "yes"}, TypeError),
    ],
)
def test_invalid_rule_fields_raise(kwargs, error):
    with pytest.raises(error):
        DeprecationRule(**kwargs)


@pytest.mark.parametrize(
    ("rules", "error"),
    [
        ("commit_reveal_v1", TypeError),
        ({"term": "x", "kind": "mode"}, TypeError),
        (None, TypeError),
        ([], ValueError),
        ([42], TypeError),
        ([{"term": "x"}], ValueError),
        ([{"term": "x", "kind": "mode", "extra": 1}], ValueError),
        ([DeprecationRule("x", "mode"), DeprecationRule("x", "endpoint")], ValueError),
        (
            [DeprecationRule("X", "mode", case_sensitive=False), DeprecationRule("x", "mode")],
            ValueError,
        ),
    ],
)
def test_invalid_rule_collections_raise(rules, error):
    with pytest.raises(error):
        scan_protocol_deprecations({}, rules)


@pytest.mark.parametrize(
    ("documents", "error"),
    [
        ([("a.md", "x")], TypeError),
        ({1: "x"}, TypeError),
        ({"  ": "x"}, ValueError),
        ({"/etc/a.md": "x"}, ValueError),
        ({"C:\\docs\\a.md": "x"}, ValueError),
        ({"docs/../a.md": "x"}, ValueError),
        ({"a.md": b"x"}, TypeError),
        ({"a.md": "x", "./a.md": "y"}, ValueError),
    ],
)
def test_invalid_documents_raise(documents, error):
    with pytest.raises(error):
        scan(documents)


@pytest.mark.parametrize("as_of", ["2026-01-01", datetime(2026, 1, 1), 20260101])
def test_invalid_as_of_raises(as_of):
    with pytest.raises(TypeError):
        scan({}, as_of=as_of)
