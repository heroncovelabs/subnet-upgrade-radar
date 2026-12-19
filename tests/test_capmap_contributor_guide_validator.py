import pytest

from subnet_upgrade_radar.capability_map.contributor_guide_validator import (
    CapabilityPrIssue,
    find_personal_references,
    validate_capability_pr,
)


def entry(**overrides):
    base = {
        "action": "add",
        "netuid": 18,
        "name": "Cortex",
        "layer": "inference",
        "capability": "text-generation",
        "summary": "Serves completions through the standard synapse.",
        "evidence": {"tier": "documented", "sources": ["https://docs.example.org/cortex"]},
    }
    base.update(overrides)
    return base


def evidence(tier="documented", *sources):
    return {"tier": tier, "sources": list(sources) or ["https://docs.example.org/cortex"]}


def fields(result, check):
    return [issue.field for issue in result.issues_for(check)]


def test_valid_add_passes():
    result = validate_capability_pr(entry())
    assert result.valid
    assert result.issues == ()


def test_valid_update_with_notes_and_observed_tier_passes():
    payload = entry(
        action="update",
        layer="training",
        notes="Moved from inference after the runtime upgrade.",
        evidence=evidence("observed", "https://taostats.io/subnets/18"),
    )
    assert validate_capability_pr(payload).valid


def test_reported_tier_with_two_distinct_hosts_passes():
    payload = entry(
        evidence=evidence("reported", "https://news.example.org/a", "https://blog.example.net/b")
    )
    assert validate_capability_pr(payload).valid


@pytest.mark.parametrize("payload", [None, [], "entry", 18])
def test_non_mapping_payload_is_single_schema_issue(payload):
    result = validate_capability_pr(payload)
    assert result.issues == (
        CapabilityPrIssue("schema", "", f"entry must be an object, got {type(payload).__name__}"),
    )


def test_missing_required_keys_are_reported_in_schema_order():
    result = validate_capability_pr({})
    assert fields(result, "schema") == [
        "action", "netuid", "name", "layer", "capability", "summary", "evidence",
    ]
    assert {issue.check for issue in result.issues} == {"schema"}


def test_unknown_keys_are_reported_sorted():
    result = validate_capability_pr(entry(zeta=1, author="x", evidence={**evidence(), "extra": 1}))
    assert fields(result, "schema") == ["author", "zeta", "evidence.extra"]


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"action": "delete"}, "action"),
        ({"layer": "marketing"}, "layer"),
        ({"name": "   "}, "name"),
        ({"capability": 7}, "capability"),
        ({"summary": ""}, "summary"),
        ({"notes": None}, "notes"),
        ({"evidence": "docs"}, "evidence"),
        ({"evidence": {"tier": 1, "sources": ["https://docs.example.org/x"]}}, "evidence.tier"),
        ({"evidence": {"tier": "documented", "sources": []}}, "evidence.sources"),
        ({"evidence": {"tier": "documented", "sources": "https://docs.example.org"}}, "evidence.sources"),
        ({"evidence": {"tier": "documented", "sources": [None]}}, "evidence.sources"),
    ],
)
def test_schema_type_errors(overrides, field):
    result = validate_capability_pr(entry(**overrides))
    assert field in fields(result, "schema")
    assert not result.valid


@pytest.mark.parametrize("netuid", [1, 64, 65535])
def test_netuid_in_range_passes(netuid):
    assert validate_capability_pr(entry(netuid=netuid)).valid


@pytest.mark.parametrize("netuid", [0, -1, 65536, True, 18.0, "18", None])
def test_netuid_out_of_range_or_wrong_type_fails(netuid):
    result = validate_capability_pr(entry(netuid=netuid))
    assert result.issues_for("netuid") == (
        CapabilityPrIssue("netuid", "netuid", "must be an integer in 1..65535"),
    )


@pytest.mark.parametrize(
    "url, problem",
    [
        ("http://docs.example.org/x", "must use https"),
        ("https://user:hunter2@docs.example.org/x", "must not embed credentials"),
        ("https://docs.example.org/x?ref=abc", "must not carry a query string or fragment"),
        ("https://docs.example.org:8443/x", "must not specify a port"),
        ("https://localhost/x", "must not point at a private host"),
        ("https://10.0.0.1/x", "must use a public hostname, not an IP address"),
        ("https://intranet/x", "must use a fully qualified public hostname"),
        ("not a url", "must use https"),
    ],
)
def test_unverifiable_source_links_fail(url, problem):
    result = validate_capability_pr(entry(evidence=evidence("documented", url)))
    assert result.issues_for("sources") == (
        CapabilityPrIssue("sources", "evidence.sources[0]", problem),
    )
    assert fields(result, "evidence_tier") == ["evidence.sources", "evidence.sources"]


def test_source_messages_never_echo_credentials():
    result = validate_capability_pr(
        entry(evidence=evidence("documented", "https://user:hunter2@docs.example.org/x"))
    )
    assert all("hunter2" not in issue.message for issue in result.issues)


def test_duplicate_source_is_reported():
    url = "https://docs.example.org/cortex"
    result = validate_capability_pr(entry(evidence=evidence("documented", url, url)))
    assert result.issues_for("sources") == (
        CapabilityPrIssue("sources", "evidence.sources[1]", "duplicates an earlier source"),
    )


def test_unverified_tier_is_rejected():
    result = validate_capability_pr(entry(evidence=evidence("unverified")))
    assert result.issues_for("evidence_tier") == (
        CapabilityPrIssue("evidence_tier", "evidence.tier", "must be one of: observed, documented, reported"),
    )


def test_unknown_tier_is_rejected():
    result = validate_capability_pr(entry(evidence=evidence("rumoured")))
    assert fields(result, "evidence_tier") == ["evidence.tier"]


def test_non_string_tier_is_only_a_schema_issue():
    result = validate_capability_pr(entry(evidence={"tier": None, "sources": ["https://docs.example.org/x"]}))
    assert fields(result, "schema") == ["evidence.tier"]
    assert result.issues_for("evidence_tier") == ()


def test_reported_tier_needs_two_sources():
    result = validate_capability_pr(entry(evidence=evidence("reported", "https://news.example.org/a")))
    assert [issue.message for issue in result.issues_for("evidence_tier")] == [
        "tier 'reported' needs at least 2 verifiable source(s)",
        "tier 'reported' needs sources on at least 2 distinct hosts",
    ]


def test_reported_tier_needs_distinct_hosts():
    result = validate_capability_pr(
        entry(evidence=evidence("reported", "https://news.example.org/a", "https://NEWS.example.org./b"))
    )
    assert [issue.message for issue in result.issues_for("evidence_tier")] == [
        "tier 'reported' needs sources on at least 2 distinct hosts",
    ]


def test_reported_tier_ignores_unverifiable_sources_when_counting():
    result = validate_capability_pr(
        entry(evidence=evidence("reported", "https://news.example.org/a", "http://blog.example.net/b"))
    )
    assert fields(result, "sources") == ["evidence.sources[1]"]
    assert len(result.issues_for("evidence_tier")) == 2


@pytest.mark.parametrize(
    "field, text, phrase",
    [
        ("summary", "The best inference subnet.", "the best"),
        ("capability", "Revolutionary text generation", "revolutionary"),
        ("notes", "Expect 10x returns.", "10x returns"),
        ("name", "Cortex To The Moon", "to the moon"),
    ],
)
def test_promotional_claims_are_rejected(field, text, phrase):
    result = validate_capability_pr(entry(**{field: text}))
    assert result.issues_for("promotional") == (
        CapabilityPrIssue("promotional", field, f"promotional wording: '{phrase}'"),
    )


def test_promotional_phrases_are_deduplicated():
    result = validate_capability_pr(entry(summary="Guaranteed uptime, guaranteed results."))
    assert [issue.message for issue in result.issues_for("promotional")] == [
        "promotional wording: 'guaranteed'",
    ]


@pytest.mark.parametrize(
    "text, kind",
    [
        ("Ask @alice_dev for access.", "handle"),
        ("Contact alice@example.org for keys.", "e-mail address"),
        ("Reviewed by Dr. Smith last week.", "honorific"),
        ("Maintained by Alice Johnson.", "attributed personal name"),
    ],
)
def test_personal_names_are_rejected_without_echoing(text, kind):
    result = validate_capability_pr(entry(summary=text))
    assert result.issues_for("personal_name") == (
        CapabilityPrIssue("personal_name", "summary", f"must not name individuals: contains a {kind}"),
    )
    assert all(text not in issue.message for issue in result.issues)


@pytest.mark.parametrize(
    "text",
    [
        "Maintained by Opentensor Foundation.",
        "Served by the subnet validators.",
        "Built by Macrocosmos Labs.",
        "Serves completions through the standard synapse.",
        "Uses decorators like @ in Python.",
    ],
)
def test_organisation_and_plain_text_is_not_a_personal_name(text):
    assert find_personal_references(text) == []


def test_personal_reference_kinds_follow_fixed_order():
    text = "Built by Alice Johnson, ping @alice or alice@example.org, cc Dr. Smith."
    assert find_personal_references(text) == [
        "handle", "e-mail address", "honorific", "attributed personal name",
    ]


def test_issues_are_grouped_by_check_order_and_deterministic():
    payload = {
        "action": "remove",
        "netuid": 0,
        "name": "Cortex",
        "layer": "inference",
        "capability": "text-generation",
        "summary": "World-class service by Alice Johnson.",
        "evidence": {"tier": "reported", "sources": ["http://news.example.org/a"]},
    }
    first = validate_capability_pr(payload)
    second = validate_capability_pr(dict(reversed(list(payload.items()))))
    assert first == second
    assert [issue.check for issue in first.issues] == [
        "schema", "netuid", "sources", "evidence_tier", "evidence_tier", "promotional", "personal_name",
    ]


def test_validation_does_not_mutate_payload():
    payload = entry(evidence=evidence("reported", "https://a.example.org/x", "https://b.example.org/y"))
    snapshot = {**payload, "evidence": {**payload["evidence"], "sources": list(payload["evidence"]["sources"])}}
    validate_capability_pr(payload)
    assert payload == snapshot
