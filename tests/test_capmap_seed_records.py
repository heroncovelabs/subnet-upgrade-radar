import json
from dataclasses import replace

import pytest

from subnet_upgrade_radar.capability_map.seed_records import (
    CAPABILITY_LAYERS,
    ECOSYSTEM_TEMPLATES,
    TEMPLATE_STATUS,
    CapabilityLayer,
    EcosystemTemplate,
    layer_by_id,
    public_url_problem,
    seed_payload,
    template_by_slug,
    templates_for_layer,
    validate_seed_records,
)


def _template(**overrides):
    fields = dict(
        slug="example",
        name="Example",
        netuid=1,
        layers=("inference",),
        summary="Example subnet.",
        public_urls=("https://example.org/docs",),
    )
    fields.update(overrides)
    return EcosystemTemplate(**fields)


def test_canonical_stack_has_eight_ordered_layers():
    assert [layer.id for layer in CAPABILITY_LAYERS] == [
        "compute",
        "storage",
        "data",
        "training",
        "inference",
        "agents",
        "applications",
        "distribution",
    ]
    assert [layer.rank for layer in CAPABILITY_LAYERS] == list(range(1, 9))
    assert all(layer.name and layer.description for layer in CAPABILITY_LAYERS)


def test_shipped_seed_records_are_valid():
    assert validate_seed_records() == []


def test_initial_ecosystem_templates():
    by_slug = {t.slug: t for t in ECOSYSTEM_TEMPLATES}
    assert set(by_slug) == {"ormas", "engy", "saygm", "bitts", "hippius", "asklinus"}
    assert {slug: t.netuid for slug, t in by_slug.items()} == {
        "ormas": 76,
        "engy": 53,
        "saygm": 28,
        "bitts": 114,
        "hippius": None,
        "asklinus": None,
    }
    assert all(t.status == TEMPLATE_STATUS for t in ECOSYSTEM_TEMPLATES)
    assert by_slug["ormas"].is_subnet and not by_slug["hippius"].is_subnet


def test_template_urls_are_public_https():
    for template in ECOSYSTEM_TEMPLATES:
        for url in template.public_urls:
            assert url.startswith("https://")
            assert public_url_problem(url) is None


def test_layer_and_template_lookups():
    assert layer_by_id("storage").rank == 2
    assert template_by_slug("bitts").netuid == 114
    assert [t.slug for t in templates_for_layer("storage")] == ["hippius"]
    assert templates_for_layer("compute") == []
    slugs = [t.slug for t in templates_for_layer("applications")]
    assert slugs == sorted(slugs)


@pytest.mark.parametrize(
    "lookup, key", [(layer_by_id, "quantum"), (template_by_slug, "nope"), (templates_for_layer, "")]
)
def test_unknown_lookups_raise_key_error(lookup, key):
    with pytest.raises(KeyError):
        lookup(key)


@pytest.mark.parametrize(
    "url, problem",
    [
        ("https://taostats.io/subnets/76", None),
        ("http://example.org", "must use https"),
        ("ftp://example.org", "must use https"),
        ("https://user:hunter2@example.org/x", "must not embed credentials"),
        ("https://example.org/x?token=abc", "must not carry a query string or fragment"),
        ("https://example.org/x#frag", "must not carry a query string or fragment"),
        ("https://example.org:8443/", "must not specify a port"),
        ("https:///path-only", "must name a host"),
        ("https://localhost/metrics", "must not point at a private host"),
        ("https://grafana.internal/d/1", "must not point at a private host"),
        ("https://node.local", "must not point at a private host"),
        ("https://10.0.0.5/", "must use a public hostname, not an IP address"),
        ("https://[::1]/", "must use a public hostname, not an IP address"),
        ("https://dashboard/", "must use a fully qualified public hostname"),
        ("https://example.org:notaport/", "is not a valid URL"),
    ],
)
def test_public_url_problem(url, problem):
    assert public_url_problem(url) == problem


def test_url_errors_never_echo_the_url():
    secret_url = "https://user:" + "hunter" + "2@example.org/"
    errors = validate_seed_records(templates=[_template(public_urls=(secret_url,))])
    assert errors == ["template 'example': public_urls[0] must not embed credentials"]
    assert "hunter2" not in "".join(errors)


@pytest.mark.parametrize(
    "summary, term",
    [
        ("Monthly revenue of 10k.", "revenue"),
        ("Exports node TELEMETRY.", "telemetry"),
        ("Operator hotkey listed.", "hotkey"),
        ("Uses an internal dashboard.", "internal"),
        ("Includes an API key.", "api key"),
    ],
)
def test_rejects_private_terms_in_templates(summary, term):
    errors = validate_seed_records(templates=[_template(summary=summary)])
    assert errors == [f"template 'example': mentions non-public term {term!r}"]


def test_forbidden_terms_match_whole_words_only():
    assert validate_seed_records(templates=[_template(summary="Internationally available.")]) == []


def test_template_field_errors_are_collected():
    bad = _template(
        slug="Bad Slug",
        name=" ",
        netuid=70000,
        layers=("inference", "inference", "quantum"),
        status="verified",
    )
    assert validate_seed_records(templates=[bad]) == [
        "template 'Bad Slug': slug must be lowercase kebab-case",
        "template 'Bad Slug': name must not be empty",
        "template 'Bad Slug': netuid must be an integer in 0..65535",
        "template 'Bad Slug': status must be 'template'",
        "template 'Bad Slug': layers must not repeat",
        "template 'Bad Slug': unknown layer 'quantum'",
    ]


@pytest.mark.parametrize("netuid", [-1, 65536, True, "76"])
def test_rejects_invalid_netuid(netuid):
    assert validate_seed_records(templates=[_template(netuid=netuid)]) == [
        "template 'example': netuid must be an integer in 0..65535"
    ]


@pytest.mark.parametrize("netuid", [None, 0, 65535])
def test_accepts_boundary_netuids(netuid):
    assert validate_seed_records(templates=[_template(netuid=netuid)]) == []


def test_requires_at_least_one_layer():
    assert validate_seed_records(templates=[_template(layers=())]) == [
        "template 'example': must target at least one layer"
    ]


def test_rejects_duplicate_slugs_and_netuids():
    templates = [_template(), _template(name="Other"), _template(slug="other", netuid=None)]
    assert validate_seed_records(templates=templates) == [
        "duplicate template slug 'example'",
        "duplicate template netuid 1",
    ]


def test_layer_validation():
    layers = list(CAPABILITY_LAYERS[:7]) + [
        CapabilityLayer("compute", 9, "Telemetry", "Private usage metrics.")
    ]
    assert validate_seed_records(layers=layers, templates=[]) == [
        "capability layers must be ordered by rank starting at 1 without gaps",
        "duplicate capability layer id 'compute'",
        "layer 'compute': mentions non-public term 'private'",
        "layer 'compute': mentions non-public term 'telemetry'",
    ]


def test_layer_count_must_be_eight():
    errors = validate_seed_records(layers=CAPABILITY_LAYERS[:7], templates=[])
    assert errors == ["capability stack must have 8 layers, found 7"]


def test_template_layers_validated_against_given_layers():
    layers = [replace(layer, id="gpu") if layer.rank == 1 else layer for layer in CAPABILITY_LAYERS]
    errors = validate_seed_records(layers=layers, templates=[_template(layers=("compute",))])
    assert errors == ["template 'example': unknown layer 'compute'"]


def test_seed_payload_is_deterministic_and_json_serialisable():
    first = seed_payload()
    assert first == seed_payload()
    assert json.loads(json.dumps(first, sort_keys=True)) == first
    assert [layer["rank"] for layer in first["layers"]] == list(range(1, 9))
    slugs = [t["slug"] for t in first["templates"]]
    assert slugs == sorted(slugs)
    asklinus = next(t for t in first["templates"] if t["slug"] == "asklinus")
    assert asklinus["layers"] == ["applications", "distribution"]
    assert asklinus["public_urls"] == []


def test_seed_payload_contains_no_private_fields():
    payload = json.dumps(seed_payload()).lower()
    for term in ("revenue", "telemetry", "hotkey", "coldkey", "wallet", "password", "secret"):
        assert term not in payload
