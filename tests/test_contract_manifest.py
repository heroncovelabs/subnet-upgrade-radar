import copy
import math

import pytest

from subnet_upgrade_radar.contract_manifest import (
    compute_manifest_digest,
    diff_subnet_manifests,
    validate_subnet_manifest,
)

SECRET = "sk-live-SUPERSECRET-123"


def make_manifest():
    return {
        "netuid": 18,
        "capability_class": "text-generation",
        "api_version": "1.2.0",
        "auth_mode": "hotkey_signature",
        "streaming": True,
        "rate_limits": {"requests_per_minute": 60, "burst": 10},
        "error_codes": {"RATE_LIMITED": 429, "BAD_REQUEST": 400},
        "endpoints": [
            {
                "name": "generate",
                "method": "POST",
                "path": "/v1/generate",
                "streaming": True,
                "request_schema": {"type": "object", "required": ["prompt"]},
                "response_schema": {"type": "object"},
            },
            {
                "name": "health",
                "method": "GET",
                "path": "/health",
                "request_schema": {},
                "response_schema": {"type": "object"},
            },
        ],
    }


# --- validate_subnet_manifest -------------------------------------------------

def test_valid_manifest_has_no_errors():
    assert validate_subnet_manifest(make_manifest()) == []


@pytest.mark.parametrize("doc", [None, [], "manifest", 42, b"{}"])
def test_non_mapping_is_reported_not_raised(doc):
    errors = validate_subnet_manifest(doc)
    assert len(errors) == 1 and errors[0].startswith("manifest: must be a mapping")


def test_empty_manifest_reports_every_missing_field():
    errors = validate_subnet_manifest({})
    for field in ("netuid", "capability_class", "api_version", "auth_mode",
                  "endpoints", "error_codes", "streaming", "rate_limits"):
        assert f"{field}: missing required field" in errors
    assert errors == sorted(errors)


@pytest.mark.parametrize("netuid, ok", [
    (0, True), (65535, True), (-1, False), (65536, False),
    (True, False), (1.0, False), ("18", False),
])
def test_netuid_boundaries(netuid, ok):
    doc = make_manifest()
    doc["netuid"] = netuid
    has_error = any(e.startswith("netuid:") for e in validate_subnet_manifest(doc))
    assert has_error is not ok


@pytest.mark.parametrize("field, value", [
    ("capability_class", ""),
    ("capability_class", "x" * 65),
    ("api_version", "1.2"),
    ("api_version", "01.2.3"),
    ("api_version", "1.2.3\n"),
    ("capability_class", "text\n"),
    ("api_version", 1),
    ("auth_mode", "password"),
    ("streaming", "yes"),
    ("endpoints", []),
    ("endpoints", {}),
    ("error_codes", ["RATE_LIMITED"]),
    ("rate_limits", 60),
])
def test_invalid_top_level_values(field, value):
    doc = make_manifest()
    doc[field] = value
    assert any(e.startswith(f"{field}:") for e in validate_subnet_manifest(doc))


def test_endpoint_problems_are_located():
    doc = make_manifest()
    doc["endpoints"].append({
        "name": "bad name", "method": "FETCH", "path": "v1/x",
        "request_schema": [], "streaming": 1, "extra": True,
    })
    errors = validate_subnet_manifest(doc)
    assert "endpoints[2].name: must be an identifier of 1-64 chars [A-Za-z0-9_.-]" in errors
    assert any(e.startswith("endpoints[2].method:") for e in errors)
    assert any(e.startswith("endpoints[2].path:") for e in errors)
    assert "endpoints[2].request_schema: must be a mapping" in errors
    assert "endpoints[2].response_schema: must be a mapping" in errors
    assert "endpoints[2].streaming: must be a boolean" in errors
    assert "endpoints[2]: unknown field 'extra'" in errors


def test_non_mapping_endpoint_entry():
    doc = make_manifest()
    doc["endpoints"].append("generate")
    assert "endpoints[2]: must be a mapping" in validate_subnet_manifest(doc)


def test_duplicate_endpoint_names_and_routes():
    doc = make_manifest()
    doc["endpoints"].append(copy.deepcopy(doc["endpoints"][0]))
    errors = validate_subnet_manifest(doc)
    assert "endpoints: duplicate endpoint name 'generate'" in errors
    assert "endpoints[2]: duplicate route POST /v1/generate" in errors


def test_streaming_endpoint_requires_streaming_manifest():
    doc = make_manifest()
    doc["streaming"] = False
    assert any("endpoint declares streaming" in e for e in validate_subnet_manifest(doc))


def test_error_code_and_rate_limit_entries():
    doc = make_manifest()
    doc["error_codes"] = {"OK_CODE": 0, "NEG": -1, "BOOL": True, 7: 400}
    doc["rate_limits"] = {"rpm": 0, "burst": 1, "bad key": 5}
    errors = validate_subnet_manifest(doc)
    assert "error_codes.NEG: must be an integer in [0, 65535]" in errors
    assert "error_codes.BOOL: must be an integer in [0, 65535]" in errors
    assert "error_codes: key <int key> must be an identifier" in errors
    assert "rate_limits.rpm: must be a positive integer" in errors
    assert "rate_limits: key 'bad key' must be an identifier" in errors
    assert not any(e.startswith(("error_codes.OK_CODE", "rate_limits.burst")) for e in errors)


def test_unknown_top_level_field_is_flagged():
    doc = make_manifest()
    doc["owner"] = "alice"
    assert "manifest: unknown field 'owner'" in validate_subnet_manifest(doc)


def test_validation_never_echoes_values():
    doc = make_manifest()
    doc["auth_mode"] = SECRET
    doc["capability_class"] = SECRET
    doc["endpoints"][0]["path"] = f"/v1/generate?key={SECRET}"
    doc["error_codes"]["X"] = SECRET
    doc["rate_limits"]["rpm"] = SECRET
    errors = validate_subnet_manifest(doc)
    assert errors
    assert all(SECRET not in e for e in errors)


def test_validation_is_deterministic_and_does_not_mutate():
    doc = make_manifest()
    doc["netuid"] = -5
    doc["endpoints"].append({})
    snapshot = copy.deepcopy(doc)
    assert validate_subnet_manifest(doc) == validate_subnet_manifest(doc)
    assert doc == snapshot


# --- compute_manifest_digest ----------------------------------------------------

def test_digest_format_and_stability():
    digest = compute_manifest_digest(make_manifest())
    assert digest.startswith("sha256:") and len(digest) == len("sha256:") + 64
    assert digest == compute_manifest_digest(make_manifest())


def test_digest_ignores_key_and_endpoint_order():
    doc = make_manifest()
    reordered = {key: doc[key] for key in reversed(list(doc))}
    reordered["endpoints"] = list(reversed(doc["endpoints"]))
    assert compute_manifest_digest(reordered) == compute_manifest_digest(doc)


def test_digest_changes_with_content():
    doc = make_manifest()
    changed = make_manifest()
    changed["endpoints"][0]["request_schema"]["required"].append("max_tokens")
    assert compute_manifest_digest(doc) != compute_manifest_digest(changed)


def test_digest_of_empty_manifest():
    assert compute_manifest_digest({}).startswith("sha256:")


def test_digest_rejects_non_mapping():
    with pytest.raises(TypeError):
        compute_manifest_digest(["not", "a", "mapping"])


@pytest.mark.parametrize("bad", [math.nan, math.inf, object(), {1: "x"}, {1, 2}])
def test_digest_rejects_non_canonical_values(bad):
    with pytest.raises(ValueError):
        compute_manifest_digest({"netuid": 1, "extra": bad})


def test_digest_does_not_mutate_input():
    doc = make_manifest()
    doc["endpoints"].reverse()
    snapshot = copy.deepcopy(doc)
    compute_manifest_digest(doc)
    assert doc == snapshot


# --- diff_subnet_manifests ------------------------------------------------------

def test_identical_manifests_have_no_diff():
    assert diff_subnet_manifests(make_manifest(), make_manifest()) == []


def test_minor_version_bump_with_new_endpoint_is_not_breaking():
    old, new = make_manifest(), make_manifest()
    new["api_version"] = "1.3.0"
    new["endpoints"].append({
        "name": "embed", "method": "POST", "path": "/v1/embed",
        "request_schema": {}, "response_schema": {},
    })
    new["error_codes"]["TIMEOUT"] = 504
    new["rate_limits"]["requests_per_minute"] = 120
    assert diff_subnet_manifests(old, new) == [
        {"path": "api_version", "change": "changed", "severity": "info", "old": "1.2.0", "new": "1.3.0"},
        {"path": "endpoints.embed", "change": "added", "severity": "non_breaking", "old": None, "new": "embed"},
        {"path": "error_codes.TIMEOUT", "change": "added", "severity": "non_breaking", "old": None, "new": 504},
        {"path": "rate_limits.requests_per_minute", "change": "changed", "severity": "non_breaking",
         "old": 60, "new": 120},
    ]


def test_breaking_changes_are_flagged():
    old, new = make_manifest(), make_manifest()
    new["api_version"] = "2.0.0"
    new["auth_mode"] = "api_key"
    new["endpoints"] = [new["endpoints"][0]]
    new["endpoints"][0]["method"] = "PUT"
    new["endpoints"][0]["request_schema"] = {"type": "object", "required": ["prompt", "seed"]}
    new["error_codes"]["RATE_LIMITED"] = 503
    new["rate_limits"]["burst"] = 5
    new["rate_limits"]["concurrent"] = 2
    changes = diff_subnet_manifests(old, new)
    by_path = {c["path"]: c for c in changes}
    assert [c["path"] for c in changes] == sorted(by_path)
    for path in ("api_version", "auth_mode", "endpoints.health", "endpoints.generate.method",
                 "endpoints.generate.request_schema", "error_codes.RATE_LIMITED",
                 "rate_limits.burst", "rate_limits.concurrent"):
        assert by_path[path]["severity"] == "breaking", path
    schema_change = by_path["endpoints.generate.request_schema"]
    assert schema_change["old"].startswith("sha256:") and schema_change["new"].startswith("sha256:")
    assert by_path["endpoints.health"]["change"] == "removed"


@pytest.mark.parametrize("old_version, new_version, severity", [
    ("1.2.0", "1.2.1", "info"),
    ("1.2.0", "1.1.9", "breaking"),
    ("1.2.0", "2.0.0", "breaking"),
    ("1.2.0", "garbage", "breaking"),
])
def test_api_version_severity(old_version, new_version, severity):
    old, new = make_manifest(), make_manifest()
    old["api_version"], new["api_version"] = old_version, new_version
    (change,) = diff_subnet_manifests(old, new)
    assert change["severity"] == severity


def test_removed_error_code_and_rate_limit_are_non_breaking():
    old, new = make_manifest(), make_manifest()
    del new["error_codes"]["BAD_REQUEST"]
    del new["rate_limits"]["burst"]
    changes = diff_subnet_manifests(old, new)
    assert [(c["path"], c["change"], c["severity"]) for c in changes] == [
        ("error_codes.BAD_REQUEST", "removed", "non_breaking"),
        ("rate_limits.burst", "removed", "non_breaking"),
    ]


@pytest.mark.parametrize("bad", [None, [], "x", 3, {"endpoints": "nope", "error_codes": [1], "rate_limits": None}])
def test_diff_tolerates_malformed_input(bad):
    changes = diff_subnet_manifests(bad, make_manifest())
    assert changes == diff_subnet_manifests(bad, make_manifest())
    assert {"path": "netuid", "change": "added", "severity": "breaking", "old": None, "new": 18} in changes
    assert all(c["change"] == "added" for c in changes)
    removed = diff_subnet_manifests(make_manifest(), bad)
    assert all(c["change"] == "removed" for c in removed)


def test_diff_of_two_empty_inputs():
    assert diff_subnet_manifests({}, {}) == []
    assert diff_subnet_manifests(None, None) == []


def test_diff_redacts_invalid_values_and_hides_schemas():
    old, new = make_manifest(), make_manifest()
    new["auth_mode"] = SECRET
    new["endpoints"][0]["path"] = f"/v1/generate?token={SECRET}"
    new["endpoints"][0]["response_schema"] = {"example": SECRET}
    new["error_codes"][f"token={SECRET}"] = 1
    new["endpoints"].append({"name": SECRET + " x", "method": "GET", "path": "/x",
                             "request_schema": {}, "response_schema": {}})
    changes = diff_subnet_manifests(old, new)
    assert SECRET not in repr(changes)
    by_path = {c["path"]: c for c in changes}
    assert by_path["auth_mode"]["new"] == "<invalid>"
    assert by_path["endpoints.generate.path"]["new"] == "<invalid>"
    assert by_path["endpoints.generate.response_schema"]["severity"] == "breaking"


def test_diff_is_deterministic_and_does_not_mutate():
    old, new = make_manifest(), make_manifest()
    new["netuid"] = 19
    new["endpoints"].reverse()
    snapshots = copy.deepcopy((old, new))
    first = diff_subnet_manifests(old, new)
    assert first == diff_subnet_manifests(old, new)
    assert first == [{"path": "netuid", "change": "changed", "severity": "breaking", "old": 18, "new": 19}]
    assert (old, new) == snapshots
