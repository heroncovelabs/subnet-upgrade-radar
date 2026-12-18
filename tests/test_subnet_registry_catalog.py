import json

import pytest

from subnet_upgrade_radar.public_status_site import render_public_status_html
from subnet_upgrade_radar.subnet_registry_catalog import (
    CatalogError,
    RegistryCatalog,
    SubnetRepo,
    load_catalog,
    loads_catalog,
    parse_catalog,
    validate_catalog,
)


def _catalog(*subnets, **extra):
    return {"version": 1, "subnets": list(subnets), **extra}


def _subnet(netuid=1, name="Apex", repo="https://github.com/example/apex", **extra):
    return {"netuid": netuid, "name": name, "repo": repo, **extra}


def test_parse_applies_defaults_and_sorts_by_netuid():
    raw = _catalog(
        _subnet(18, "Cortex", "vendor/cortex", ref="v2.1.0", paths=["neurons", "cortex"]),
        _subnet(1, "  Apex  "),
    )
    catalog = parse_catalog(raw)
    assert catalog == RegistryCatalog(
        version=1,
        subnets=(
            SubnetRepo(1, "Apex", "https://github.com/example/apex", "main", (".",), True, True),
            SubnetRepo(18, "Cortex", "vendor/cortex", "v2.1.0", ("neurons", "cortex"), True, True),
        ),
    )
    assert catalog.subnets[0].is_remote
    assert not catalog.subnets[1].is_remote


def test_parse_does_not_mutate_input_and_version_defaults():
    raw = {"subnets": [_subnet()]}
    snapshot = json.loads(json.dumps(raw))
    catalog = parse_catalog(raw)
    assert raw == snapshot
    assert catalog.version == 1


def test_scan_and_publish_targets_respect_flags():
    catalog = parse_catalog(
        _catalog(
            _subnet(3, "C", "repos/c", scan=False),
            _subnet(2, "B", "repos/b", publish=False),
            _subnet(1, "A", "repos/a"),
        )
    )
    assert [s.netuid for s in catalog.scan_targets()] == [1, 2]
    assert [s.netuid for s in catalog.publish_targets()] == [1, 3]
    assert catalog.get(2).name == "B"
    assert catalog.get(99) is None


def test_status_site_subnets_defaults_missing_results_to_unknown():
    catalog = parse_catalog(
        _catalog(
            _subnet(1, "A", "repos/a"),
            _subnet(2, "B", "repos/b", publish=False),
            _subnet(3, "C", "repos/c", scan=False),
        )
    )
    subnets = catalog.status_site_subnets({1: "compatible", 2: "incompatible"}, {1: "ok"})
    assert subnets == [
        {"netuid": 1, "name": "A", "status": "compatible", "note": "ok"},
        {"netuid": 3, "name": "C", "status": "unknown", "note": ""},
    ]
    html = render_public_status_html({"subnets": subnets})
    assert "Compatible" in html and "Unknown" in html


def test_validate_valid_catalog_has_no_errors():
    assert validate_catalog(_catalog(_subnet(), _subnet(2, "B", "b"))) == []


@pytest.mark.parametrize(
    "raw, expected",
    [
        ([], ["catalog: must be a mapping"]),
        ({"version": 1}, ["subnets: must be a list"]),
        (_catalog(), ["subnets: at least one subnet is required"]),
        (
            {"version": 2, "subnets": [_subnet()], "extra": 1},
            ["extra: unknown field", "version: unsupported catalog version (expected 1)"],
        ),
        ({"version": True, "subnets": [_subnet()]}, ["version: unsupported catalog version (expected 1)"]),
    ],
)
def test_validate_top_level_errors(raw, expected):
    assert validate_catalog(raw) == expected


def test_validate_reports_every_subnet_error_in_order():
    raw = _catalog(
        "not-a-mapping",
        {"netuid": True, "name": " ", "colour": "red"},
        _subnet(70000, "Big", "big", scan="yes", publish=1),
    )
    assert validate_catalog(raw) == [
        "subnets[0]: must be a mapping",
        "subnets[1].colour: unknown field",
        "subnets[1].repo: required field is missing",
        "subnets[1].netuid: must be an integer",
        "subnets[1].name: must be a non-empty printable string",
        "subnets[2].netuid: 70000 is outside the valid range 0..65535",
        "subnets[2].scan: must be a boolean",
        "subnets[2].publish: must be a boolean",
    ]


def test_validate_duplicate_netuid_and_repo():
    raw = _catalog(
        _subnet(1, "A", "repos/a"),
        _subnet(1, "B", "repos/b"),
        _subnet(2, "C", "repos/a", ref="main"),
        _subnet(3, "D", "repos/a", ref="dev"),
    )
    assert validate_catalog(raw) == [
        "subnets[1].netuid: duplicate netuid 1 (see subnets[0])",
        "subnets[2].repo: same repository and ref as subnets[0]",
    ]


@pytest.mark.parametrize(
    "repo, message",
    [
        ("", "must be a non-empty string without surrounding whitespace"),
        (" repos/a", "must be a non-empty string without surrounding whitespace"),
        (42, "must be a non-empty string without surrounding whitespace"),
        ("/abs/repo", "must be a relative path inside the repository"),
        ("../outside", "must be a relative path inside the repository"),
        ("repos\\win", "must be a relative path inside the repository"),
        ("http://github.com/example/apex", "remote repositories must use https"),
        ("git://github.com/example/apex", "remote repositories must use https"),
        ("https://github.com", "must include a host and repository path"),
        ("https:///example/apex", "must include a host and repository path"),
        ("https://github.com:notaport/example", "is not a valid URL"),
    ],
)
def test_validate_rejects_bad_repo(repo, message):
    assert validate_catalog(_catalog(_subnet(repo=repo))) == [f"subnets[0].repo: {message}"]


def test_repo_credentials_are_rejected_without_echoing_them():
    token = "hunter2"
    errors = validate_catalog(_catalog(_subnet(repo=f"https://bot:{token}@github.com/example/apex")))
    assert errors == ["subnets[0].repo: must not embed credentials"]
    with pytest.raises(CatalogError) as excinfo:
        parse_catalog(_catalog(_subnet(repo=f"https://{token}@github.com/example/apex")))
    assert token not in str(excinfo.value)


@pytest.mark.parametrize("ref", ["", "has space", "-x", 7, "tab\there"])
def test_validate_rejects_bad_ref(ref):
    assert validate_catalog(_catalog(_subnet(ref=ref))) == [
        "subnets[0].ref: must be a non-empty git ref without whitespace or a leading '-'"
    ]


@pytest.mark.parametrize(
    "paths, expected",
    [
        ([], ["subnets[0].paths: must be a non-empty list of relative paths"]),
        ("src", ["subnets[0].paths: must be a non-empty list of relative paths"]),
        (["src", ""], ["subnets[0].paths[1]: must be a non-empty string"]),
        (["src", "src"], ["subnets[0].paths[1]: duplicate path 'src'"]),
        (["/etc"], ["subnets[0].paths[0]: must be a relative path inside the repository"]),
        (["a/../../b"], ["subnets[0].paths[0]: must be a relative path inside the repository"]),
    ],
)
def test_validate_rejects_bad_paths(paths, expected):
    assert validate_catalog(_catalog(_subnet(paths=paths))) == expected


def test_parse_raises_catalog_error_with_all_errors():
    with pytest.raises(CatalogError) as excinfo:
        parse_catalog(_catalog(_subnet(netuid=-1), _subnet(2, "", "b")))
    assert excinfo.value.errors == [
        "subnets[0].netuid: -1 is outside the valid range 0..65535",
        "subnets[1].name: must be a non-empty printable string",
    ]
    assert isinstance(excinfo.value, ValueError)


def test_loads_catalog_parses_json_and_reports_invalid_json():
    text = json.dumps(_catalog(_subnet(netuid=0, name="Root", repo="root")))
    assert loads_catalog(text).subnets == (SubnetRepo(0, "Root", "root"),)
    with pytest.raises(CatalogError) as excinfo:
        loads_catalog("{not json")
    assert excinfo.value.errors[0].startswith("catalog: invalid JSON")


def test_load_catalog_reads_file(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_catalog(_subnet(netuid=65535))), encoding="utf-8")
    assert load_catalog(path).subnets[0].netuid == 65535
    assert load_catalog(str(path)) == load_catalog(path)
