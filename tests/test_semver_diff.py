import pytest

from subnet_upgrade_radar.semver_diff import (
    classify_release_bump,
    find_breaking_keywords,
    parse_semver,
)

# --- parse_semver ------------------------------------------------------------


@pytest.mark.parametrize(
    "version, expected",
    [
        ("1.2.3", (1, 2, 3, "")),
        ("0.0.0", (0, 0, 0, "")),
        ("v9.10.11", (9, 10, 11, "")),
        ("V1.0.0", (1, 0, 0, "")),
        ("  2.0.0\n", (2, 0, 0, "")),
        ("1.0.0-rc.1", (1, 0, 0, "rc.1")),
        ("1.0.0-alpha-beta.0.x-y", (1, 0, 0, "alpha-beta.0.x-y")),
        ("1.0.0-0a.1", (1, 0, 0, "0a.1")),
        ("1.0.0+build.5", (1, 0, 0, "")),
        ("1.0.0-beta.2+sha.abc123", (1, 0, 0, "beta.2")),
        ("10.200.3000", (10, 200, 3000, "")),
    ],
)
def test_parse_semver_valid(version, expected):
    assert parse_semver(version) == expected


@pytest.mark.parametrize(
    "version",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "1.2.3-",
        "1.2.3-rc..1",
        "1.2.3-rc.01",
        "1.2.3+",
        "1.2.3-rc_1",
        "vv1.2.3",
        "a.b.c",
        "1.2.3 extra",
        "١.2.3",  # non-ASCII digit
    ],
)
def test_parse_semver_rejects_invalid(version):
    with pytest.raises(ValueError):
        parse_semver(version)


@pytest.mark.parametrize("version", [None, 123, 1.2, b"1.2.3"])
def test_parse_semver_rejects_non_strings(version):
    with pytest.raises(TypeError):
        parse_semver(version)


# --- classify_release_bump: bump kinds ---------------------------------------


@pytest.mark.parametrize(
    "old, new, bump",
    [
        ("1.2.3", "2.0.0", "major"),
        ("1.2.3", "2.5.7", "major"),
        ("0.9.9", "1.0.0", "major"),
        ("1.2.3", "1.3.0", "minor"),
        ("1.2.3", "1.3.9", "minor"),
        ("1.2.3", "1.2.4", "patch"),
        ("1.2.3", "1.2.4-rc.1", "patch"),
        ("1.0.0-rc.1", "1.0.0-rc.2", "prerelease"),
        ("1.0.0-alpha", "1.0.0-beta", "prerelease"),
        ("1.0.0-rc.1", "1.0.0", "prerelease"),
        ("1.2.3", "1.2.3", "none"),
        ("v1.2.3", "1.2.3+build.7", "none"),
        ("2.0.0", "1.9.9", "downgrade"),
        ("1.2.3", "1.2.2", "downgrade"),
        ("1.0.0", "1.0.0-rc.1", "downgrade"),
        ("1.0.0-rc.2", "1.0.0-rc.1", "downgrade"),
    ],
)
def test_classify_bump_kind(old, new, bump):
    assert classify_release_bump(old, new)["bump"] == bump


@pytest.mark.parametrize(
    "old, new",
    [
        # SemVer 2.0.0 section 11 precedence chain, each step must be an upgrade.
        ("1.0.0-alpha", "1.0.0-alpha.1"),
        ("1.0.0-alpha.1", "1.0.0-alpha.beta"),
        ("1.0.0-alpha.beta", "1.0.0-beta"),
        ("1.0.0-beta", "1.0.0-beta.2"),
        ("1.0.0-beta.2", "1.0.0-beta.11"),
        ("1.0.0-beta.11", "1.0.0-rc.1"),
    ],
)
def test_prerelease_precedence_follows_spec(old, new):
    assert classify_release_bump(old, new)["bump"] == "prerelease"
    assert classify_release_bump(new, old)["bump"] == "downgrade"


def test_classify_returns_full_result_shape():
    result = classify_release_bump("v1.4.2", "2.0.0-rc.1", "Removed legacy RPC.")
    assert result == {
        "old": (1, 4, 2, ""),
        "new": (2, 0, 0, "rc.1"),
        "bump": "major",
        "is_prerelease": True,
        "breaking_keywords": ["removed"],
        "breaking": True,
    }


def test_major_bump_is_breaking_without_notes():
    result = classify_release_bump("1.0.0", "2.0.0")
    assert result["breaking"] is True
    assert result["breaking_keywords"] == []
    assert result["is_prerelease"] is False


def test_minor_bump_without_keywords_is_not_breaking():
    result = classify_release_bump("1.0.0", "1.1.0", "Adds new subnet metrics.")
    assert result["breaking"] is False
    assert result["breaking_keywords"] == []


# --- breaking-change keywords -------------------------------------------------


@pytest.mark.parametrize(
    "notes, keywords",
    [
        ("", []),
        ("Bug fixes and performance improvements.", []),
        ("BREAKING CHANGE: axon port is now required", ["BREAKING CHANGE"]),
        ("breaking changes ahead", ["BREAKING CHANGE"]),
        ("BREAKING-CHANGE: new storage layout", ["BREAKING CHANGE"]),
        ("The `serve_axon` call was REMOVED.", ["removed"]),
        ("Deprecated: weights_v1", ["deprecated"]),
        ("Migration   required before upgrading.", ["migration required"]),
        ("migration\nrequired", ["migration required"]),
        (
            "Migration required; deprecated foo; removed bar. BREAKING CHANGE.",
            ["BREAKING CHANGE", "removed", "deprecated", "migration required"],
        ),
        ("removed removed removed", ["removed"]),
    ],
)
def test_find_breaking_keywords(notes, keywords):
    assert find_breaking_keywords(notes) == keywords


@pytest.mark.parametrize(
    "notes",
    [
        "unremoved items stay",
        "removedness is not a word",
        "undeprecated helpers",
        "a migration is not required",
        "breaking the build is bad",
        "nonbreaking change",
    ],
)
def test_keywords_require_whole_words(notes):
    assert find_breaking_keywords(notes) == []


def test_keywords_make_patch_release_breaking():
    result = classify_release_bump("1.2.3", "1.2.4", "Deprecated the old CLI flag.")
    assert result["bump"] == "patch"
    assert result["breaking_keywords"] == ["deprecated"]
    assert result["breaking"] is True


def test_notes_must_be_string():
    with pytest.raises(TypeError):
        classify_release_bump("1.0.0", "1.0.1", None)


def test_invalid_versions_raise_value_error():
    with pytest.raises(ValueError):
        classify_release_bump("1.0", "1.0.1")
    with pytest.raises(ValueError):
        classify_release_bump("1.0.0", "latest")


def test_classification_is_deterministic():
    notes = "Removed X. BREAKING CHANGE. Deprecated Y. Migration required."
    results = [classify_release_bump("1.9.0", "2.0.0", notes) for _ in range(5)]
    assert all(result == results[0] for result in results)
    assert results[0]["breaking_keywords"] == [
        "BREAKING CHANGE",
        "removed",
        "deprecated",
        "migration required",
    ]
