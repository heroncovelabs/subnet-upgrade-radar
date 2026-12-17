import pytest

from subnet_upgrade_radar.docker_profile import (
    SUPPORTED_PROFILES,
    ProfileMatch,
    match_repo_to_profiles,
)

ALL = list(SUPPORTED_PROFILES)


def names(matches):
    return [m.profile for m in matches]


def test_python_repo_with_lockfile():
    [match] = match_repo_to_profiles(["pyproject.toml", "requirements.lock", "src/a.py"], ALL)
    assert match == ProfileMatch(
        profile="python-pytest",
        manifests=("pyproject.toml",),
        lockfiles=("requirements.lock",),
        missing_lockfiles=(),
        explanation="python-pytest: found pyproject.toml with lockfile requirements.lock.",
    )
    assert match.has_lockfile


def test_python_repo_missing_lockfile_is_explained():
    [match] = match_repo_to_profiles(["setup.py", "requirements.txt"], ALL)
    assert match.manifests == ("requirements.txt", "setup.py")
    assert not match.has_lockfile
    assert match.missing_lockfiles == (
        "requirements.lock",
        "poetry.lock",
        "uv.lock",
        "Pipfile.lock",
        "pdm.lock",
    )
    assert "no lockfile" in match.explanation
    assert "poetry.lock" in match.explanation


@pytest.mark.parametrize(
    "files, profile, lockfile",
    [
        (["package.json", "package-lock.json"], "node-test", "package-lock.json"),
        (["package.json", "yarn.lock"], "node-test", "yarn.lock"),
        (["package.json", "pnpm-lock.yaml"], "pnpm", "pnpm-lock.yaml"),
        (["go.mod", "go.sum"], "go-test", "go.sum"),
        (["Cargo.toml", "Cargo.lock"], "cargo-test", "Cargo.lock"),
    ],
)
def test_each_profile_with_lockfile(files, profile, lockfile):
    [match] = match_repo_to_profiles(files, ALL)
    assert match.profile == profile
    assert match.lockfiles == (lockfile,)
    assert match.missing_lockfiles == ()


@pytest.mark.parametrize(
    "files, profile, missing",
    [
        (["package.json"], "node-test", ("package-lock.json", "npm-shrinkwrap.json", "yarn.lock")),
        (["package.json", "pnpm-workspace.yaml"], "pnpm", ("pnpm-lock.yaml",)),
        (["go.mod"], "go-test", ("go.sum",)),
        (["Cargo.toml"], "cargo-test", ("Cargo.lock",)),
    ],
)
def test_each_profile_missing_lockfile(files, profile, missing):
    [match] = match_repo_to_profiles(files, ALL)
    assert match.profile == profile
    assert match.lockfiles == ()
    assert match.missing_lockfiles == missing
    for name in missing:
        assert name in match.explanation


def test_pnpm_repo_does_not_also_match_node_test():
    matches = match_repo_to_profiles(["package.json", "pnpm-lock.yaml", "package-lock.json"], ALL)
    assert names(matches) == ["pnpm"]


def test_polyglot_repo_matches_in_canonical_order():
    files = ["Cargo.toml", "go.mod", "web/package.json", "pyproject.toml", "uv.lock"]
    assert names(match_repo_to_profiles(files, ALL)) == [
        "python-pytest",
        "node-test",
        "go-test",
        "cargo-test",
    ]


def test_only_catalog_profiles_are_returned():
    files = ["pyproject.toml", "go.mod"]
    assert names(match_repo_to_profiles(files, ["go-test"])) == ["go-test"]
    assert match_repo_to_profiles(files, ["ruby-rspec"]) == []


def test_catalog_accepts_mappings_and_is_case_insensitive():
    catalog = [{"name": " Go-Test "}, {"id": "CARGO-TEST"}, {"other": 1}, 42, None, ""]
    files = ["go.mod", "Cargo.toml", "pyproject.toml"]
    assert names(match_repo_to_profiles(files, catalog)) == ["go-test", "cargo-test"]


def test_single_string_inputs_are_treated_as_one_entry():
    assert names(match_repo_to_profiles("go.mod", "go-test")) == ["go-test"]


def test_nested_paths_and_windows_separators():
    [match] = match_repo_to_profiles(["services\\api\\go.mod", "./services/api/go.sum"], ALL)
    assert match.manifests == ("services/api/go.mod",)
    assert match.lockfiles == ("services/api/go.sum",)


def test_vendored_and_traversal_paths_are_ignored():
    files = ["node_modules/left-pad/package.json", "../Cargo.toml", ".venv/lib/setup.py"]
    assert match_repo_to_profiles(files, ALL) == []


@pytest.mark.parametrize(
    "files, catalog",
    [
        (None, ALL),
        ([], ALL),
        (["pyproject.toml"], None),
        (["pyproject.toml"], []),
        (123, ALL),
        (["pyproject.toml"], 3.5),
        ([None, 7, b"go.mod", "", "   ", "/", "."], ALL),
    ],
)
def test_empty_or_malformed_inputs_return_empty(files, catalog):
    assert match_repo_to_profiles(files, catalog) == []


def test_manifest_names_are_case_sensitive():
    assert match_repo_to_profiles(["cargo.toml", "GO.MOD"], ALL) == []


def test_duplicates_are_collapsed():
    [match] = match_repo_to_profiles(["go.mod", "go.mod", "./go.mod"], ALL)
    assert match.manifests == ("go.mod",)


def test_explanation_does_not_echo_directory_names():
    [match] = match_repo_to_profiles(["secret-token-abc123/go.mod"], ALL)
    assert "secret-token-abc123" not in match.explanation


def test_deterministic_regardless_of_input_order():
    files = ["go.mod", "pyproject.toml", "b/package.json", "a/package.json", "go.sum"]
    first = match_repo_to_profiles(files, ALL)
    second = match_repo_to_profiles(list(reversed(files)), list(reversed(ALL)))
    assert first == second
    assert first[1].manifests == ("a/package.json", "b/package.json")


def test_generator_inputs_are_supported():
    files = (f for f in ["Cargo.toml", "Cargo.lock"])
    catalog = (p for p in ["cargo-test"])
    assert names(match_repo_to_profiles(files, catalog)) == ["cargo-test"]


def test_profile_match_is_immutable():
    [match] = match_repo_to_profiles(["go.mod"], ALL)
    with pytest.raises(AttributeError):
        match.profile = "other"
