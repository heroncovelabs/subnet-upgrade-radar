"""Match a repository's manifest files to supported Docker execution profiles.

Given the relative paths of files in a repository and the profiles offered by
an execution catalog, decide which supported profiles (``python-pytest``,
``node-test``, ``pnpm``, ``go-test``, ``cargo-test``) fit the repository and
explain when an expected lockfile is missing.  Pure stdlib, no I/O.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Directories whose contents are vendored or generated and never describe the
# repository itself.
SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "vendor", "target", "__pycache__"})


@dataclass(frozen=True)
class _ProfileRule:
    manifests: tuple[str, ...]
    lockfiles: tuple[str, ...]


# Canonical order of supported profiles; results follow this order.
_RULES: dict[str, _ProfileRule] = {
    "python-pytest": _ProfileRule(
        manifests=("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt"),
        lockfiles=("requirements.lock", "poetry.lock", "uv.lock", "Pipfile.lock", "pdm.lock"),
    ),
    "node-test": _ProfileRule(
        manifests=("package.json",),
        lockfiles=("package-lock.json", "npm-shrinkwrap.json", "yarn.lock"),
    ),
    "pnpm": _ProfileRule(
        manifests=("package.json",),
        lockfiles=("pnpm-lock.yaml",),
    ),
    "go-test": _ProfileRule(manifests=("go.mod",), lockfiles=("go.sum",)),
    "cargo-test": _ProfileRule(manifests=("Cargo.toml",), lockfiles=("Cargo.lock",)),
}

SUPPORTED_PROFILES: tuple[str, ...] = tuple(_RULES)

# Files that mark a Node repository as managed by pnpm rather than npm/yarn.
_PNPM_MARKERS = frozenset({"pnpm-lock.yaml", "pnpm-workspace.yaml"})


@dataclass(frozen=True)
class ProfileMatch:
    """A supported execution profile that fits the repository.

    ``manifests`` and ``lockfiles`` hold the matching repository paths (sorted).
    ``missing_lockfiles`` lists the accepted lockfile names when none was found,
    and ``explanation`` describes the match in human-readable form.
    """

    profile: str
    manifests: tuple[str, ...]
    lockfiles: tuple[str, ...]
    missing_lockfiles: tuple[str, ...]
    explanation: str

    @property
    def has_lockfile(self) -> bool:
        """True when at least one accepted lockfile is present."""
        return bool(self.lockfiles)


def _normalize_path(path: object) -> str | None:
    """Return a clean ``/``-separated relative path, or None if unusable."""
    if not isinstance(path, str):
        return None
    parts = [p for p in path.strip().replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or ".." in parts or any(p in SKIP_DIRS for p in parts[:-1]):
        return None
    return "/".join(parts)


def _normalize_paths(manifest_files: Iterable[object] | str | None) -> tuple[str, ...]:
    if manifest_files is None:
        return ()
    if isinstance(manifest_files, str):
        manifest_files = [manifest_files]
    elif not isinstance(manifest_files, Iterable):
        return ()
    paths = {p for p in map(_normalize_path, manifest_files) if p is not None}
    return tuple(sorted(paths))


def _profile_name(entry: object) -> str | None:
    """Extract a profile name from a string or a mapping with name/id."""
    if isinstance(entry, Mapping):
        entry = entry.get("name", entry.get("id"))
    if not isinstance(entry, str):
        return None
    return entry.strip().lower() or None


def _catalog_names(catalog_profiles: Iterable[object] | str | None) -> frozenset[str]:
    if catalog_profiles is None:
        return frozenset()
    if isinstance(catalog_profiles, str):
        catalog_profiles = [catalog_profiles]
    elif not isinstance(catalog_profiles, Iterable):
        return frozenset()
    return frozenset(n for n in map(_profile_name, catalog_profiles) if n is not None)


def _basename(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _explain(profile: str, rule: _ProfileRule, manifests: tuple[str, ...], lockfiles: tuple[str, ...]) -> str:
    manifest_names = ", ".join(sorted({_basename(p) for p in manifests}))
    if lockfiles:
        lock_names = ", ".join(sorted({_basename(p) for p in lockfiles}))
        return f"{profile}: found {manifest_names} with lockfile {lock_names}."
    expected = " or ".join(rule.lockfiles)
    return (
        f"{profile}: found {manifest_names} but no lockfile; "
        f"expected {expected} for reproducible dependency installs."
    )


def match_repo_to_profiles(
    manifest_files: Iterable[str] | str | None,
    catalog_profiles: Iterable[str | Mapping[str, object]] | str | None,
) -> list[ProfileMatch]:
    """Return the catalog profiles that fit a repository, in canonical order.

    ``manifest_files`` are repository-relative file paths (any depth; files
    under vendored directories such as ``node_modules`` are ignored).
    ``catalog_profiles`` are profile names, or mappings with a ``name``/``id``
    key; names are matched case-insensitively and unsupported ones are ignored.
    Malformed entries are skipped rather than raising.

    A Node repository fits ``pnpm`` when it carries ``pnpm-lock.yaml`` or
    ``pnpm-workspace.yaml`` and ``node-test`` otherwise.
    """
    paths = _normalize_paths(manifest_files)
    catalog = _catalog_names(catalog_profiles)
    uses_pnpm = any(_basename(p) in _PNPM_MARKERS for p in paths)

    matches: list[ProfileMatch] = []
    for profile, rule in _RULES.items():
        if profile not in catalog:
            continue
        if profile == "pnpm" and not uses_pnpm:
            continue
        if profile == "node-test" and uses_pnpm:
            continue
        manifests = tuple(p for p in paths if _basename(p) in rule.manifests)
        if not manifests:
            continue
        lockfiles = tuple(p for p in paths if _basename(p) in rule.lockfiles)
        matches.append(
            ProfileMatch(
                profile=profile,
                manifests=manifests,
                lockfiles=lockfiles,
                missing_lockfiles=() if lockfiles else rule.lockfiles,
                explanation=_explain(profile, rule, manifests, lockfiles),
            )
        )
    return matches
