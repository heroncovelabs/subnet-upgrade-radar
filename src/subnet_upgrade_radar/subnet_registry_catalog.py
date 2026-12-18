"""Load and validate a multi-subnet repository catalog (stdlib only).

The catalog drives batch compatibility scanning (one SDK scan per subnet repository)
and status-site publishing (one badge per published subnet). Expected shape::

    {
        "version": 1,
        "subnets": [
            {"netuid": 1, "name": "Apex",
             "repo": "https://github.com/example/apex",
             "ref": "main",                 # optional, default "main"
             "paths": ["neurons", "apex"],  # optional, default ["."]
             "scan": true,                  # optional, default true
             "publish": true},              # optional, default true
            {"netuid": 18, "name": "Cortex", "repo": "vendor/cortex"},
        ],
    }

``repo`` is either an ``https://`` URL or a relative local path. Repository URLs must
not embed credentials; such errors refer to the field by path and never echo the value.
Validation collects every problem instead of stopping at the first one, and all
messages and results are ordered deterministically.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from urllib.parse import urlsplit

CATALOG_VERSION = 1
NETUID_MAX = 65535  # netuids are u16 on-chain
DEFAULT_REF = "main"
DEFAULT_PATHS = (".",)

TOP_LEVEL_KEYS = ("version", "subnets")
SUBNET_KEYS = ("netuid", "name", "repo", "ref", "paths", "scan", "publish")


class CatalogError(ValueError):
    """Raised when a catalog is invalid; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("invalid subnet registry catalog:\n" + "\n".join(self.errors))


@dataclass(frozen=True)
class SubnetRepo:
    """A validated catalog record for one subnet repository."""

    netuid: int
    name: str
    repo: str
    ref: str = DEFAULT_REF
    paths: tuple[str, ...] = DEFAULT_PATHS
    scan: bool = True
    publish: bool = True

    @property
    def is_remote(self) -> bool:
        return self.repo.startswith("https://")


@dataclass(frozen=True)
class RegistryCatalog:
    """A validated catalog; ``subnets`` is sorted by netuid."""

    version: int
    subnets: tuple[SubnetRepo, ...]

    def get(self, netuid: int) -> SubnetRepo | None:
        return next((subnet for subnet in self.subnets if subnet.netuid == netuid), None)

    def scan_targets(self) -> list[SubnetRepo]:
        """Subnets selected for batch compatibility scanning, ordered by netuid."""
        return [subnet for subnet in self.subnets if subnet.scan]

    def publish_targets(self) -> list[SubnetRepo]:
        """Subnets shown on the public status site, ordered by netuid."""
        return [subnet for subnet in self.subnets if subnet.publish]

    def status_site_subnets(
        self, results: Mapping[int, str], notes: Mapping[int, str] | None = None
    ) -> list[dict[str, Any]]:
        """Build the ``subnets`` section for ``public_status_site.render_public_status_html``.

        ``results`` maps netuid to a badge status; published subnets without a result
        (for example because scanning is disabled) are reported as ``"unknown"``.
        """
        notes = notes or {}
        return [
            {
                "netuid": subnet.netuid,
                "name": subnet.name,
                "status": results.get(subnet.netuid, "unknown"),
                "note": notes.get(subnet.netuid, ""),
            }
            for subnet in self.publish_targets()
        ]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_clean_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _unknown_keys(mapping: Mapping[Any, Any], allowed: tuple[str, ...], path: str) -> list[str]:
    prefix = f"{path}." if path else ""
    return [
        f"{prefix}{key}: unknown field" for key in sorted(map(str, mapping)) if key not in allowed
    ]


def _check_relative_path(value: str, path: str) -> list[str]:
    posix = PurePosixPath(value)
    if "\\" in value or posix.is_absolute() or ".." in posix.parts:
        return [f"{path}: must be a relative path inside the repository"]
    return []


def _check_repo(repo: Any, path: str) -> list[str]:
    if not _is_clean_text(repo) or repo != repo.strip():
        return [f"{path}: must be a non-empty string without surrounding whitespace"]
    if "://" not in repo:
        return _check_relative_path(repo, path)
    try:
        parts = urlsplit(repo)
        parts.port  # raises ValueError on a malformed port
    except ValueError:
        return [f"{path}: is not a valid URL"]
    if parts.scheme != "https":
        return [f"{path}: remote repositories must use https"]
    if parts.username is not None or parts.password is not None:
        return [f"{path}: must not embed credentials"]
    if not parts.hostname or parts.path.strip("/") == "":
        return [f"{path}: must include a host and repository path"]
    return []


def _check_ref(ref: Any, path: str) -> list[str]:
    if not _is_clean_text(ref) or any(char.isspace() for char in ref) or ref.startswith("-"):
        return [f"{path}: must be a non-empty git ref without whitespace or a leading '-'"]
    return []


def _check_paths(paths: Any, path: str) -> list[str]:
    if not isinstance(paths, list) or not paths:
        return [f"{path}: must be a non-empty list of relative paths"]
    errors: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(paths):
        item_path = f"{path}[{index}]"
        if not _is_clean_text(item):
            errors.append(f"{item_path}: must be a non-empty string")
        elif item in seen:
            errors.append(f"{item_path}: duplicate path {item!r}")
        else:
            seen.add(item)
            errors.extend(_check_relative_path(item, item_path))
    return errors


def _check_subnet(raw: Any, path: str) -> list[str]:
    if not isinstance(raw, Mapping):
        return [f"{path}: must be a mapping"]
    errors = _unknown_keys(raw, SUBNET_KEYS, path)
    missing = [key for key in ("netuid", "name", "repo") if key not in raw]
    errors.extend(f"{path}.{key}: required field is missing" for key in missing)
    netuid = raw.get("netuid")
    if "netuid" in raw:
        if not _is_int(netuid):
            errors.append(f"{path}.netuid: must be an integer")
        elif not 0 <= netuid <= NETUID_MAX:
            errors.append(f"{path}.netuid: {netuid} is outside the valid range 0..{NETUID_MAX}")
    if "name" in raw and not _is_clean_text(raw["name"]):
        errors.append(f"{path}.name: must be a non-empty printable string")
    if "repo" in raw:
        errors.extend(_check_repo(raw["repo"], f"{path}.repo"))
    if "ref" in raw:
        errors.extend(_check_ref(raw["ref"], f"{path}.ref"))
    if "paths" in raw:
        errors.extend(_check_paths(raw["paths"], f"{path}.paths"))
    for flag in ("scan", "publish"):
        if flag in raw and not isinstance(raw[flag], bool):
            errors.append(f"{path}.{flag}: must be a boolean")
    return errors


def validate_catalog(raw: Any) -> list[str]:
    """Return every validation error for ``raw`` (an empty list means it is valid)."""
    if not isinstance(raw, Mapping):
        return ["catalog: must be a mapping"]
    errors = _unknown_keys(raw, TOP_LEVEL_KEYS, "")
    version = raw.get("version", CATALOG_VERSION)
    if not _is_int(version) or version != CATALOG_VERSION:
        errors.append(f"version: unsupported catalog version (expected {CATALOG_VERSION})")
    subnets = raw.get("subnets")
    if not isinstance(subnets, list):
        errors.append("subnets: must be a list")
        return errors
    if not subnets:
        errors.append("subnets: at least one subnet is required")
    netuids: dict[int, int] = {}
    repos: dict[tuple[Any, Any], int] = {}
    for index, subnet in enumerate(subnets):
        path = f"subnets[{index}]"
        errors.extend(_check_subnet(subnet, path))
        if not isinstance(subnet, Mapping):
            continue
        netuid = subnet.get("netuid")
        if _is_int(netuid):
            if netuid in netuids:
                first = netuids[netuid]
                errors.append(f"{path}.netuid: duplicate netuid {netuid} (see subnets[{first}])")
            else:
                netuids[netuid] = index
        repo_key = (subnet.get("repo"), subnet.get("ref", DEFAULT_REF))
        if isinstance(repo_key[0], str) and isinstance(repo_key[1], str):
            if repo_key in repos:
                errors.append(f"{path}.repo: same repository and ref as subnets[{repos[repo_key]}]")
            else:
                repos[repo_key] = index
    return errors


def parse_catalog(raw: Any) -> RegistryCatalog:
    """Validate ``raw`` and return a :class:`RegistryCatalog`; raise :class:`CatalogError`."""
    errors = validate_catalog(raw)
    if errors:
        raise CatalogError(errors)
    subnets = [
        SubnetRepo(
            netuid=entry["netuid"],
            name=entry["name"].strip(),
            repo=entry["repo"],
            ref=entry.get("ref", DEFAULT_REF),
            paths=tuple(entry.get("paths", DEFAULT_PATHS)),
            scan=entry.get("scan", True),
            publish=entry.get("publish", True),
        )
        for entry in raw["subnets"]
    ]
    subnets.sort(key=lambda subnet: subnet.netuid)
    return RegistryCatalog(version=raw.get("version", CATALOG_VERSION), subnets=tuple(subnets))


def loads_catalog(text: str) -> RegistryCatalog:
    """Parse a JSON catalog document."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CatalogError([f"catalog: invalid JSON ({exc.msg} at line {exc.lineno})"]) from exc
    return parse_catalog(raw)


def load_catalog(path: str | Path) -> RegistryCatalog:
    """Read and parse a UTF-8 JSON catalog file."""
    return loads_catalog(Path(path).read_text(encoding="utf-8"))
