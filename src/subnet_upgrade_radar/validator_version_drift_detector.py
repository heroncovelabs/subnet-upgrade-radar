"""Validator client-version drift detection for a subnet snapshot (stdlib only).

Validators are injected as an iterable of mappings, each with a non-empty
string ``hotkey`` and a string ``version`` (the client version it reports).
Hotkeys must be unique.  ``expectedVersion`` is the semantic version every
validator should run; it must parse with
:func:`subnet_upgrade_radar.semver_diff.parse_semver`.

:func:`detectValidatorVersionDrift` returns one :class:`VersionDriftFinding`
per validator that does not run ``expectedVersion``:

* ``kind`` is ``"lagging"`` when the validator runs an older version and
  ``"diverging"`` when it runs a newer one or reports a version that is not
  valid SemVer;
* ``drift`` is the most significant differing component (``"major"``,
  ``"minor"``, ``"patch"`` or ``"prerelease"``), or ``"unparseable"``;
* ``severity`` follows :data:`DRIFT_SEVERITY`.

Versions that differ only in build metadata or a leading ``v`` count as the
expected version.  Findings are ordered by severity (most severe first), then
hotkey, so equal inputs always give equal output regardless of input order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .semver_diff import BUMP_DOWNGRADE, BUMP_NONE, classify_release_bump, parse_semver

__all__ = [
    "DRIFT_SEVERITY",
    "VersionDriftFinding",
    "detectValidatorVersionDrift",
]

KIND_LAGGING = "lagging"
KIND_DIVERGING = "diverging"
DRIFT_UNPARSEABLE = "unparseable"

DRIFT_SEVERITY = {
    "major": "critical",
    DRIFT_UNPARSEABLE: "critical",
    "minor": "warning",
    "patch": "info",
    "prerelease": "info",
}
"""Severity reported for each drift magnitude."""

_SEVERITY_RANK = {"critical": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class VersionDriftFinding:
    """One validator whose client version differs from the expected version."""

    hotkey: str
    version: str
    expected_version: str
    kind: str
    drift: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _normalize(validators: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Return ``{hotkey: version}`` from validated validator records."""
    if isinstance(validators, (str, bytes, Mapping)) or not isinstance(validators, Iterable):
        raise TypeError("validators must be an iterable of validator mappings")
    versions: dict[str, str] = {}
    for record in validators:
        if not isinstance(record, Mapping):
            raise TypeError(f"each validator must be a mapping, got {type(record).__name__}")
        if "hotkey" not in record or "version" not in record:
            raise ValueError("each validator needs 'hotkey' and 'version'")
        hotkey = record["hotkey"]
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ValueError(f"validator hotkey must be a non-empty string, got {hotkey!r}")
        if hotkey in versions:
            raise ValueError(f"duplicate validator hotkey {hotkey!r}")
        version = record["version"]
        if not isinstance(version, str):
            raise TypeError(
                f"version of {hotkey!r} must be a string, got {type(version).__name__}"
            )
        versions[hotkey] = version
    return versions


def _finding(hotkey: str, version: str, expected: str) -> VersionDriftFinding | None:
    """Compare one validator's version with ``expected``; ``None`` when in sync."""
    try:
        parse_semver(version)
    except ValueError:
        return VersionDriftFinding(
            hotkey=hotkey,
            version=version,
            expected_version=expected,
            kind=KIND_DIVERGING,
            drift=DRIFT_UNPARSEABLE,
            severity=DRIFT_SEVERITY[DRIFT_UNPARSEABLE],
            detail=f"Validator {hotkey} reports unparseable version {version!r}; expected {expected}.",
        )
    bump = classify_release_bump(expected, version)["bump"]
    if bump == BUMP_NONE:
        return None
    if bump == BUMP_DOWNGRADE:
        kind = KIND_LAGGING
        drift = classify_release_bump(version, expected)["bump"]
        relation = "behind"
    else:
        kind = KIND_DIVERGING
        drift = bump
        relation = "ahead of"
    return VersionDriftFinding(
        hotkey=hotkey,
        version=version,
        expected_version=expected,
        kind=kind,
        drift=drift,
        severity=DRIFT_SEVERITY[drift],
        detail=f"Validator {hotkey} runs {version}, {relation} expected {expected} ({drift}).",
    )


def detectValidatorVersionDrift(
    validators: Iterable[Mapping[str, Any]], expectedVersion: str
) -> list[VersionDriftFinding]:
    """Report every validator whose client version drifts from ``expectedVersion``.

    Raises ``TypeError`` for non-iterable input, non-mapping records or
    non-string versions, and ``ValueError`` for missing fields, empty or
    duplicate hotkeys, and an invalid ``expectedVersion``.
    """
    parse_semver(expectedVersion)
    versions = _normalize(validators)
    findings = [
        finding
        for hotkey, version in versions.items()
        if (finding := _finding(hotkey, version, expectedVersion)) is not None
    ]
    return sorted(findings, key=lambda f: (_SEVERITY_RANK[f.severity], f.hotkey))
