"""Runner-version rollout matrix: verify active hosts against an approved release pin.

Pure stdlib. Every active host in the fleet must run the pinned runner version
and carry the pinned relay-policy digest. Each host belongs to either the
"public repo" or the "private repo" deployment scope; the matrix reports
per-host findings plus per-scope totals so a Graded rollout can be gated on a
single ``compliant`` flag.

Host statuses:

* ``compliant``: version and digest both match the pin.
* ``version_drift``: version differs (``behind`` or ``ahead`` of the pin).
* ``digest_drift``: relay-policy digest differs from the pin.
* ``version_and_digest_drift``: both differ.

Inactive hosts are listed as skipped and never affect compliance. Output is
deterministic: rows are sorted by host id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "REPO_SCOPES",
    "HostRow",
    "ReleasePin",
    "RolloutMatrix",
    "build_rollout_matrix",
    "render_markdown",
]

REPO_SCOPES = ("public repo", "private repo")
SIGNATURE = "The Ormas team"

_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HOST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _parse_version(field: str, value: Any) -> tuple[int, int, int]:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    match = _VERSION_RE.match(value)
    if match is None:
        raise ValueError(f"{field} must be MAJOR.MINOR.PATCH, got {value!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _check_digest(field: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if _DIGEST_RE.match(value) is None:
        raise ValueError(f"{field} must be 'sha256:' followed by 64 lowercase hex chars")
    return value


@dataclass(frozen=True)
class ReleasePin:
    """Approved runner version and relay-policy digest for the fleet."""

    runner_version: str
    relay_policy_digest: str

    def __post_init__(self) -> None:
        _parse_version("pin.runner_version", self.runner_version)
        _check_digest("pin.relay_policy_digest", self.relay_policy_digest)


@dataclass(frozen=True)
class HostRow:
    """Compliance finding for a single host."""

    host_id: str
    repo_scope: str
    active: bool
    runner_version: str
    relay_policy_digest: str
    version_status: str
    digest_matches: bool
    status: str


@dataclass(frozen=True)
class RolloutMatrix:
    """Fleet-wide compliance result against a release pin."""

    pin: ReleasePin
    rows: tuple[HostRow, ...]
    scope_totals: dict[str, dict[str, int]]

    @property
    def active_rows(self) -> tuple[HostRow, ...]:
        return tuple(row for row in self.rows if row.active)

    @property
    def non_compliant(self) -> tuple[HostRow, ...]:
        return tuple(row for row in self.active_rows if row.status != "compliant")

    @property
    def compliant(self) -> bool:
        return not self.non_compliant


def _version_status(host: tuple[int, int, int], pin: tuple[int, int, int]) -> str:
    if host == pin:
        return "match"
    return "behind" if host < pin else "ahead"


def _status(version_status: str, digest_matches: bool) -> str:
    version_ok = version_status == "match"
    if version_ok and digest_matches:
        return "compliant"
    if digest_matches:
        return "version_drift"
    if version_ok:
        return "digest_drift"
    return "version_and_digest_drift"


def _build_row(index: int, host: Any, pin: ReleasePin) -> HostRow:
    if not isinstance(host, Mapping):
        raise TypeError(f"hosts[{index}] must be a mapping")
    for key in ("host_id", "repo_scope", "runner_version", "relay_policy_digest"):
        if key not in host:
            raise ValueError(f"hosts[{index}] missing required key: {key}")

    host_id = host["host_id"]
    if not isinstance(host_id, str) or _HOST_ID_RE.match(host_id) is None:
        raise ValueError(f"hosts[{index}].host_id must be a non-empty identifier")
    scope = host["repo_scope"]
    if scope not in REPO_SCOPES:
        raise ValueError(f"{host_id}.repo_scope must be one of {list(REPO_SCOPES)}")
    active = host.get("active", True)
    if not isinstance(active, bool):
        raise TypeError(f"{host_id}.active must be a bool")

    version = _parse_version(f"{host_id}.runner_version", host["runner_version"])
    digest = _check_digest(f"{host_id}.relay_policy_digest", host["relay_policy_digest"])
    version_status = _version_status(version, _parse_version("pin", pin.runner_version))
    digest_matches = digest == pin.relay_policy_digest
    status = _status(version_status, digest_matches) if active else "skipped"
    return HostRow(
        host_id=host_id,
        repo_scope=scope,
        active=active,
        runner_version=host["runner_version"],
        relay_policy_digest=digest,
        version_status=version_status,
        digest_matches=digest_matches,
        status=status,
    )


def build_rollout_matrix(pin: ReleasePin, hosts: Sequence[Mapping[str, Any]]) -> RolloutMatrix:
    """Check every host against ``pin`` and return a deterministic matrix.

    Each host mapping needs ``host_id``, ``repo_scope`` ("public repo" or
    "private repo"), ``runner_version`` and ``relay_policy_digest``; ``active``
    is optional and defaults to ``True``.

    Raises ``TypeError``/``ValueError`` on malformed input, duplicate host ids,
    or a fleet without any active host (compliance cannot be verified).
    """
    if not isinstance(pin, ReleasePin):
        raise TypeError("pin must be a ReleasePin")
    if isinstance(hosts, (str, bytes)) or not isinstance(hosts, Sequence):
        raise TypeError("hosts must be a sequence of mappings")

    rows: dict[str, HostRow] = {}
    for index, host in enumerate(hosts):
        row = _build_row(index, host, pin)
        if row.host_id in rows:
            raise ValueError(f"duplicate host_id: {row.host_id}")
        rows[row.host_id] = row

    ordered = tuple(rows[host_id] for host_id in sorted(rows))
    if not any(row.active for row in ordered):
        raise ValueError("fleet has no active hosts")

    scope_totals = {
        scope: {"active": 0, "compliant": 0, "non_compliant": 0, "skipped": 0}
        for scope in REPO_SCOPES
    }
    for row in ordered:
        totals = scope_totals[row.repo_scope]
        if not row.active:
            totals["skipped"] += 1
            continue
        totals["active"] += 1
        totals["compliant" if row.status == "compliant" else "non_compliant"] += 1

    return RolloutMatrix(pin=pin, rows=ordered, scope_totals=scope_totals)


def render_markdown(matrix: RolloutMatrix) -> str:
    """Render the matrix as a Markdown report signed by the Ormas team."""
    verdict = "COMPLIANT" if matrix.compliant else "NON-COMPLIANT"
    lines = [
        "# Runner version rollout matrix",
        "",
        f"Pinned runner version: `{matrix.pin.runner_version}`",
        f"Pinned relay-policy digest: `{matrix.pin.relay_policy_digest}`",
        f"Verdict: **{verdict}**",
        "",
        "| Host | Scope | Runner version | Version | Digest | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in matrix.rows:
        digest = "match" if row.digest_matches else "mismatch"
        lines.append(
            f"| {row.host_id} | {row.repo_scope} | {row.runner_version} "
            f"| {row.version_status} | {digest} | {row.status} |"
        )
    lines.append("")
    for scope in REPO_SCOPES:
        totals = matrix.scope_totals[scope]
        lines.append(
            f"- {scope}: {totals['compliant']}/{totals['active']} active hosts compliant, "
            f"{totals['skipped']} skipped"
        )
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
