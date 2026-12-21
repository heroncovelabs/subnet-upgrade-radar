"""Verify a multi-machine rolling deploy with pure standard-library logic.

Each machine is provided as a mapping with the following fields:

* ``machine`` (required): unique, non-empty machine identifier.
* ``release_tag``: non-empty release tag reported by the machine.
* ``git_sha``: hexadecimal commit SHA reported as deployed. Full 40- or
  64-character object IDs are accepted; an abbreviated machine SHA of at least
  seven characters is accepted when it is a prefix of the target SHA.
* ``ready``: whether the readiness probe passed.
* ``readiness_checks``: optional mapping of check name to boolean result. Every
  declared check must be ``True``; an explicitly failed check also fails.
* ``reachable``: optional boolean, default ``True``. An unreachable machine
  cannot be verified.

A machine is healthy only when it is reachable, reports the exact target
release tag and target git SHA, is ready, and has no failed readiness checks.
The target release tag is compared verbatim after trimming surrounding
whitespace. Git SHAs and readiness check names are case-insensitive.

The verifier is deterministic: results are keyed by sorted machine ids and
reasons are always emitted in a fixed order, regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MachineCheck",
    "RollingDeployReport",
    "verify_rolling_deploy",
]

_MIN_SHORT_SHA = 7
_GIT_SHA_TOKEN_RE = re.compile(r"[0-9a-fA-F]+")
_RELEASE_SEPARATORS = re.compile(r"\s+")


def _require_text(value: Any, field: str) -> str:
    """Return a trimmed, non-empty one-line string or raise ``ValueError``."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    text = value.strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty string")
    return _RELEASE_SEPARATORS.sub(" ", text)


def _normalize_git_sha(value: Any, field: str, *, allow_short: bool = False) -> str:
    """Validate a git SHA and return it lowercased.

    Full object IDs use 40 hexadecimal characters (SHA-1) or 64 (SHA-256).
    Short object IDs need at least seven characters and are accepted only when
    ``allow_short`` is true.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a hexadecimal string")
    text = value.strip().lower()
    if not text or _GIT_SHA_TOKEN_RE.fullmatch(text) is None:
        raise ValueError(f"{field} must be a hexadecimal git SHA")
    if allow_short:
        if not (_MIN_SHORT_SHA <= len(text) <= 64):
            raise ValueError(
                f"{field} must be between {_MIN_SHORT_SHA} and 64 hexadecimal characters"
            )
    elif len(text) not in (40, 64):
        raise ValueError(f"{field} must be a full 40- or 64-character git SHA")
    return text


def _normalize_readiness_checks(value: Any, machine: str) -> dict[str, bool]:
    """Return a normalized ``{check: passed}`` mapping for one machine."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"machine {machine!r} readiness_checks must be a mapping or None")
    checks: dict[str, bool] = {}
    for raw_name, raw_result in value.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"machine {machine!r} readiness check names must be non-empty strings")
        name = _require_text(raw_name, f"machine {machine!r} readiness check name").lower()
        if not isinstance(raw_result, bool):
            raise ValueError(
                f"machine {machine!r} readiness check {raw_name!r} must be a bool"
            )
        if name in checks:
            raise ValueError(
                f"machine {machine!r} has duplicate readiness check {raw_name!r}"
            )
        checks[name] = raw_result
    return dict(sorted(checks.items()))


@dataclass(frozen=True)
class MachineCheck:
    """Verification outcome for a single machine in the rolling deploy."""

    machine: str
    healthy: bool
    release_tag: str
    git_sha: str
    ready: bool
    reachable: bool
    readiness_checks: tuple[tuple[str, bool], ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary with stable keys."""
        return {
            "machine": self.machine,
            "healthy": self.healthy,
            "release_tag": self.release_tag,
            "git_sha": self.git_sha,
            "ready": self.ready,
            "reachable": self.reachable,
            "readiness_checks": dict(self.readiness_checks),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RollingDeployReport:
    """Aggregate verification report for a rolling deploy."""

    target_release_tag: str
    target_git_sha: str
    total_machines: int
    healthy_count: int
    unhealthy_count: int
    converged: bool
    healthy_machines: tuple[str, ...]
    unhealthy_machines: tuple[str, ...]
    machines: tuple[MachineCheck, ...]
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether the rolling deploy is healthy and fully converged."""
        return self.converged

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary with deterministic ordering."""
        return {
            "target_release_tag": self.target_release_tag,
            "target_git_sha": self.target_git_sha,
            "total_machines": self.total_machines,
            "healthy_count": self.healthy_count,
            "unhealthy_count": self.unhealthy_count,
            "converged": self.converged,
            "healthy_machines": list(self.healthy_machines),
            "unhealthy_machines": list(self.unhealthy_machines),
            "machines": [machine.to_dict() for machine in self.machines],
            "reasons": list(self.reasons),
        }


def _normalize_machine(
    raw: Any, index: int
) -> tuple[str, str, str, bool, bool, dict[str, bool]]:
    """Validate and normalize one machine record."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"machines[{index}] must be a mapping")
    machine = _require_text(raw.get("machine"), f"machines[{index}] machine")
    for required in ("release_tag", "git_sha", "ready"):
        if required not in raw:
            raise ValueError(f"machine {machine!r} is missing required field {required!r}")
    release_tag = _require_text(raw["release_tag"], f"machine {machine!r} release_tag")
    git_sha = _normalize_git_sha(
        raw["git_sha"], f"machine {machine!r} git_sha", allow_short=True
    )
    ready = raw["ready"]
    if not isinstance(ready, bool):
        raise ValueError(f"machine {machine!r} ready must be a bool")
    reachable = raw.get("reachable", True)
    if not isinstance(reachable, bool):
        raise ValueError(f"machine {machine!r} reachable must be a bool")
    checks = _normalize_readiness_checks(raw.get("readiness_checks"), machine)
    return machine, release_tag, git_sha, ready, reachable, checks


def _sha_matches(candidate: str, target: str) -> bool:
    """Return True when ``candidate`` equals ``target`` or is a valid short prefix."""
    if len(candidate) in (40, 64):
        return candidate == target
    return len(candidate) >= _MIN_SHORT_SHA and target.startswith(candidate)


def _machine_reasons(
    *,
    reachable: bool,
    release_tag: str,
    target_release_tag: str,
    git_sha: str,
    target_git_sha: str,
    ready: bool,
    readiness_checks: dict[str, bool],
) -> tuple[str, ...]:
    """Collect the ordered list of reasons a machine is unhealthy."""
    reasons: list[str] = []
    if not reachable:
        reasons.append("machine is unreachable")
    if release_tag != target_release_tag:
        reasons.append(
            f"release_tag {release_tag!r} does not match target {target_release_tag!r}"
        )
    if not _sha_matches(git_sha, target_git_sha):
        reasons.append(f"git_sha {git_sha!r} does not match target {target_git_sha!r}")
    if not ready:
        reasons.append("readiness probe did not pass")
    failed_checks = tuple(name for name, passed in readiness_checks.items() if not passed)
    if failed_checks:
        reasons.append("readiness checks failed: " + ", ".join(failed_checks))
    return tuple(reasons)


def verify_rolling_deploy(
    machines: Iterable[Mapping[str, Any]],
    *,
    target_release_tag: str | None = None,
    target_git_sha: str | None = None,
    release_tag: str | None = None,
    git_sha: str | None = None,
    require_non_empty: bool = True,
) -> RollingDeployReport:
    """Verify that every machine converged on the target release and git SHA.

    Args:
        machines: Iterable of machine mappings. Each mapping must contain
            ``machine``, ``release_tag``, ``git_sha`` and ``ready``; optional
            fields are ``readiness_checks`` and ``reachable``.
        target_release_tag: Release tag every machine must report (alias:
            ``release_tag``).
        target_git_sha: Full git SHA every machine must report (alias:
            ``git_sha``). Abbreviated machine SHAs are accepted when they
            prefix the target.
        require_non_empty: When ``True`` (default), an empty machine list fails
            with ``ValueError`` because convergence cannot be demonstrated.

    Returns:
        A :class:`RollingDeployReport` whose machine entries are sorted by
        machine id.

    Raises:
        TypeError: if ``machines`` is a string, bytes, mapping, or not iterable.
        ValueError: for invalid target fields, malformed machine records,
            duplicate machine ids, invalid git SHAs, non-bool readiness values,
            or an empty fleet when ``require_non_empty`` is true.
    """
    if target_release_tag is not None and release_tag is not None:
        raise ValueError("provide either target_release_tag or release_tag, not both")
    if target_git_sha is not None and git_sha is not None:
        raise ValueError("provide either target_git_sha or git_sha, not both")
    release_value = target_release_tag if target_release_tag is not None else release_tag
    sha_value = target_git_sha if target_git_sha is not None else git_sha
    target_release = _require_text(release_value, "target_release_tag")
    target_sha = _normalize_git_sha(sha_value, "target_git_sha")
    if isinstance(machines, (str, bytes, Mapping)) or not isinstance(machines, Iterable):
        raise TypeError("machines must be an iterable of machine mappings")
    if not isinstance(require_non_empty, bool):
        raise TypeError("require_non_empty must be a bool")

    normalized: list[tuple[str, str, str, bool, bool, dict[str, bool]]] = []
    seen: set[str] = set()
    for index, raw in enumerate(machines):
        record = _normalize_machine(raw, index)
        machine = record[0]
        if machine in seen:
            raise ValueError(f"duplicate machine id {machine!r}")
        seen.add(machine)
        normalized.append(record)
    if require_non_empty and not normalized:
        raise ValueError("at least one machine is required to verify a rolling deploy")

    results: list[MachineCheck] = []
    for machine, release_tag, git_sha, ready, reachable, checks in sorted(
        normalized, key=lambda item: item[0]
    ):
        reasons = _machine_reasons(
            reachable=reachable,
            release_tag=release_tag,
            target_release_tag=target_release,
            git_sha=git_sha,
            target_git_sha=target_sha,
            ready=ready,
            readiness_checks=checks,
        )
        results.append(
            MachineCheck(
                machine=machine,
                healthy=not reasons,
                release_tag=release_tag,
                git_sha=git_sha,
                ready=ready,
                reachable=reachable,
                readiness_checks=tuple(checks.items()),
                reasons=reasons,
            )
        )

    healthy_machines = tuple(result.machine for result in results if result.healthy)
    unhealthy_machines = tuple(result.machine for result in results if not result.healthy)
    converged = bool(results) and not unhealthy_machines
    aggregate_reasons: tuple[str, ...]
    if not results:
        aggregate_reasons = ("no machines provided",)
    else:
        aggregate_reasons = tuple(
            f"{result.machine}: {reason}"
            for result in results
            if not result.healthy
            for reason in result.reasons
        )

    return RollingDeployReport(
        target_release_tag=target_release,
        target_git_sha=target_sha,
        total_machines=len(results),
        healthy_count=len(healthy_machines),
        unhealthy_count=len(unhealthy_machines),
        converged=converged,
        healthy_machines=healthy_machines,
        unhealthy_machines=unhealthy_machines,
        machines=tuple(results),
        reasons=aggregate_reasons,
    )
