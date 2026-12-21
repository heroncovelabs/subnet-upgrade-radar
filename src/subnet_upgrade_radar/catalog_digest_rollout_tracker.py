"""Track rollout of public verification catalog digests across miners (stdlib only).

The public repo publishes a verification catalog with one entry per profile.
Each entry names the ``current`` digest and the ``legacy`` digests that are
still accepted while the rollout is in progress::

    {"text-v2": {"current": "sha256:bb", "legacy": ["sha256:aa"]}}

Miners are injected as an iterable of mappings, one per hotkey::

    {"hotkey": "5F...", "active": True, "qualifications": {"text-v2": "sha256:aa"}}

Digests are non-empty strings compared case-insensitively after stripping
whitespace.  Only active miners are tracked.  For every profile each active
miner lands in exactly one bucket:

* ``current`` -- qualified against the profile's current digest;
* ``legacy`` -- qualified against one of its legacy digests;
* ``unknown`` -- qualified against a digest the catalog does not list;
* ``missing`` -- holds no qualification for the profile.

:func:`track_catalog_digest_rollout` returns a :class:`CatalogRolloutReport`
with per-profile :class:`ProfileRollout` records (ordered by profile name) and
the hotkeys that are current on every profile versus those still lagging.
Hotkeys are always sorted, so equal inputs give equal reports regardless of
input order.  :func:`render_rollout_markdown` formats the report for posting.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "ADOPTION_DECIMALS",
    "CatalogRolloutReport",
    "ProfileRollout",
    "render_rollout_markdown",
    "track_catalog_digest_rollout",
]

ADOPTION_DECIMALS = 6
"""Decimal places kept on reported adoption ratios."""


@dataclass(frozen=True)
class ProfileRollout:
    """Which active miners hold current vs legacy qualifications for one profile."""

    profile: str
    current_digest: str
    current: tuple[str, ...]
    legacy: tuple[str, ...]
    unknown: tuple[str, ...]
    missing: tuple[str, ...]
    adoption: float


@dataclass(frozen=True)
class CatalogRolloutReport:
    """Deterministic catalog digest rollout status across all profiles."""

    active_miners: int
    profiles: tuple[ProfileRollout, ...]
    fully_current: tuple[str, ...]
    lagging: tuple[str, ...]


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value.strip()


def _digest(value: Any, label: str) -> str:
    return _name(value, label).lower()


def _parse_catalog(catalog: Mapping[str, Any]) -> dict[str, tuple[str, frozenset[str]]]:
    """Return ``{profile: (current, legacy_digests)}`` from a validated catalog."""
    if not isinstance(catalog, Mapping):
        raise TypeError(f"catalog must be a mapping, got {type(catalog).__name__}")
    if not catalog:
        raise ValueError("catalog must list at least one profile")
    parsed: dict[str, tuple[str, frozenset[str]]] = {}
    for raw_profile, entry in catalog.items():
        profile = _name(raw_profile, "profile name")
        if profile in parsed:
            raise ValueError(f"duplicate profile {profile!r} in catalog")
        if not isinstance(entry, Mapping):
            raise TypeError(f"catalog entry for {profile!r} must be a mapping")
        if "current" not in entry:
            raise ValueError(f"catalog entry for {profile!r} is missing 'current'")
        current = _digest(entry["current"], f"current digest of {profile!r}")
        raw_legacy = entry.get("legacy", ())
        if isinstance(raw_legacy, (str, bytes, Mapping)) or not isinstance(raw_legacy, Iterable):
            raise TypeError(f"legacy digests of {profile!r} must be an iterable of strings")
        legacy = frozenset(_digest(item, f"legacy digest of {profile!r}") for item in raw_legacy)
        if current in legacy:
            raise ValueError(f"current digest of {profile!r} is also listed as legacy")
        parsed[profile] = (current, legacy)
    return parsed


def _parse_miners(
    miners: Iterable[Mapping[str, Any]], profiles: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    """Return ``{hotkey: {profile: digest}}`` for active miners only."""
    if isinstance(miners, (str, bytes, Mapping)) or not isinstance(miners, Iterable):
        raise TypeError("miners must be an iterable of miner mappings")
    seen: set[str] = set()
    active: dict[str, dict[str, str]] = {}
    for record in miners:
        if not isinstance(record, Mapping):
            raise TypeError(f"each miner must be a mapping, got {type(record).__name__}")
        if "hotkey" not in record:
            raise ValueError("miner is missing 'hotkey'")
        hotkey = _name(record["hotkey"], "hotkey")
        if hotkey in seen:
            raise ValueError(f"duplicate hotkey {hotkey!r}")
        seen.add(hotkey)
        is_active = record.get("active", True)
        if not isinstance(is_active, bool):
            raise TypeError(f"active flag of {hotkey!r} must be a bool")
        qualifications = record.get("qualifications", {})
        if not isinstance(qualifications, Mapping):
            raise TypeError(f"qualifications of {hotkey!r} must be a mapping")
        held: dict[str, str] = {}
        for raw_profile, raw_digest in qualifications.items():
            profile = _name(raw_profile, f"profile name of {hotkey!r}")
            if profile not in profiles:
                raise ValueError(f"{hotkey!r} holds a qualification for unknown profile {profile!r}")
            held[profile] = _digest(raw_digest, f"digest of {hotkey!r} for {profile!r}")
        if is_active:
            active[hotkey] = held
    return active


def _profile_rollout(
    profile: str, current: str, legacy: frozenset[str], miners: Mapping[str, Mapping[str, str]]
) -> ProfileRollout:
    buckets: dict[str, list[str]] = {"current": [], "legacy": [], "unknown": [], "missing": []}
    for hotkey in sorted(miners):
        digest = miners[hotkey].get(profile)
        if digest is None:
            bucket = "missing"
        elif digest == current:
            bucket = "current"
        elif digest in legacy:
            bucket = "legacy"
        else:
            bucket = "unknown"
        buckets[bucket].append(hotkey)
    adoption = Fraction(len(buckets["current"]), len(miners)) if miners else Fraction(0)
    return ProfileRollout(
        profile=profile,
        current_digest=current,
        current=tuple(buckets["current"]),
        legacy=tuple(buckets["legacy"]),
        unknown=tuple(buckets["unknown"]),
        missing=tuple(buckets["missing"]),
        adoption=round(float(adoption), ADOPTION_DECIMALS),
    )


def track_catalog_digest_rollout(
    catalog: Mapping[str, Any], miners: Iterable[Mapping[str, Any]]
) -> CatalogRolloutReport:
    """Report which active miners hold current vs legacy catalog qualifications.

    Raises ``TypeError`` for badly shaped input (non-mapping catalog, entries,
    miners or qualifications, non-bool ``active`` flags) and ``ValueError`` for
    an empty catalog, empty names or digests, duplicate profiles or hotkeys, a
    current digest also listed as legacy, or a qualification for a profile the
    catalog does not list.
    """
    parsed = _parse_catalog(catalog)
    active = _parse_miners(miners, parsed)
    profiles = tuple(
        _profile_rollout(profile, current, legacy, active)
        for profile, (current, legacy) in sorted(parsed.items())
    )
    fully_current = tuple(
        hotkey for hotkey in sorted(active) if all(hotkey in rollout.current for rollout in profiles)
    )
    lagging = tuple(hotkey for hotkey in sorted(active) if hotkey not in fully_current)
    return CatalogRolloutReport(
        active_miners=len(active),
        profiles=profiles,
        fully_current=fully_current,
        lagging=lagging,
    )


def render_rollout_markdown(report: CatalogRolloutReport) -> str:
    """Render ``report`` as a Markdown table signed by the Ormas team."""
    lines = [
        "## Verification catalog digest rollout",
        "",
        f"Active miners: {report.active_miners} "
        f"(fully current: {len(report.fully_current)}, lagging: {len(report.lagging)})",
        "",
        "| Profile | Current digest | Current | Legacy | Unknown | Missing | Adoption |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rollout in report.profiles:
        lines.append(
            f"| {rollout.profile} | `{rollout.current_digest}` | {len(rollout.current)} "
            f"| {len(rollout.legacy)} | {len(rollout.unknown)} | {len(rollout.missing)} "
            f"| {rollout.adoption:.1%} |"
        )
    lines += [
        "",
        "Digests are taken from the public repo verification catalog.",
        "",
        "-- The Ormas team",
    ]
    return "\n".join(lines) + "\n"
