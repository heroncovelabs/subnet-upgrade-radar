"""Match open capability-map gaps and community bounties to builder profiles.

An :class:`OpenBounty` is an open structural gap or community bounty on one
layer of the capability stack (``GAP_LAYERS``). It requires one programming
``language`` and one ``verification_profile`` (how the delivered work will be
checked, e.g. ``"deterministic-replay"``).

A :class:`BuilderProfile` describes a builder or subnet team: the stack
``layers`` it works on, the ``languages`` it ships in, the
``verification_profiles`` it can satisfy, and its ``open_capacity`` -- how
many more bounties it can take on. A builder is a *candidate* for a bounty
when it covers the bounty's layer, language (compared case-insensitively) and
verification profile and has an open capacity above zero.

:func:`match_bounties` assigns each bounty to at most one candidate, and each
assignment consumes one unit of that builder's capacity. Bounties with the
fewest candidates are assigned first (ties by id), and each takes the
candidate with the most remaining capacity (ties by id). The result is
ordered by bounty id and never depends on input ordering.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .gap_priority_ranker import GAP_LAYERS

__all__ = [
    "MATCHED",
    "NO_CANDIDATE",
    "CAPACITY_EXHAUSTED",
    "BountyMatch",
    "BuilderProfile",
    "OpenBounty",
    "match_bounties",
]

MATCHED = "matched"
NO_CANDIDATE = "no_candidate"
CAPACITY_EXHAUSTED = "capacity_exhausted"

_ID_RE = re.compile(r"^[a-z][a-z0-9-]*$")


@dataclass(frozen=True)
class OpenBounty:
    """An open gap or bounty and the skills needed to close it."""

    id: str
    layer: str
    language: str
    verification_profile: str


@dataclass(frozen=True)
class BuilderProfile:
    """A builder or subnet team and the work it can currently take on."""

    id: str
    layers: tuple[str, ...]
    languages: tuple[str, ...]
    verification_profiles: tuple[str, ...]
    open_capacity: int


@dataclass(frozen=True)
class BountyMatch:
    """The outcome for one bounty.

    ``candidates`` lists every builder meeting the bounty's requirements, by
    id. ``builder_id`` is the assigned builder, or ``None`` when ``status`` is
    :data:`NO_CANDIDATE` (nobody qualifies) or :data:`CAPACITY_EXHAUSTED`
    (every candidate's capacity went to other bounties).
    """

    bounty_id: str
    builder_id: str | None
    status: str
    candidates: tuple[str, ...]


def _require_id(value: object, what: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"{what} id {value!r} must be a lowercase slug")
    return value


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value.strip()


def _require_texts(values: object, what: str) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise ValueError(f"{what} must be a tuple")
    return tuple(_require_text(value, what) for value in values)


def _validate_bounty(bounty: object) -> None:
    if not isinstance(bounty, OpenBounty):
        raise ValueError("bounty must be an OpenBounty")
    _require_id(bounty.id, "bounty")
    if bounty.layer not in GAP_LAYERS:
        raise ValueError(f"bounty {bounty.id!r}: unknown layer {bounty.layer!r}")
    _require_text(bounty.language, f"bounty {bounty.id!r}: language")
    _require_text(bounty.verification_profile, f"bounty {bounty.id!r}: verification_profile")


def _validate_builder(builder: object) -> None:
    if not isinstance(builder, BuilderProfile):
        raise ValueError("builder must be a BuilderProfile")
    _require_id(builder.id, "builder")
    for layer in _require_texts(builder.layers, f"builder {builder.id!r}: layers"):
        if layer not in GAP_LAYERS:
            raise ValueError(f"builder {builder.id!r}: unknown layer {layer!r}")
    _require_texts(builder.languages, f"builder {builder.id!r}: languages")
    _require_texts(builder.verification_profiles, f"builder {builder.id!r}: verification_profiles")
    capacity = builder.open_capacity
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise ValueError(f"builder {builder.id!r}: open_capacity must be an integer >= 0")


def _qualifies(builder: BuilderProfile, bounty: OpenBounty) -> bool:
    layers = {layer.strip() for layer in builder.layers}
    languages = {language.strip().casefold() for language in builder.languages}
    profiles = {profile.strip() for profile in builder.verification_profiles}
    return (
        builder.open_capacity > 0
        and bounty.layer in layers
        and bounty.language.strip().casefold() in languages
        and bounty.verification_profile.strip() in profiles
    )


def _index(items: Iterable, validate, kind: str) -> dict:
    by_id = {}
    for item in items:
        validate(item)
        if item.id in by_id:
            raise ValueError(f"duplicate {kind} id {item.id!r}")
        by_id[item.id] = item
    return by_id


def match_bounties(
    bounties: Iterable[OpenBounty], builders: Iterable[BuilderProfile]
) -> tuple[BountyMatch, ...]:
    """Assign open bounties to qualifying builders within their open capacity.

    Returns one :class:`BountyMatch` per bounty, ordered by bounty id. Raises
    ``ValueError`` for malformed records and duplicate bounty or builder ids.
    """
    bounty_by_id: dict[str, OpenBounty] = _index(bounties, _validate_bounty, "bounty")
    builder_by_id: dict[str, BuilderProfile] = _index(builders, _validate_builder, "builder")

    candidates = {
        bounty_id: tuple(
            sorted(
                builder_id
                for builder_id, builder in builder_by_id.items()
                if _qualifies(builder, bounty)
            )
        )
        for bounty_id, bounty in bounty_by_id.items()
    }
    remaining = {builder_id: builder.open_capacity for builder_id, builder in builder_by_id.items()}

    assigned: dict[str, str] = {}
    for bounty_id in sorted(bounty_by_id, key=lambda b: (len(candidates[b]), b)):
        available = [c for c in candidates[bounty_id] if remaining[c] > 0]
        if available:
            builder_id = min(available, key=lambda c: (-remaining[c], c))
            remaining[builder_id] -= 1
            assigned[bounty_id] = builder_id

    matches = []
    for bounty_id in sorted(bounty_by_id):
        builder_id = assigned.get(bounty_id)
        if builder_id is not None:
            status = MATCHED
        elif candidates[bounty_id]:
            status = CAPACITY_EXHAUSTED
        else:
            status = NO_CANDIDATE
        matches.append(BountyMatch(bounty_id, builder_id, status, candidates[bounty_id]))
    return tuple(matches)
