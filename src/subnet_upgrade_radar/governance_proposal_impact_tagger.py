"""Deterministic impact tags for governance proposals (stdlib only).

A proposal is a mapping with:

* ``id`` or ``proposal_id`` (required): non-empty string or non-negative int.
* ``title`` (optional): display title, carried through unchanged.
* ``type`` (optional): proposal kind such as ``runtime_upgrade``,
  ``parameter_change`` or ``treasury_spend``.
* ``call`` (optional): extrinsic name such as ``sudo_set_tempo``.
* ``parameter_changes`` (optional): a mapping of parameter key to new value,
  a list of keys, or a list of mappings with a ``key`` entry.

Every source string (``type``, ``call`` and each parameter key) is split into
lower-case words, so ``MaxAllowedUids``, ``max-allowed-uids`` and
``max_allowed_uids`` all yield ``max allowed uids``. A source triggers a
category when one of its words appears in that category's keyword set in
:data:`CATEGORY_KEYWORDS`. A proposal without any trigger is tagged
``general``.

The impact level is the highest level among the proposal's categories (see
:data:`CATEGORY_IMPACT`). Tags are returned in input order; categories and
keys inside a tag are sorted, so identical input always yields identical
output.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

__all__ = [
    "CATEGORY_IMPACT",
    "CATEGORY_KEYWORDS",
    "GENERAL_CATEGORY",
    "IMPACT_LEVELS",
    "ProposalImpactTag",
    "tagGovernanceProposalImpacts",
    "tag_governance_proposal_impacts",
]

#: Category assigned when no source matches any keyword.
GENERAL_CATEGORY = "general"

#: Impact levels from lowest to highest.
IMPACT_LEVELS = ("low", "medium", "high")

#: Words that trigger each category, in canonical category order.
CATEGORY_KEYWORDS: dict[str, frozenset[str]] = {
    "runtime": frozenset({"runtime", "code", "spec", "upgrade", "migration"}),
    "consensus": frozenset(
        {"consensus", "kappa", "rho", "bonds", "weights", "commit", "reveal", "alpha", "yuma"}
    ),
    "emission": frozenset({"emission", "emissions", "tempo", "issuance", "reward", "rewards"}),
    "registration": frozenset(
        {"registration", "registrations", "register", "burn", "difficulty", "immunity", "pow", "uids"}
    ),
    "staking": frozenset({"stake", "staking", "unstake", "delegate", "delegation", "take", "nominator"}),
    "treasury": frozenset({"treasury", "spend", "fee", "fees"}),
    "governance": frozenset({"senate", "triumvirate", "vote", "votes", "proposal", "membership"}),
    "rate_limits": frozenset({"rate", "cooldown", "throttle"}),
}

#: Impact level contributed by each category.
CATEGORY_IMPACT: dict[str, str] = {
    "runtime": "high",
    "consensus": "high",
    "emission": "high",
    "registration": "medium",
    "staking": "medium",
    "treasury": "medium",
    "governance": "medium",
    "rate_limits": "low",
    GENERAL_CATEGORY: "low",
}

_CATEGORY_ORDER = {name: index for index, name in enumerate((*CATEGORY_KEYWORDS, GENERAL_CATEGORY))}
_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_SEPARATORS = re.compile(r"[^A-Za-z0-9]+")


@dataclass(frozen=True)
class ProposalImpactTag:
    """Impact tagging result for one proposal.

    Attributes:
        proposal_id: Proposal identifier as a string.
        title: Proposal title, or ``None``.
        proposal_type: Proposal ``type``, or ``None``.
        categories: Triggered categories in canonical order, or ``("general",)``.
        impact: ``low``, ``medium`` or ``high``.
        matched_keys: Sorted parameter keys that triggered a category.
        unmatched_keys: Sorted parameter keys that triggered nothing.
    """

    proposal_id: str
    title: Optional[str]
    proposal_type: Optional[str]
    categories: tuple[str, ...]
    impact: str
    matched_keys: tuple[str, ...]
    unmatched_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "title": self.title,
            "proposal_type": self.proposal_type,
            "categories": list(self.categories),
            "impact": self.impact,
            "matched_keys": list(self.matched_keys),
            "unmatched_keys": list(self.unmatched_keys),
        }


def _words(text: str) -> set[str]:
    spaced = _CAMEL_BOUNDARY.sub(r"\1 \2", _ACRONYM_BOUNDARY.sub(r"\1 \2", text))
    return {word.lower() for word in _SEPARATORS.split(spaced) if word}


def _categories_for(text: str) -> set[str]:
    words = _words(text)
    return {name for name, keywords in CATEGORY_KEYWORDS.items() if words & keywords}


def _proposal_id(proposal: Mapping[str, Any], index: int) -> str:
    raw_id = proposal.get("id")
    alt_id = proposal.get("proposal_id")
    if raw_id is not None and alt_id is not None and raw_id != alt_id:
        raise ValueError(f"proposal {index}: id and proposal_id disagree")
    value = raw_id if raw_id is not None else alt_id
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"proposal {index}: id must be a non-empty string or non-negative int")


def _optional_text(proposal: Mapping[str, Any], name: str, pid: str) -> Optional[str]:
    value = proposal.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"proposal {pid}: {name} must be a string")
    return value


def _parameter_keys(raw: Any, pid: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        entries: Iterable[Any] = raw.keys()
    elif isinstance(raw, (list, tuple)):
        entries = (item.get("key") if isinstance(item, Mapping) else item for item in raw)
    else:
        raise TypeError(f"proposal {pid}: parameter_changes must be a mapping or a list")
    keys = []
    for key in entries:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"proposal {pid}: parameter keys must be non-empty strings")
        keys.append(key.strip())
    return keys


def _tag(proposal: Any, index: int) -> ProposalImpactTag:
    if not isinstance(proposal, Mapping):
        raise TypeError(f"proposal {index} must be a mapping")
    pid = _proposal_id(proposal, index)
    title = _optional_text(proposal, "title", pid)
    proposal_type = _optional_text(proposal, "type", pid)
    call = _optional_text(proposal, "call", pid)

    categories: set[str] = set()
    for text in (proposal_type, call):
        if text:
            categories |= _categories_for(text)

    matched: set[str] = set()
    unmatched: set[str] = set()
    for key in _parameter_keys(proposal.get("parameter_changes"), pid):
        key_categories = _categories_for(key)
        (matched if key_categories else unmatched).add(key)
        categories |= key_categories

    if not categories:
        categories = {GENERAL_CATEGORY}
    ordered = tuple(sorted(categories, key=_CATEGORY_ORDER.__getitem__))
    impact = max((CATEGORY_IMPACT[name] for name in ordered), key=IMPACT_LEVELS.index)
    return ProposalImpactTag(
        proposal_id=pid,
        title=title,
        proposal_type=proposal_type,
        categories=ordered,
        impact=impact,
        matched_keys=tuple(sorted(matched)),
        unmatched_keys=tuple(sorted(unmatched)),
    )


def tag_governance_proposal_impacts(proposals: Iterable[Mapping[str, Any]]) -> list[ProposalImpactTag]:
    """Tag each proposal with impact categories; see the module docstring.

    Raises:
        TypeError: ``proposals`` or one of its fields has the wrong type.
        ValueError: A proposal id is missing, invalid or duplicated, or a
            parameter key is empty.
    """
    if isinstance(proposals, (str, bytes, Mapping)) or not isinstance(proposals, Iterable):
        raise TypeError("proposals must be an iterable of mappings")
    tags: list[ProposalImpactTag] = []
    seen: set[str] = set()
    for index, proposal in enumerate(proposals):
        tag = _tag(proposal, index)
        if tag.proposal_id in seen:
            raise ValueError(f"duplicate proposal id {tag.proposal_id}")
        seen.add(tag.proposal_id)
        tags.append(tag)
    return tags


def tagGovernanceProposalImpacts(proposals: Iterable[Mapping[str, Any]]) -> list[ProposalImpactTag]:
    """camelCase alias of :func:`tag_governance_proposal_impacts`."""
    return tag_governance_proposal_impacts(proposals)
