"""Offline validation of community Request-for-Capability (RFC) proposals.

Pure stdlib, no network calls. A proposal is complete only when it names a
downstream consumer, defines a concrete acceptance test and reviews existing
alternatives. Expected shape (other keys are ignored)::

    {
        "downstream_consumer": "acme/miner-dashboard",
        "acceptance_test": {
            "action": "run `subnet-upgrade-radar` against specs 505 and 508",
            "expected": "the removed call is listed as breaking",
        },
        "existing_alternatives": [
            {"name": "btcli", "gap": "does not diff runtime metadata"},
        ],
    }

The checks are structural: they reject missing and placeholder answers, but do
not verify that a consumer exists or that a test or review is accurate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["RfcGap", "validate_rfc_proposal"]

PLACEHOLDERS = frozenset({
    "", "tbd", "tba", "todo", "n a", "na", "none", "nothing", "unknown",
    "later", "pending", "xxx",
})
GENERIC_CONSUMERS = frozenset({
    "anyone", "anybody", "everyone", "everybody", "someone", "somebody",
    "users", "user", "developers", "devs", "community", "operators",
    "miners", "validators", "subnets", "subnet owners",
})
VAGUE_OUTCOMES = frozenset({
    "works", "it works", "it should work", "should work", "works correctly",
    "works as expected", "as expected", "success", "succeeds", "passes",
    "test passes", "tests pass", "no errors",
})
_LEADING_FILLER = frozenset({"a", "an", "the", "all", "any", "our", "some"})


@dataclass(frozen=True)
class RfcGap:
    """A single reason why a proposal is incomplete."""

    code: str  # e.g. "consumer_missing", "acceptance_expected_vague"
    path: str  # dotted path to the offending field, "" for the whole proposal
    message: str


def _normalize(value: Any) -> str:
    """Casefold and drop punctuation; non-strings normalize to ""."""
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"\w+", value.casefold()))


def _is_blank(value: Any) -> bool:
    """True for non-strings, empty strings and placeholders such as "TBD"."""
    return _normalize(value) in PLACEHOLDERS


def _check_consumer(proposal: Mapping[str, Any]) -> list[RfcGap]:
    path = "downstream_consumer"
    consumer = proposal.get(path)
    if _is_blank(consumer):
        return [RfcGap("consumer_missing", path, "A named downstream consumer is required.")]
    words = _normalize(consumer).split()
    while words and words[0] in _LEADING_FILLER:
        words.pop(0)
    if not words or " ".join(words) in GENERIC_CONSUMERS:
        return [RfcGap(
            "consumer_generic", path,
            "Name a specific project, team or person, not a general audience.",
        )]
    return []


def _check_acceptance_test(proposal: Mapping[str, Any]) -> list[RfcGap]:
    path = "acceptance_test"
    test = proposal.get(path)
    if not isinstance(test, Mapping):
        return [RfcGap(
            "acceptance_test_missing", path,
            "An acceptance test with 'action' and 'expected' is required.",
        )]
    gaps: list[RfcGap] = []
    if _is_blank(test.get("action")):
        gaps.append(RfcGap(
            "acceptance_action_missing", f"{path}.action",
            "Describe the command or steps that exercise the capability.",
        ))
    expected = test.get("expected")
    if _is_blank(expected):
        gaps.append(RfcGap(
            "acceptance_expected_missing", f"{path}.expected",
            "Describe the observable result that means the test passed.",
        ))
    elif _normalize(expected) in VAGUE_OUTCOMES:
        gaps.append(RfcGap(
            "acceptance_expected_vague", f"{path}.expected",
            "Replace the generic outcome with a specific observable result.",
        ))
    return gaps


def _check_alternatives(proposal: Mapping[str, Any]) -> list[RfcGap]:
    path = "existing_alternatives"
    alternatives = proposal.get(path)
    if not isinstance(alternatives, (list, tuple)) or not alternatives:
        return [RfcGap(
            "alternatives_missing", path,
            "Review at least one existing alternative (a manual workaround counts).",
        )]
    gaps: list[RfcGap] = []
    for index, entry in enumerate(alternatives):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            gaps.append(RfcGap(
                "alternative_invalid", entry_path,
                "Each alternative must be a mapping with 'name' and 'gap'.",
            ))
            continue
        if _is_blank(entry.get("name")):
            gaps.append(RfcGap(
                "alternative_name_missing", f"{entry_path}.name",
                "Name the alternative that was reviewed.",
            ))
        if _is_blank(entry.get("gap")):
            gaps.append(RfcGap(
                "alternative_gap_missing", f"{entry_path}.gap",
                "Explain why this alternative is not enough.",
            ))
    return gaps


def validate_rfc_proposal(proposal: Mapping[str, Any]) -> list[RfcGap]:
    """Return the gaps in an RFC proposal; an empty list means it is complete.

    Gaps are ordered by section (consumer, acceptance test, alternatives).
    Malformed input is reported as gaps rather than raised.
    """
    if not isinstance(proposal, Mapping):
        return [RfcGap("proposal_invalid", "", "Proposal must be a mapping.")]
    return (
        _check_consumer(proposal)
        + _check_acceptance_test(proposal)
        + _check_alternatives(proposal)
    )
