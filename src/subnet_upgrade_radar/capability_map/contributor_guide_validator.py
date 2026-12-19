"""Validate community PR payloads proposing Capability Map entries (stdlib only).

A contributor PR payload proposes one new or updated entry::

    {
        "action": "add",
        "netuid": 18,
        "name": "Cortex",
        "layer": "inference",
        "capability": "text-generation",
        "summary": "Serves completions through the standard synapse.",
        "evidence": {
            "tier": "documented",
            "sources": ["https://docs.example.org/cortex"],
        },
        "notes": "optional free text",
    }

:func:`validate_capability_pr` applies the contributor guide rules:

- ``schema``: required keys present, value types correct, no unknown keys,
  ``action`` is ``add`` or ``update`` and ``layer`` is a canonical stack layer.
- ``netuid``: an integer in ``NETUID_MIN..NETUID_MAX`` (root netuid 0 hosts no
  capabilities).
- ``sources``: every source is a public ``https://`` link (see
  :func:`public_url_problem`) and no link is repeated.
- ``evidence_tier``: the tier is known and verifiable (``unverified`` is not
  accepted from contributors), and the tier carries enough sources; third-party
  ``reported`` evidence needs links on at least two distinct hosts.
- ``promotional``: free-text fields carry no marketing or financial claims.
- ``personal_name``: free-text fields name no individuals (handles, e-mail
  addresses, honorifics or "by First Last" attributions).

Issues are grouped in :data:`CHECKS` order and use a fixed field order within a
check, so results are deterministic. Messages never echo personal data back.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from .github_pr_bot_comment import EVIDENCE_TIERS, find_promotional_phrases
from .seed_records import CAPABILITY_LAYERS, NETUID_MAX, public_url_problem

NETUID_MIN = 1

ACTIONS = ("add", "update")
REQUIRED_KEYS = ("action", "netuid", "name", "layer", "capability", "summary", "evidence")
OPTIONAL_KEYS = ("notes",)
TEXT_FIELDS = ("name", "capability", "summary", "notes")
EVIDENCE_KEYS = ("tier", "sources")

ACCEPTED_TIERS = tuple(tier for tier in EVIDENCE_TIERS if tier != "unverified")
# Minimum number of sources and of distinct source hosts per accepted tier.
TIER_SOURCE_RULES = {
    "observed": (1, 1),
    "documented": (1, 1),
    "reported": (2, 2),
}

CHECKS = ("schema", "netuid", "sources", "evidence_tier", "promotional", "personal_name")

_LAYER_IDS = tuple(layer.id for layer in CAPABILITY_LAYERS)

# Words that mark a capitalised phrase as an organisation rather than a person.
_ORG_WORDS = frozenset(
    {"Foundation", "Labs", "Lab", "Team", "Inc", "Ltd", "Network", "Protocol", "Project", "Subnet", "Group", "Dao"}
)
_PERSONAL_PATTERNS = (
    ("handle", re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{2,}")),
    ("e-mail address", re.compile(r"[\w.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+")),
    ("honorific", re.compile(r"\b(?:Mr|Mrs|Ms|Mx|Dr|Prof)\.?\s+[A-Z][a-z]+")),
)
_ATTRIBUTION_RE = re.compile(r"\bby\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)")


@dataclass(frozen=True)
class CapabilityPrIssue:
    """One rule violation in a contributor payload."""

    check: str
    field: str
    message: str


@dataclass(frozen=True)
class CapabilityPrValidation:
    """Outcome of validating one contributor payload."""

    issues: tuple[CapabilityPrIssue, ...]

    @property
    def valid(self) -> bool:
        return not self.issues

    def issues_for(self, check: str) -> tuple[CapabilityPrIssue, ...]:
        return tuple(issue for issue in self.issues if issue.check == check)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _schema_errors(entry: Mapping[str, object]) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    for key in REQUIRED_KEYS:
        if key not in entry:
            errors.append((key, "required key is missing"))
    for key in sorted(str(k) for k in entry if k not in REQUIRED_KEYS + OPTIONAL_KEYS):
        errors.append((key, "unknown key"))
    if "action" in entry and entry["action"] not in ACTIONS:
        errors.append(("action", f"must be one of: {', '.join(ACTIONS)}"))
    if "layer" in entry and entry["layer"] not in _LAYER_IDS:
        errors.append(("layer", f"must be one of: {', '.join(_LAYER_IDS)}"))
    for key in ("name", "capability", "summary"):
        if key in entry and not _is_text(entry[key]):
            errors.append((key, "must be a non-empty string"))
    if "notes" in entry and not isinstance(entry["notes"], str):
        errors.append(("notes", "must be a string"))
    if "evidence" in entry:
        evidence = entry["evidence"]
        if not isinstance(evidence, Mapping):
            errors.append(("evidence", "must be an object"))
        else:
            for key in sorted(str(k) for k in evidence if k not in EVIDENCE_KEYS):
                errors.append((f"evidence.{key}", "unknown key"))
            if not isinstance(evidence.get("tier"), str):
                errors.append(("evidence.tier", "must be a string"))
            sources = evidence.get("sources")
            if not isinstance(sources, list) or not sources:
                errors.append(("evidence.sources", "must be a non-empty list"))
            elif not all(isinstance(source, str) for source in sources):
                errors.append(("evidence.sources", "every source must be a string"))
    return errors


def _netuid_errors(entry: Mapping[str, object]) -> list[tuple[str, str]]:
    if "netuid" not in entry:
        return []
    netuid = entry["netuid"]
    if not _is_int(netuid) or not NETUID_MIN <= netuid <= NETUID_MAX:
        return [("netuid", f"must be an integer in {NETUID_MIN}..{NETUID_MAX}")]
    return []


def _evidence_sources(entry: Mapping[str, object]) -> list[str]:
    evidence = entry.get("evidence")
    sources = evidence.get("sources") if isinstance(evidence, Mapping) else None
    if not isinstance(sources, list):
        return []
    return [source for source in sources if isinstance(source, str)]


def _source_errors(sources: list[str]) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, source in enumerate(sources):
        field = f"evidence.sources[{index}]"
        problem = public_url_problem(source)
        if problem:
            errors.append((field, problem))
        elif source in seen:
            errors.append((field, "duplicates an earlier source"))
        seen.add(source)
    return errors


def _tier_errors(entry: Mapping[str, object], sources: list[str]) -> list[tuple[str, str]]:
    evidence = entry.get("evidence")
    tier = evidence.get("tier") if isinstance(evidence, Mapping) else None
    if not isinstance(tier, str):
        return []  # reported by the schema check
    if tier not in ACCEPTED_TIERS:
        return [("evidence.tier", f"must be one of: {', '.join(ACCEPTED_TIERS)}")]
    verifiable = {s for s in sources if public_url_problem(s) is None}
    hosts = {urlsplit(s).hostname.rstrip(".").lower() for s in verifiable}
    min_sources, min_hosts = TIER_SOURCE_RULES[tier]
    errors: list[tuple[str, str]] = []
    if len(verifiable) < min_sources:
        errors.append(("evidence.sources", f"tier '{tier}' needs at least {min_sources} verifiable source(s)"))
    if len(hosts) < min_hosts:
        errors.append(("evidence.sources", f"tier '{tier}' needs sources on at least {min_hosts} distinct hosts"))
    return errors


def _text_fields(entry: Mapping[str, object]) -> list[tuple[str, str]]:
    return [(key, entry[key]) for key in TEXT_FIELDS if isinstance(entry.get(key), str)]


def _promotional_errors(entry: Mapping[str, object]) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    for key, text in _text_fields(entry):
        phrases = list(dict.fromkeys(find_promotional_phrases(text)))
        if phrases:
            errors.append((key, "promotional wording: " + ", ".join(f"'{p}'" for p in phrases)))
    return errors


def find_personal_references(text: str) -> list[str]:
    """Return the kinds of personal reference found in ``text``, in a fixed order."""
    kinds = [kind for kind, pattern in _PERSONAL_PATTERNS if pattern.search(text)]
    if any(_ORG_WORDS.isdisjoint(match.split()) for match in _ATTRIBUTION_RE.findall(text)):
        kinds.append("attributed personal name")
    return kinds


def _personal_name_errors(entry: Mapping[str, object]) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    for key, text in _text_fields(entry):
        for kind in find_personal_references(text):
            errors.append((key, f"must not name individuals: contains a {kind}"))
    return errors


def validate_capability_pr(entry: object) -> CapabilityPrValidation:
    """Validate one contributor payload against the Capability Map contributor guide."""
    if not isinstance(entry, Mapping):
        message = f"entry must be an object, got {type(entry).__name__}"
        return CapabilityPrValidation((CapabilityPrIssue("schema", "", message),))
    sources = _evidence_sources(entry)
    issues: list[CapabilityPrIssue] = []
    for check, errors in (
        ("schema", _schema_errors(entry)),
        ("netuid", _netuid_errors(entry)),
        ("sources", _source_errors(sources)),
        ("evidence_tier", _tier_errors(entry, sources)),
        ("promotional", _promotional_errors(entry)),
        ("personal_name", _personal_name_errors(entry)),
    ):
        issues.extend(CapabilityPrIssue(check, field, message) for field, message in errors)
    return CapabilityPrValidation(tuple(issues))
