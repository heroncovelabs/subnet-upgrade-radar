"""Deterministic static badge metadata for a subnet capability summary (stdlib only).

A *capability summary* describes where one Bittensor subnet sits on the
capability stack: its netuid, an optional display name, the capability ids it
offers and the structural gaps that remain open. From that summary,
:func:`generate_badge_metadata` produces a :class:`BadgeMetadata` record: the
static text of a status badge that needs no network, build step or clock at
render time.

The mapping from summary to badge is pure and mechanical:

  - ``label``    -- ``"<name> capabilities"`` when the summary carries a
    non-blank name (for example ``"Ormas capabilities"``), otherwise the
    neutral ``"Subnet capabilities"``;
  - ``message``  -- ``"<n>/<total> ready"`` where ``n`` is the number of
    offered capability layers with no open gap (clamped to ``0..total``) and
    ``total`` is :data:`CAPABILITY_COUNT`, the size of the canonical 8-layer
    stack. When no gap is recorded the message reads ``"<n> capabilities"``;
  - ``color``    -- :data:`COLOR_READY` (``"green"``) when every layer is
    ready, :data:`COLOR_PARTIAL` (``"yellow"``) when at least one is, and
    :data:`COLOR_EMPTY` (``"lightgrey"``) otherwise;
  - ``alt``      -- ``"<label>: <message>"``, the textual replacement for the
    badge image;
  - ``name``     -- a URL-safe identifier: the lower-cased slug of the name
    (runs of characters outside ``a-z0-9`` collapse to one hyphen, capped so
    the ``capabilities`` part always fits within :data:`MAX_NAME_LENGTH`),
    then ``"-capabilities"``, then ``"-<netuid>"`` when a netuid is given:
    ``"ormas-capabilities-76"``, ``"subnet-capabilities"``. The name part
    falls back to the slug of ``"Subnet"`` when the name has no ASCII
    alphanumerics.

Everything is deterministic:

* only the standard library is used;
* the clock, environment and filesystem are never read;
* capability ids and gaps are flattened to single-line text, lower-cased,
  de-duplicated and sorted, so the output never depends on input ordering;
* equal summaries always produce equal badges, and :func:`to_json` serialises
  with sorted keys and a trailing newline, so the same input always yields
  byte-identical text.

The summary may be a :class:`CapabilitySummary`, a mapping with keys
``netuid``/``name``/``capabilities``/``gaps`` (``subnet_id`` and ``subnet``
are accepted as aliases of ``netuid``, and ``netuid`` may be ``None``), or an
object carrying the same attributes; unknown keys raise ``ValueError`` so a
typo is never silently ignored. ``types.SimpleNamespace`` is a convenient
attribute carrier.

Malformed input raises ``ValueError``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALT_SEPARATOR",
    "CAPABILITIES_WORD",
    "CAPABILITY_COUNT",
    "CAPABILITY_ORDER",
    "COLOR_EMPTY",
    "COLOR_PARTIAL",
    "COLOR_READY",
    "DEFAULT_LABEL_NAME",
    "DEFAULT_NAME",
    "MAX_NAME_LENGTH",
    "MAX_NETUID",
    "BadgeMetadata",
    "CapabilitySummary",
    "badge_alt_text",
    "badge_color",
    "badge_label",
    "badge_message",
    "badge_name",
    "generateBadgeMetadata",
    "generate_badge_metadata",
    "slugify",
    "to_json",
]

#: Canonical capability stack, bottom to top; :data:`CAPABILITY_COUNT` is its size.
CAPABILITY_ORDER: tuple[str, ...] = (
    "compute",
    "storage",
    "data",
    "training",
    "inference",
    "agents",
    "applications",
    "distribution",
)
CAPABILITY_COUNT = len(CAPABILITY_ORDER)
#: Word appended to the label name, e.g. ``"Ormas capabilities"``.
CAPABILITIES_WORD = "capabilities"

#: Badge colour when every stack layer is ready, when some are, and when none are.
COLOR_READY = "green"
COLOR_PARTIAL = "yellow"
COLOR_EMPTY = "lightgrey"

#: Label name used when the summary has no display name.
DEFAULT_LABEL_NAME = "Subnet"
#: Badge name used when nothing URL-safe can be derived from the label.
DEFAULT_NAME = "subnet-capabilities"
#: Separator between label and message in the alt text.
ALT_SEPARATOR = ": "

MAX_NETUID = 65535  # netuids are u16 on-chain
MAX_NAME_LENGTH = 40

# Any run of whitespace, including newlines, tabs and Unicode spaces.
_WHITESPACE = re.compile(r"\s+")
# C0, DEL and C1 control characters.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Any run of characters that are not ASCII letters or digits.
_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")
# URL-safe badge name: lower-case alphanumerics in hyphen-separated groups.
_URL_SAFE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

_SUMMARY_FIELDS = ("netuid", "name", "capabilities", "gaps")
# Accepted mapping aliases for the optional netuid field.
_NETUID_ALIASES = ("netuid", "subnet_id", "subnet")
_SUMMARY_KEYS = frozenset(_SUMMARY_FIELDS) | frozenset(_NETUID_ALIASES)
_BADGE_FIELDS = ("label", "message", "color", "alt", "name")


def _flatten(value: object) -> str:
    """Return ``value`` as single-line text: controls become spaces, whitespace collapses."""
    return _WHITESPACE.sub(" ", _CONTROL.sub(" ", str(value))).strip()


def slugify(text: object) -> str:
    """Return ``text`` as a lower-case ``[a-z0-9-]`` slug, or ``""`` when nothing remains.

    Characters outside ASCII letters and digits collapse to a single hyphen and
    leading/trailing hyphens are dropped, so the result is URL-safe and empty
    only when the input has no ASCII alphanumerics. The slug is capped at
    :data:`MAX_NAME_LENGTH` characters (stopping at a hyphen when possible).
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    slug = _SLUG_UNSAFE.sub("-", text.lower()).strip("-")
    if len(slug) > MAX_NAME_LENGTH:
        slug = slug[:MAX_NAME_LENGTH]
        trimmed = slug.rstrip("-")
        if trimmed:
            slug = trimmed
    return slug


def _require_netuid(netuid: object) -> int:
    if isinstance(netuid, bool) or not isinstance(netuid, int):
        raise ValueError(f"netuid must be an integer, got {type(netuid).__name__}")
    if not 0 <= netuid <= MAX_NETUID:
        raise ValueError(f"netuid must be in 0..{MAX_NETUID}")
    return netuid


def _optional_netuid(value: object) -> int | None:
    if value is None:
        return None
    return _require_netuid(value)


def _name(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"name must be a string, got {type(value).__name__}")
    return _flatten(value)


def _labels(values: object, what: str) -> tuple[str, ...]:
    """Return ``values`` as a sorted tuple of distinct lower-case single-line labels.

    Every item must be a non-blank string; the result is order-independent.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{what}s must be an iterable of strings")
    cleaned: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"each {what} must be a non-empty string")
        cleaned.add(_flatten(value).lower())
    return tuple(sorted(cleaned))


def _missing_name_message() -> str:
    return "capability summary is missing the required field 'name' (use '' for an unnamed subnet)"


@dataclass(frozen=True)
class CapabilitySummary:
    """One subnet's capability position: the input of :func:`generate_badge_metadata`.

    Attributes:
        netuid: Subnet id in ``0..MAX_NETUID``, or ``None`` for a netuid-less badge name.
        name: Display name of the subnet; blank is allowed (the badge label then
            falls back to :data:`DEFAULT_LABEL_NAME`).
        capabilities: Capability ids the subnet offers, normalised to a sorted tuple
            of lower-case single-line strings without blanks.
        gaps: Structural gaps still open, normalised like ``capabilities``.
    """

    netuid: int | None
    name: str
    capabilities: tuple[str, ...] = ()
    gaps: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        object.__setattr__(self, "netuid", _optional_netuid(self.netuid))
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(self, "capabilities", _labels(self.capabilities, "capability"))
        object.__setattr__(self, "gaps", _labels(self.gaps, "gap"))

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "CapabilitySummary":
        """Build a summary from a mapping of summary fields.

        ``name`` is required (it may be ``""``), ``netuid`` is optional and may
        be ``None``, ``capabilities`` and ``gaps`` default to empty. ``subnet_id``
        and ``subnet`` are accepted as aliases of ``netuid`` when ``netuid`` is
        absent. Unknown keys raise ``ValueError``.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"capability summary must be a mapping, got {type(data).__name__}")
        unknown = sorted(set(map(str, data)) - _SUMMARY_KEYS)
        if unknown:
            raise ValueError(f"unknown capability summary field(s): {', '.join(unknown)}")
        if "name" not in data:
            raise ValueError(_missing_name_message())
        if "netuid" in data:
            netuid: object = data["netuid"]
        else:
            netuid = next(
                (data[alias] for alias in _NETUID_ALIASES[1:] if alias in data), None
            )
        return cls(
            netuid=netuid,  # type: ignore[arg-type]
            name=data["name"],  # type: ignore[arg-type]
            capabilities=data.get("capabilities", ()),  # type: ignore[arg-type]
            gaps=data.get("gaps", ()),  # type: ignore[arg-type]
        )

    @property
    def subnet_id(self) -> int | None:
        """Alias of ``netuid``."""
        return self.netuid

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping with keys sorted by name."""
        return {
            "capabilities": list(self.capabilities),
            "gaps": list(self.gaps),
            "name": self.name,
            "netuid": self.netuid,
        }


@dataclass(frozen=True)
class BadgeMetadata:
    """Static, URL-safe badge metadata for a capability summary.

    ``label`` and ``message`` are the two halves of a shields.io style badge,
    ``color`` is its named colour, ``alt`` is the textual replacement (the
    image ``alt`` text or ``aria-label``) and ``name`` is a URL-safe identifier
    such as ``"ormas-capabilities-76"``. Instances validate on creation.
    """

    label: str
    message: str
    color: str
    alt: str
    name: str

    def __post_init__(self) -> None:
        for field_name in _BADGE_FIELDS:
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise ValueError(f"{field_name} must be a string")
            if not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            if not value.isprintable():
                raise ValueError(f"{field_name} must be single-line printable text")
        if not _URL_SAFE.fullmatch(self.name):
            raise ValueError(
                "name must be URL-safe: lower-case ASCII letters, digits and hyphens"
            )

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serialisable mapping with keys sorted by name."""
        return {field_name: getattr(self, field_name) for field_name in sorted(_BADGE_FIELDS)}

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "BadgeMetadata":
        """Build a badge from a mapping with exactly the keys ``label``, ``message``, ``color``, ``alt`` and ``name``."""
        if not isinstance(data, Mapping):
            raise ValueError(f"badge metadata must be a mapping, got {type(data).__name__}")
        keys = set(map(str, data))
        unknown = sorted(keys - set(_BADGE_FIELDS))
        if unknown:
            raise ValueError(f"unknown badge metadata field(s): {', '.join(unknown)}")
        missing = [field_name for field_name in _BADGE_FIELDS if field_name not in keys]
        if missing:
            raise ValueError(f"badge metadata is missing required field(s): {', '.join(missing)}")
        return cls(**{field_name: data[field_name] for field_name in _BADGE_FIELDS})  # type: ignore[arg-type]


def _coerce_summary(summary: object) -> CapabilitySummary:
    """Return ``summary`` as a :class:`CapabilitySummary`; raise ``ValueError`` otherwise."""
    if isinstance(summary, CapabilitySummary):
        return summary
    if isinstance(summary, Mapping):
        return CapabilitySummary.from_mapping(summary)
    if hasattr(summary, "__dict__"):
        fields = dict(vars(summary))
        unknown = sorted(set(fields) - _SUMMARY_KEYS)
        if unknown:
            raise ValueError(f"unknown capability summary field(s): {', '.join(unknown)}")
        if "name" not in fields:
            raise ValueError(_missing_name_message())
        return CapabilitySummary.from_mapping(fields)
    raise ValueError(
        "summary must be a CapabilitySummary, a mapping, or an object with "
        "netuid/name/capabilities/gaps attributes"
    )


def _ready_layers(summary: CapabilitySummary) -> int:
    """Number of offered capability layers with no open gap, clamped to the stack size."""
    offered = set(summary.capabilities)
    blocked = offered & set(summary.gaps)
    ready = len(offered - blocked)
    return max(0, min(ready, CAPABILITY_COUNT))


def badge_label(summary: CapabilitySummary | Mapping[str, object] | object) -> str:
    """Return the badge label: ``"<name> capabilities"``, or ``"Subnet capabilities"``."""
    resolved = _coerce_summary(summary)
    return f"{resolved.name or DEFAULT_LABEL_NAME} {CAPABILITIES_WORD}"


def badge_message(summary: CapabilitySummary | Mapping[str, object] | object) -> str:
    """Return the badge message: ready layer count against the stack size.

    ``"<n>/<total> ready"`` when any gap is recorded, else ``"<n> capabilities"``.
    """
    resolved = _coerce_summary(summary)
    ready = _ready_layers(resolved)
    if resolved.gaps:
        return f"{ready}/{CAPABILITY_COUNT} ready"
    return f"{ready} {CAPABILITIES_WORD}"


def badge_color(summary: CapabilitySummary | Mapping[str, object] | object) -> str:
    """Return the badge colour for the summary's ready layer count."""
    ready = _ready_layers(_coerce_summary(summary))
    if ready <= 0:
        return COLOR_EMPTY
    if ready >= CAPABILITY_COUNT:
        return COLOR_READY
    return COLOR_PARTIAL


def badge_alt_text(label: str, message: str) -> str:
    """Return the alt text ``"<label>: <message>"`` for a badge."""
    if not isinstance(label, str) or not isinstance(message, str):
        raise ValueError("label and message must be strings")
    return f"{label}{ALT_SEPARATOR}{message}"


def _name_for(summary: CapabilitySummary) -> str:
    """Return the URL-safe badge name for an already-normalised summary."""
    base = slugify(summary.name) if summary.name else ""
    if not base:
        base = slugify(DEFAULT_LABEL_NAME) or DEFAULT_NAME
    budget = MAX_NAME_LENGTH - len(f"-{CAPABILITIES_WORD}")
    base = base[:budget].rstrip("-") or DEFAULT_NAME
    slug = f"{base}-{CAPABILITIES_WORD}"
    if summary.netuid is not None:
        slug = f"{slug}-{summary.netuid}"
    return slug


def badge_name(summary: CapabilitySummary | Mapping[str, object] | object) -> str:
    """Return the URL-safe badge name, e.g. ``"ormas-capabilities-76"``.

    The name is ``"<slug of name>-capabilities"`` plus ``"-<netuid>"`` when a
    netuid is given; it is capped at :data:`MAX_NAME_LENGTH` characters before
    the netuid suffix. When the name has no ASCII alphanumerics the slug of
    :data:`DEFAULT_LABEL_NAME` (``"subnet"``) stands in for it.
    """
    return _name_for(_coerce_summary(summary))


def generate_badge_metadata(
    summary: CapabilitySummary | Mapping[str, object] | object,
) -> BadgeMetadata:
    """Build the deterministic :class:`BadgeMetadata` for a subnet capability summary.

    ``summary`` may be a :class:`CapabilitySummary`, a mapping with the keys
    ``netuid``/``name``/``capabilities``/``gaps`` (``netuid`` optional, aliases
    ``subnet_id`` and ``subnet`` accepted), or an object with the same
    attributes. Raises ``ValueError`` for malformed input.
    """
    resolved = _coerce_summary(summary)
    label = badge_label(resolved)
    message = badge_message(resolved)
    return BadgeMetadata(
        label=label,
        message=message,
        color=badge_color(resolved),
        alt=badge_alt_text(label, message),
        name=_name_for(resolved),
    )


def generateBadgeMetadata(
    summary: CapabilitySummary | Mapping[str, object] | object,
) -> BadgeMetadata:
    """CamelCase alias of :func:`generate_badge_metadata`."""
    return generate_badge_metadata(summary)


def to_json(badge: BadgeMetadata | Mapping[str, Any]) -> str:
    """Serialize ``badge`` as stable, sorted-key, newline-terminated JSON text.

    A :class:`BadgeMetadata` yields the keys ``alt``, ``color``, ``label``,
    ``message`` and ``name`` in sorted order. A mapping is serialised as
    given, with its keys sorted and objects inside it sorted as well, so the
    same input always yields byte-identical text.
    """
    if isinstance(badge, BadgeMetadata):
        payload: Any = badge.to_dict()
    elif isinstance(badge, Mapping):
        payload = dict(badge)
    else:
        raise ValueError("badge must be a BadgeMetadata or a mapping")
    try:
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    except (TypeError, ValueError) as error:
        raise ValueError(f"badge is not JSON-serialisable: {error}") from error
