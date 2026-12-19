"""Seed records for the capability map (stdlib only).

Two kinds of seed data live here:

* the canonical 8-layer AI capability stack, ordered bottom (compute) to top
  (distribution), and
* public-safe initial ecosystem templates that place known projects on that stack.

Templates are starting points for maintainers, not verified profiles. They may only
carry public facts: a name, an optional subnet netuid, the layers the project targets,
a one-line summary and public ``https://`` reference URLs. Private telemetry (node
addresses, keys, usage metrics) and internal economics (revenue, emissions splits,
pricing) are out of scope; ``validate_seed_records`` rejects records that mention them.
All lookups and the exported payload are deterministic.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlsplit

NETUID_MAX = 65535  # netuids are u16 on-chain
TEMPLATE_STATUS = "template"

# Terms that indicate private telemetry or internal economics; matched as whole words
# (case-insensitive) in every free-text field of a seed record.
FORBIDDEN_TERMS = (
    "api key",
    "apikey",
    "coldkey",
    "emission share",
    "hotkey",
    "internal",
    "margin",
    "password",
    "pricing",
    "private",
    "profit",
    "revenue",
    "secret",
    "telemetry",
    "token balance",
    "wallet",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(re.escape(term) for term in FORBIDDEN_TERMS) + r")\b")
_ID_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_PRIVATE_HOST_SUFFIXES = (".local", ".internal", ".lan", ".localhost", ".corp", ".home.arpa")


@dataclass(frozen=True)
class CapabilityLayer:
    """One layer of the AI capability stack; ``rank`` 1 is the bottom of the stack."""

    id: str
    rank: int
    name: str
    description: str


@dataclass(frozen=True)
class EcosystemTemplate:
    """A public-safe initial template placing one project on the capability stack."""

    slug: str
    name: str
    netuid: int | None
    layers: tuple[str, ...]
    summary: str
    public_urls: tuple[str, ...] = ()
    status: str = TEMPLATE_STATUS

    @property
    def is_subnet(self) -> bool:
        return self.netuid is not None


CAPABILITY_LAYERS: tuple[CapabilityLayer, ...] = (
    CapabilityLayer("compute", 1, "Compute", "GPU and CPU capacity that every other layer runs on."),
    CapabilityLayer("storage", 2, "Storage", "Durable storage for datasets, checkpoints and artifacts."),
    CapabilityLayer("data", 3, "Data", "Collection, labelling and curation of training and evaluation data."),
    CapabilityLayer("training", 4, "Training", "Pre-training, fine-tuning and evaluation of models."),
    CapabilityLayer("inference", 5, "Inference", "Serving model outputs on demand."),
    CapabilityLayer("agents", 6, "Agents", "Orchestration of models and tools into autonomous workflows."),
    CapabilityLayer("applications", 7, "Applications", "End-user products built on the lower layers."),
    CapabilityLayer("distribution", 8, "Distribution", "Interfaces and channels that put applications in front of users."),
)


def _taostats(netuid: int) -> str:
    return f"https://taostats.io/subnets/{netuid}"


ECOSYSTEM_TEMPLATES: tuple[EcosystemTemplate, ...] = (
    EcosystemTemplate(
        slug="ormas",
        name="Ormas",
        netuid=76,
        layers=("agents",),
        summary="Coding-agent job marketplace subnet.",
        public_urls=(_taostats(76),),
    ),
    EcosystemTemplate(
        slug="engy",
        name="Engy",
        netuid=53,
        layers=("applications",),
        summary="Bittensor subnet listed on the public subnet explorer.",
        public_urls=(_taostats(53),),
    ),
    EcosystemTemplate(
        slug="saygm",
        name="SayGM",
        netuid=28,
        layers=("applications",),
        summary="Bittensor subnet listed on the public subnet explorer.",
        public_urls=(_taostats(28),),
    ),
    EcosystemTemplate(
        slug="bitts",
        name="Bitts",
        netuid=114,
        layers=("applications",),
        summary="Bittensor subnet listed on the public subnet explorer.",
        public_urls=(_taostats(114),),
    ),
    EcosystemTemplate(
        slug="hippius",
        name="Hippius",
        netuid=None,
        layers=("storage",),
        summary="Decentralised storage network.",
        public_urls=("https://hippius.com",),
    ),
    EcosystemTemplate(
        slug="asklinus",
        name="AskLinus",
        netuid=None,
        layers=("applications", "distribution"),
        summary="Question-answering assistant; public references pending.",
    ),
)


def layer_by_id(layer_id: str) -> CapabilityLayer:
    """Return the canonical layer with ``layer_id``; raise ``KeyError`` if unknown."""
    for layer in CAPABILITY_LAYERS:
        if layer.id == layer_id:
            return layer
    raise KeyError(f"unknown capability layer: {layer_id!r}")


def template_by_slug(slug: str) -> EcosystemTemplate:
    """Return the ecosystem template with ``slug``; raise ``KeyError`` if unknown."""
    for template in ECOSYSTEM_TEMPLATES:
        if template.slug == slug:
            return template
    raise KeyError(f"unknown ecosystem template: {slug!r}")


def templates_for_layer(layer_id: str) -> list[EcosystemTemplate]:
    """Templates targeting ``layer_id``, ordered by slug."""
    layer_by_id(layer_id)
    return sorted((t for t in ECOSYSTEM_TEMPLATES if layer_id in t.layers), key=lambda t: t.slug)


def public_url_problem(url: str) -> str | None:
    """Explain why ``url`` is not a public-safe reference, or return ``None`` if it is.

    The URL itself is never echoed so a leaked credential cannot propagate into messages.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme != "https":
        return "must use https"
    if parts.username is not None or parts.password is not None:
        return "must not embed credentials"
    if parts.query or parts.fragment:
        return "must not carry a query string or fragment"
    if port is not None:
        return "must not specify a port"
    host = (parts.hostname or "").rstrip(".")
    if not host:
        return "must name a host"
    if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
        return "must not point at a private host"
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return "must use a public hostname, not an IP address"
    if "." not in host:
        return "must use a fully qualified public hostname"
    return None


def _forbidden_terms(text: str) -> list[str]:
    return sorted(set(_FORBIDDEN_RE.findall(text.lower())))


def _validate_layers(layers: tuple[CapabilityLayer, ...]) -> list[str]:
    errors = []
    if len(layers) != 8:
        errors.append(f"capability stack must have 8 layers, found {len(layers)}")
    ranks = [layer.rank for layer in layers]
    if ranks != list(range(1, len(layers) + 1)):
        errors.append("capability layers must be ordered by rank starting at 1 without gaps")
    ids = [layer.id for layer in layers]
    for layer_id in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"duplicate capability layer id {layer_id!r}")
    for layer in layers:
        if not _ID_RE.match(layer.id):
            errors.append(f"layer {layer.id!r}: id must be lowercase kebab-case")
        for term in _forbidden_terms(f"{layer.name} {layer.description}"):
            errors.append(f"layer {layer.id!r}: mentions non-public term {term!r}")
    return errors


def _validate_template(template: EcosystemTemplate, layer_ids: frozenset[str]) -> list[str]:
    where = f"template {template.slug!r}"
    errors = []
    if not _ID_RE.match(template.slug):
        errors.append(f"{where}: slug must be lowercase kebab-case")
    if not template.name.strip():
        errors.append(f"{where}: name must not be empty")
    if template.netuid is not None and (
        isinstance(template.netuid, bool)
        or not isinstance(template.netuid, int)
        or not 0 <= template.netuid <= NETUID_MAX
    ):
        errors.append(f"{where}: netuid must be an integer in 0..{NETUID_MAX}")
    if template.status != TEMPLATE_STATUS:
        errors.append(f"{where}: status must be {TEMPLATE_STATUS!r}")
    if not template.layers:
        errors.append(f"{where}: must target at least one layer")
    if len(set(template.layers)) != len(template.layers):
        errors.append(f"{where}: layers must not repeat")
    for layer_id in template.layers:
        if layer_id not in layer_ids:
            errors.append(f"{where}: unknown layer {layer_id!r}")
    for index, url in enumerate(template.public_urls):
        problem = public_url_problem(url)
        if problem:
            errors.append(f"{where}: public_urls[{index}] {problem}")
    for term in _forbidden_terms(f"{template.name} {template.summary}"):
        errors.append(f"{where}: mentions non-public term {term!r}")
    return errors


def validate_seed_records(
    layers: Iterable[CapabilityLayer] = CAPABILITY_LAYERS,
    templates: Iterable[EcosystemTemplate] = ECOSYSTEM_TEMPLATES,
) -> list[str]:
    """Collect every problem with the given seed records; an empty list means valid."""
    layers = tuple(layers)
    templates = tuple(templates)
    errors = _validate_layers(layers)
    layer_ids = frozenset(layer.id for layer in layers)
    slugs = [template.slug for template in templates]
    for slug in sorted({s for s in slugs if slugs.count(s) > 1}):
        errors.append(f"duplicate template slug {slug!r}")
    netuids = [t.netuid for t in templates if t.netuid is not None]
    for netuid in sorted({n for n in netuids if netuids.count(n) > 1}):
        errors.append(f"duplicate template netuid {netuid}")
    for template in templates:
        errors.extend(_validate_template(template, layer_ids))
    return errors


def seed_payload() -> dict[str, Any]:
    """JSON-serialisable snapshot of all seed records with templates ordered by slug."""
    return {
        "layers": [
            {"id": layer.id, "rank": layer.rank, "name": layer.name, "description": layer.description}
            for layer in CAPABILITY_LAYERS
        ],
        "templates": [
            {
                "slug": template.slug,
                "name": template.name,
                "netuid": template.netuid,
                "layers": sorted(template.layers, key=lambda layer_id: layer_by_id(layer_id).rank),
                "summary": template.summary,
                "public_urls": list(template.public_urls),
                "status": template.status,
            }
            for template in sorted(ECOSYSTEM_TEMPLATES, key=lambda t: t.slug)
        ],
    }
