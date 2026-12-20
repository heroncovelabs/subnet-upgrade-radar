"""Normalise free-form subnet capability tags into a canonical taxonomy (stdlib only).

Subnet operators describe what their subnet does with loosely written tags such
as ``"LLM Inference"``, ``"text_gen"`` or ``" Data-Scraping "``. This module
maps them onto a small, fixed taxonomy so tags from different sources can be
compared directly.

:func:`normalize_capability_tags` (exported as :func:`normalizeCapabilityTags`)
turns each tag into a slug -- lower-cased, with every run of characters other
than ``a-z`` and ``0-9`` collapsed into a single ``-`` -- and then resolves the
slug through :data:`CAPABILITY_ALIASES`. It returns a
:class:`CapabilityTagNormalization` containing:

* ``tags`` -- the canonical capabilities found, de-duplicated and sorted;
* ``unrecognized`` -- slugs that match no canonical capability or alias,
  de-duplicated and sorted;
* ``aliases`` -- ``(slug, canonical)`` pairs for every slug that was rewritten
  to a different canonical name, sorted.

Blank tags (empty or only separators) are ignored. The result depends only on
the multiset of input tags, never on their order, so re-runs are identical.
Non-string tags or a non-iterable argument raise ``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CANONICAL_CAPABILITIES",
    "CAPABILITY_ALIASES",
    "CapabilityTagNormalization",
    "normalizeCapabilityTags",
    "normalize_capability_tags",
    "slugify_tag",
]

#: The canonical capability taxonomy.
CANONICAL_CAPABILITIES: frozenset[str] = frozenset(
    {
        "agents",
        "audio-generation",
        "code-generation",
        "compute",
        "data-scraping",
        "embeddings",
        "image-generation",
        "inference",
        "prediction",
        "speech-to-text",
        "storage",
        "text-generation",
        "text-to-speech",
        "training",
        "translation",
        "video-generation",
    }
)

#: Known spellings of canonical capabilities, keyed by slug.
CAPABILITY_ALIASES: Mapping[str, str] = {
    "agent": "agents",
    "agentic": "agents",
    "ai-agents": "agents",
    "audio": "audio-generation",
    "audio-gen": "audio-generation",
    "music-generation": "audio-generation",
    "code": "code-generation",
    "code-gen": "code-generation",
    "coding": "code-generation",
    "codegen": "code-generation",
    "gpu": "compute",
    "gpu-compute": "compute",
    "data": "data-scraping",
    "scraping": "data-scraping",
    "web-scraping": "data-scraping",
    "embedding": "embeddings",
    "text-embeddings": "embeddings",
    "vector-embeddings": "embeddings",
    "image-gen": "image-generation",
    "text-to-image": "image-generation",
    "txt2img": "image-generation",
    "llm-inference": "inference",
    "model-inference": "inference",
    "serving": "inference",
    "forecasting": "prediction",
    "predictions": "prediction",
    "asr": "speech-to-text",
    "speech-recognition": "speech-to-text",
    "stt": "speech-to-text",
    "transcription": "speech-to-text",
    "decentralized-storage": "storage",
    "llm": "text-generation",
    "text-gen": "text-generation",
    "tts": "text-to-speech",
    "voice-synthesis": "text-to-speech",
    "fine-tuning": "training",
    "finetuning": "training",
    "model-training": "training",
    "pretraining": "training",
    "machine-translation": "translation",
    "text-to-video": "video-generation",
    "video": "video-generation",
    "video-gen": "video-generation",
}

_SEPARATOR_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class CapabilityTagNormalization:
    """Outcome of normalising one collection of free-form capability tags.

    Attributes:
        tags: Canonical capabilities found, de-duplicated and sorted.
        unrecognized: Slugs outside the taxonomy, de-duplicated and sorted.
        aliases: Sorted ``(slug, canonical)`` pairs for rewritten slugs.
    """

    tags: tuple[str, ...] = ()
    unrecognized: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict:
        return {
            "tags": list(self.tags),
            "unrecognized": list(self.unrecognized),
            "aliases": [list(pair) for pair in self.aliases],
        }


def slugify_tag(tag: str) -> str:
    """Return ``tag`` lower-cased with separator runs collapsed to ``-``."""
    if not isinstance(tag, str):
        raise TypeError(f"capability tag must be a string, got {type(tag).__name__}")
    return _SEPARATOR_RE.sub("-", tag.lower()).strip("-")


def normalize_capability_tags(tags: Iterable[str]) -> CapabilityTagNormalization:
    """Map free-form ``tags`` onto the canonical capability taxonomy."""
    if isinstance(tags, (str, bytes, Mapping)) or not isinstance(tags, Iterable):
        raise TypeError("tags must be an iterable of strings")
    canonical: set[str] = set()
    unrecognized: set[str] = set()
    aliases: set[tuple[str, str]] = set()
    for tag in tags:
        slug = slugify_tag(tag)
        if not slug:
            continue
        if slug in CANONICAL_CAPABILITIES:
            canonical.add(slug)
        elif slug in CAPABILITY_ALIASES:
            target = CAPABILITY_ALIASES[slug]
            canonical.add(target)
            aliases.add((slug, target))
        else:
            unrecognized.add(slug)
    return CapabilityTagNormalization(
        tags=tuple(sorted(canonical)),
        unrecognized=tuple(sorted(unrecognized)),
        aliases=tuple(sorted(aliases)),
    )


#: camelCase alias for callers that follow the cross-language API naming.
normalizeCapabilityTags = normalize_capability_tags
