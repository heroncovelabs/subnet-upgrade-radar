"""Inverted search index for zero-backend static site search (stdlib only).

:func:`build_search_index` turns Capability Map entries into a JSON-serialisable
payload that a static site can ship next to its pages, and :func:`search_index`
ranks entries against a query using only that payload, so the same ranking can
be reproduced in the browser without a server.

An entry is a mapping with the fields:

  - id (str, required, non-blank, unique)
  - name (str, optional)
  - netuid (int, optional): Bittensor subnet ID, 0..65535
  - layer (str, optional): capability stack layer, e.g. ``inference``
  - tier (str, optional): verification tier, e.g. ``observed``
  - tags (list of str, optional): capability tags
  - summary (str, optional)

Every entry becomes a document. Free text is lower-cased and split into
alphanumeric word tokens; each token maps to postings ``[doc, weight]`` where
the weight sums the field weights (:data:`FIELD_WEIGHTS`) of every field the
token appears in. Structured fields are also indexed as qualified terms
(``sn:18``, ``layer:inference``, ``tier:observed``, ``tag:text-generation``) so
queries can filter on them exactly.

Queries are split on whitespace. A chunk of the form ``field:value`` with a
field from :data:`QUERY_FIELDS` is looked up as a qualified term; any other
chunk is tokenised like entry text. Every query term must match (AND). Exact
token matches score twice their weight; a plain token of at least
:data:`MIN_PREFIX_LENGTH` characters also matches indexed tokens it prefixes at
their plain weight. Results are ordered by score descending, then by id.
Documents are sorted by id and all mappings are emitted with sorted keys, so
the payload does not depend on input order and repeated builds are identical.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "FIELD_WEIGHTS",
    "INDEX_VERSION",
    "QUERY_FIELDS",
    "build_search_index",
    "search_index",
]

INDEX_VERSION = 1
NETUID_MAX = 65535  # netuids are u16 on-chain
MIN_PREFIX_LENGTH = 2

FIELD_WEIGHTS: dict[str, int] = {
    "netuid": 8,
    "tags": 4,
    "layer": 3,
    "name": 3,
    "tier": 2,
    "summary": 1,
}

# Query prefix -> qualified index prefix; ``netuid:`` is an alias of ``sn:``.
QUERY_FIELDS: dict[str, str] = {
    "sn": "sn",
    "netuid": "sn",
    "layer": "layer",
    "tier": "tier",
    "tag": "tag",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SUBNET_RE = re.compile(r"^(?:sn)?(\d+)$")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _optional_text(entry: Mapping[str, Any], key: str, position: int) -> str:
    value = entry.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"entries[{position}].{key} must be a string")
    return value.strip()


def _normalise_entry(entry: Any, position: int) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"entries[{position}] must be a mapping")
    entry_id = _optional_text(entry, "id", position)
    if not entry_id:
        raise ValueError(f"entries[{position}] is missing required field 'id'")

    netuid = entry.get("netuid")
    if netuid is not None and (
        isinstance(netuid, bool) or not isinstance(netuid, int) or not 0 <= netuid <= NETUID_MAX
    ):
        raise ValueError(f"entries[{position}].netuid must be an integer in 0..{NETUID_MAX}")

    tags = entry.get("tags") or []
    if isinstance(tags, (str, bytes, Mapping)) or not isinstance(tags, Iterable):
        raise ValueError(f"entries[{position}].tags must be a list of strings")
    clean_tags = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError(f"entries[{position}].tags must be a list of strings")
        if tag.strip():
            clean_tags.add(tag.strip().lower())

    return {
        "id": entry_id,
        "name": _optional_text(entry, "name", position),
        "netuid": netuid,
        "layer": _optional_text(entry, "layer", position).lower(),
        "tier": _optional_text(entry, "tier", position).lower(),
        "tags": sorted(clean_tags),
        "summary": _optional_text(entry, "summary", position),
    }


def _document_terms(doc: Mapping[str, Any]) -> dict[str, int]:
    """Return term -> weight for one normalised document."""
    weights: dict[str, int] = {}

    def add(terms: Iterable[str], weight: int) -> None:
        for term in set(terms):
            weights[term] = weights.get(term, 0) + weight

    if doc["netuid"] is not None:
        netuid = doc["netuid"]
        add([str(netuid), f"sn{netuid}", f"sn:{netuid}"], FIELD_WEIGHTS["netuid"])
    add([token for tag in doc["tags"] for token in _tokens(tag)], FIELD_WEIGHTS["tags"])
    add([f"tag:{tag}" for tag in doc["tags"]], FIELD_WEIGHTS["tags"])
    for field in ("layer", "tier"):
        if doc[field]:
            add(_tokens(doc[field]) + [f"{field}:{doc[field]}"], FIELD_WEIGHTS[field])
    add(_tokens(doc["name"]), FIELD_WEIGHTS["name"])
    add(_tokens(doc["summary"]), FIELD_WEIGHTS["summary"])
    return weights


def build_search_index(entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a deterministic, JSON-serialisable inverted index over ``entries``.

    Raises ``ValueError`` for malformed entries or duplicate ids.
    """
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise ValueError("entries must be an iterable of mappings")
    documents = [_normalise_entry(entry, position) for position, entry in enumerate(entries)]
    documents.sort(key=lambda doc: doc["id"])
    for previous, current in zip(documents, documents[1:]):
        if previous["id"] == current["id"]:
            raise ValueError(f"duplicate entry id {current['id']!r}")

    postings: dict[str, list[list[int]]] = {}
    for doc_number, doc in enumerate(documents):
        for term, weight in _document_terms(doc).items():
            postings.setdefault(term, []).append([doc_number, weight])

    return {
        "version": INDEX_VERSION,
        "field_weights": dict(sorted(FIELD_WEIGHTS.items())),
        "documents": documents,
        "terms": dict(sorted(postings.items())),
    }


def _query_terms(query: str) -> list[tuple[str, bool]]:
    """Return ``(term, qualified)`` pairs for ``query`` in first-seen order."""
    terms: list[tuple[str, bool]] = []
    for chunk in query.lower().split():
        field, sep, value = chunk.partition(":")
        if sep and field in QUERY_FIELDS and value:
            prefix = QUERY_FIELDS[field]
            if prefix == "sn":
                match = _SUBNET_RE.match(value)
                value = str(int(match.group(1))) if match else value
            pair = (f"{prefix}:{value}", True)
            if pair not in terms:
                terms.append(pair)
            continue
        for token in _tokens(chunk):
            if (token, False) not in terms:
                terms.append((token, False))
    return terms


def _term_scores(terms: Mapping[str, Any], term: str, qualified: bool) -> dict[int, int]:
    """Return doc -> best score for one query term."""
    scores: dict[int, int] = {}
    for doc_number, weight in terms.get(term, ()):
        scores[doc_number] = 2 * weight
    if qualified or len(term) < MIN_PREFIX_LENGTH:
        return scores
    for indexed, postings in terms.items():
        if indexed != term and ":" not in indexed and indexed.startswith(term):
            for doc_number, weight in postings:
                scores[doc_number] = max(scores.get(doc_number, 0), weight)
    return scores


def search_index(index: Mapping[str, Any], query: str, *, limit: int = 10) -> list[dict[str, Any]]:
    """Rank documents of ``index`` against ``query``; return at most ``limit`` hits.

    Each hit is a copy of the indexed document with an added ``score``. An empty
    or token-free query returns no hits.
    """
    if not isinstance(index, Mapping) or index.get("version") != INDEX_VERSION:
        raise ValueError(f"index must be a version {INDEX_VERSION} search index payload")
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    documents = index["documents"]
    terms = index["terms"]
    totals: dict[int, int] | None = None
    for term, qualified in _query_terms(query):
        scores = _term_scores(terms, term, qualified)
        if totals is None:
            totals = scores
        else:
            totals = {doc: totals[doc] + score for doc, score in scores.items() if doc in totals}
        if not totals:
            return []
    if not totals:
        return []

    ranked = sorted(totals.items(), key=lambda item: (-item[1], documents[item[0]]["id"]))
    return [{**documents[doc_number], "score": score} for doc_number, score in ranked[:limit]]
