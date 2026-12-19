"""In-memory search index over a subnet capability directory (stdlib only).

A capability directory entry is a :class:`DirectoryEntry` describing one
Bittensor subnet and the capabilities it advertises:

  - ``subnet_id`` (int, required): the subnet netuid, ``0..65535``
  - ``name`` (str, required): the display name, e.g. ``"Text generation"``; must
    be printable single-line text (a control character such as a newline is rejected)
  - ``tags`` (tuple of str, optional): capability tags, e.g. ``("llm", "inference")``
  - ``summary`` (str, optional): a free-text description

``subnet_id`` is the identity of an entry: a directory listing two entries for
the same subnet id is rejected with ``ValueError``. Entries may be supplied in
any order; the index is built from a copy sorted by ``subnet_id``, so the
ranking never depends on input order and rebuilding an index gives identical
results.

Text is lower-cased and split into alphanumeric word tokens (word characters,
so an underscore is part of a word and a hyphen separates words). Each entry
field is weighted (:data:`FIELD_WEIGHTS`); a token counts once per field and
occurrence. A query is tokenised the same way into distinct tokens and every
query token must match the entry (AND), so the ranking is dataset independent.

Scoring (higher is better):

  - **Exact match.** A query token that equals a word token of one or more
    counted fields scores the sum of those fields' weights. A query token equal
    to the entry's decimal ``subnet_id`` also matches the entry's id term
    (weight :data:`FIELD_WEIGHTS` ``["subnet_id"]``). The token's best matching
    term earns one extra copy of that term's weight
    (:data:`EXACT_MATCH_MULTIPLIER` = 2).
  - **Prefix match.** A query token of at least :data:`MIN_PREFIX_LENGTH`
    characters that is not an exact match, but is a leading prefix of one or
    more indexed word tokens, scores the weight of the best field containing
    such a token. The id term is never matched by prefix.
  - A query token scoring nothing (for example a one-character token that is
    not an exact match) excludes the entry. A query with no tokens returns no
    hits.

Ranked results (:class:`SearchHit`) are ordered by score descending, then by
``subnet_id`` ascending, and limited to ``limit`` hits (default
:data:`DEFAULT_LIMIT`). Each hit carries the matched entry, the score, and the
query tokens that matched it, in the order they were first queried.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_LIMIT",
    "EXACT_MATCH_MULTIPLIER",
    "FIELD_WEIGHTS",
    "MIN_PREFIX_LENGTH",
    "NETUID_MAX",
    "DirectoryEntry",
    "SearchHit",
    "normalize_tags",
    "search_capability_directory",
    "tokenize",
]

NETUID_MAX = 65535  # netuids are u16 on-chain
DEFAULT_LIMIT = 10
MIN_PREFIX_LENGTH = 2
EXACT_MATCH_MULTIPLIER = 2

# Counted fields, in the order they contribute to an exact-match score.
FIELDS: tuple[str, ...] = ("tags", "name", "summary")
ID_FIELD = "subnet_id"

FIELD_WEIGHTS: dict[str, int] = {
    "subnet_id": 8,
    "tags": 4,
    "name": 3,
    "summary": 1,
}

_TOKEN_RE = re.compile(r"\w+")
_ENTRY_KEYS = frozenset({"subnet_id", "name", "tags", "summary"})


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    """Single-line printable text: no control characters (newlines included)."""
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value.isprintable()
        and not any(character in value for character in "\r\n")
    )


def tokenize(text: str) -> tuple[str, ...]:
    """Return the lower-cased alphanumeric word tokens of ``text``, in order."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return tuple(_TOKEN_RE.findall(text.lower()))


def _dedupe(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def normalize_tags(tags: object) -> tuple[str, ...]:
    """Return ``tags`` as a tuple of stripped, lower-cased strings.

    ``None`` is treated as no tags. Blanks are dropped and duplicates are merged
    (first occurrence kept). A single string or mapping is rejected.
    """
    if tags is None:
        return ()
    if isinstance(tags, (str, bytes, Mapping)) or not isinstance(tags, Iterable):
        raise ValueError("tags must be an iterable of strings")
    result: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError(f"tag {tag!r} must be a string")
        cleaned = " ".join(tag.split()).lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


@dataclass(frozen=True)
class DirectoryEntry:
    """One subnet in the capability directory. Instances validate on creation."""

    subnet_id: int
    name: str
    tags: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        if not _is_int(self.subnet_id) or not 0 <= self.subnet_id <= NETUID_MAX:
            raise ValueError(f"subnet_id must be an integer in 0..{NETUID_MAX}")
        if not _is_text(self.name):
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.summary, str) or not self.summary.isprintable():
            raise ValueError("summary must be printable text")
        if isinstance(self.tags, (set, frozenset)):
            tags: object = sorted(self.tags)
        elif isinstance(self.tags, list):
            tags = tuple(self.tags)
        else:
            tags = self.tags
        object.__setattr__(self, "tags", normalize_tags(tags))

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "DirectoryEntry":
        """Build an entry from a mapping with keys ``subnet_id``, ``name``, ``tags``, ``summary``."""
        if not isinstance(data, Mapping):
            raise ValueError("directory entry must be a mapping")
        unknown = sorted(set(map(str, data)) - _ENTRY_KEYS)
        if unknown:
            raise ValueError(f"unknown directory entry field(s): {', '.join(unknown)}")
        if "subnet_id" not in data:
            raise ValueError("directory entry is missing required field 'subnet_id'")
        if "name" not in data:
            raise ValueError("directory entry is missing required field 'name'")
        return cls(
            subnet_id=data["subnet_id"],  # type: ignore[arg-type]
            name=data["name"],  # type: ignore[arg-type]
            tags=data.get("tags", ()),  # type: ignore[arg-type]
            summary=data.get("summary", ""),  # type: ignore[arg-type]
        )

    @property
    def subnet(self) -> int:
        """Alias of ``subnet_id``."""
        return self.subnet_id

    @property
    def netuid(self) -> int:
        """Alias of ``subnet_id``."""
        return self.subnet_id

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping of the entry."""
        return {
            "subnet_id": self.subnet_id,
            "name": self.name,
            "tags": list(self.tags),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class SearchHit:
    """One ranked result of :func:`search_capability_directory`."""

    entry: DirectoryEntry
    score: int
    matched: tuple[str, ...] = ()

    @property
    def subnet_id(self) -> int:
        return self.entry.subnet_id

    @property
    def name(self) -> str:
        return self.entry.name

    @property
    def tags(self) -> tuple[str, ...]:
        return self.entry.tags

    @property
    def summary(self) -> str:
        return self.entry.summary


def _check_entries(entries: Iterable[DirectoryEntry]) -> list[DirectoryEntry]:
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise ValueError("entries must be an iterable of DirectoryEntry")
    checked: list[DirectoryEntry] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, DirectoryEntry):
            raise ValueError(f"entries[{position}] must be a DirectoryEntry")
        checked.append(entry)
    return checked


def _indexed_documents(entries: Iterable[DirectoryEntry]) -> list[DirectoryEntry]:
    """Validate ``entries`` and return them sorted by ``subnet_id``."""
    documents = sorted(_check_entries(entries), key=lambda entry: entry.subnet_id)
    for previous, current in zip(documents, documents[1:]):
        if previous.subnet_id == current.subnet_id:
            raise ValueError(f"duplicate directory entry for subnet_id {current.subnet_id}")
    return documents


def _entry_terms(entry: DirectoryEntry) -> dict[str, frozenset[str]]:
    """Return field -> set of indexed word tokens for one entry."""
    return {
        "tags": frozenset(token for tag in entry.tags for token in tokenize(tag)),
        "name": frozenset(tokenize(entry.name)),
        "summary": frozenset(tokenize(entry.summary)),
        ID_FIELD: frozenset((str(entry.subnet_id),)),
    }


def _entry_score(entry: DirectoryEntry, query_tokens: tuple[str, ...]) -> tuple[int, tuple[str, ...]] | None:
    """Return ``(score, matched_tokens)`` for ``entry``, or ``None`` when excluded."""
    terms = _entry_terms(entry)
    score = 0
    matched: list[str] = []

    for token in query_tokens:
        # Exact term matches: the word token(s) in counted fields plus the id term.
        weights: list[int] = []
        for field in FIELDS:
            if token in terms[field]:
                weights.append(FIELD_WEIGHTS[field])
        if token in terms[ID_FIELD]:
            weights.append(FIELD_WEIGHTS[ID_FIELD])
        if weights:
            score += sum(weights) + (EXACT_MATCH_MULTIPLIER - 1) * max(weights)
            matched.append(token)
            continue

        # Prefix matches against word tokens of counted fields only.
        if len(token) >= MIN_PREFIX_LENGTH:
            best = 0
            for field in FIELDS:
                if any(word.startswith(token) for word in terms[field]):
                    best = max(best, FIELD_WEIGHTS[field])
            if best:
                score += best
                matched.append(token)
                continue

        return None

    return score, tuple(matched)


def search_capability_directory(
    entries: Iterable[DirectoryEntry],
    query: str,
    *,
    limit: int | None = DEFAULT_LIMIT,
) -> list[SearchHit]:
    """Search the capability directory for ``query``; return ranked hits.

    ``entries`` is any iterable of :class:`DirectoryEntry` (consumed once, never
    mutated). ``query`` is tokenised and matched token by token; see the module
    docstring for the scoring rules. Returns at most ``limit`` hits ordered by
    score descending, then ``subnet_id`` ascending; ``limit=None`` returns every
    matching entry. Raises ``ValueError`` for malformed input.
    """
    documents = _indexed_documents(entries)
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if limit is not None and (not _is_int(limit) or limit < 0):
        raise ValueError("limit must be a non-negative integer or None")

    query_tokens = _dedupe(tokenize(query))
    if not query_tokens or limit == 0:
        return []

    ranked: list[tuple[int, int, DirectoryEntry, tuple[str, ...]]] = []
    for entry in documents:
        outcome = _entry_score(entry, query_tokens)
        if outcome is not None:
            score, matched = outcome
            ranked.append((score, entry.subnet_id, entry, matched))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    return [
        SearchHit(entry=entry, score=score, matched=matched)
        for score, _, entry, matched in ranked[:limit]
    ]
