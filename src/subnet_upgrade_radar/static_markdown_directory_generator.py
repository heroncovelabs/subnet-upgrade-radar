"""Deterministic static Markdown directory of Bittensor subnets (stdlib only).

:func:`generateStaticMarkdownDirectory` turns *injected capability records* --
plain observations of what each subnet advertises, with no network access and
no clock -- into a static Markdown directory: one index document, one page per
subnet and one page per capability, returned as a mapping of site-relative
path to file content.

Input
-----
``subnets`` is any iterable of records; each record is a :class:`DirectoryEntry`,
a mapping, or an object with matching attributes. A record carries:

* ``netuid`` (int, required): the subnet id, ``0..NETUID_MAX``. ``subnet_id``
  and ``subnet`` are accepted as aliases when ``netuid`` is absent;
* ``name`` (str, optional): display name; blank falls back to
  :data:`DEFAULT_SUBNET_NAME` (``"Subnet <netuid>"``);
* ``capabilities`` (iterable of str, optional): capability ids such as
  ``"inference"`` or ``"inference:streaming"``, for example
  ``("inference", "agents")``;
* ``summary`` (str, optional): a one-line description;
* ``gaps`` (iterable of str, optional): structural gaps still open.

Unknown fields raise ``ValueError`` so a typo is never silently ignored. A
netuid identifies a subnet: duplicate (or aliased) netuids raise ``ValueError``.

Normalisation makes the output independent of input order and spelling:

* capability ids and gaps are flattened to single-line text, lower-cased,
  de-duplicated and sorted;
* names and summaries are flattened to single-line text (no tabs, newlines or
  other control characters);
* subnets are ordered by ascending netuid, capabilities within a subnet
  lexically, and capability pages by layer, then capability id.

A capability id is either a bare id (``"inference"``) or a ``layer:id`` pair
(``"inference:streaming"``). The ``layer:`` prefix chooses the page directory
only; a layer is relative to the subnet that declares it, so the same id on
two subnets is one shared capability page. A prefix counts as a layer when
both sides contain at least one ASCII letter or digit; otherwise the whole
string is a bare id.

Output
------
The returned mapping is sorted by path and contains:

* ``index.md`` -- the directory overview: counts, a table of every subnet
  (subnet link, name, readiness, gaps, capabilities) and the capability pages
  with their subnet counts;
* ``subnets/sn<netuid>.md`` -- one page per subnet describing its
  capabilities, its open gaps and the capabilities its gaps block;
* ``capabilities/<layer>/<slug>.md`` -- one page per capability listing the
  subnets that advertise it. The *layer directory* is the slug of the layer
  prefix, or :data:`DEFAULT_CAPABILITY_LAYER` (``"capability"``) for a bare id.

Every page ends with a single newline; its heading is a plain HF-markdown ATX
heading (``# ``) that contains no link, and every link is a relative Markdown
link, ``[text](target.md)``, that resolves from the page that contains it:

* ``index.md`` links to ``subnets/sn18.md`` and ``capabilities/inference/streaming.md``;
* ``subnets/sn18.md`` links to ``../index.md`` and ``../capabilities/...``;
* ``capabilities/<layer>/<slug>.md`` links to ``../../index.md`` and ``../../subnets/...``.

Link text is plain text and returned as written (subnet labels, capability
ids), with a parenthesis or backtick backslash-escaped. A link whose text
contains ``[``, ``]``, ``<``, ``>`` or ``|`` is written as a code span,
``[`text`](target.md)``, with every one of those characters and every backtick
replaced by an apostrophe, so a link label can never break out of the link or
a table column. Elsewhere, text is escaped conservatively:

* running text and headings escape ``\\``, ``[``, ``]``, ``<``, ``>``, ``|``,
  ``~``, ``*`` and ``_`` (the underscores of a word such as ``agent_dev`` or
  ``object_storage`` and of a letter-digit boundary such as ``5ticks_net``
  stay as written);
* a heading's trailing ``#`` is escaped so it is not read as an ATX closing
  sequence;
* table cells additionally escape ``|`` as ``\\|`` and turn angle brackets into
  ``&lt;``/``&gt;`` entities, so raw HTML is never emitted.

Paths are plain ASCII: a slug keeps only lower-case ASCII letters and digits
(runs of anything else collapse to one hyphen). A label with no ASCII
alphanumerics falls back to ``x-<4 hex of its SHA-256>``. When a capability id
is longer than :data:`MAX_CAPABILITY_LENGTH` characters and its slug longer
than :data:`MAX_SLUG_LENGTH`, the slug is capped and suffixed with
``~<4 hex>`` computed from the whole id, so distinct ids keep distinct pages.

Readiness is a pure rule:

* ``empty`` -- the subnet lists no capabilities;
* ``blocked`` -- at least one listed gap equals a listed capability;
* ``ready`` -- otherwise.

Gaps that match no listed capability are still recorded as open gaps.

The generator never reads the clock, the environment or the filesystem, so
equal records always produce equal documents. Malformed input raises
``ValueError``.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CAPABILITY_PATH_PREFIX",
    "DEFAULT_CAPABILITY_LAYER",
    "DEFAULT_DOCUMENT_TITLE",
    "DEFAULT_SUBNET_NAME",
    "DEFAULT_TITLE",
    "FALLBACK_SLUG_PREFIX",
    "HASH_LENGTH",
    "INDEX_PATH",
    "LIST_PAGE_PATH",
    "MARKDOWN_HEADING_PREFIX",
    "MAX_CAPABILITY_LENGTH",
    "MAX_SLUG_LENGTH",
    "NETUID_MAX",
    "READINESS_BLOCKED",
    "READINESS_EMPTY",
    "READINESS_READY",
    "SLUG_HASH_SEPARATOR",
    "SUBNET_PATH_PREFIX",
    "DirectoryEntry",
    "capability_page_path",
    "capability_slug",
    "format_readiness",
    "generateStaticMarkdownDirectory",
    "generate_static_markdown_directory",
    "readiness",
    "render_latest_markdown",
    "subnet_label",
    "subnet_link",
]

#: Largest netuid on-chain (u16).
NETUID_MAX = 65535
#: Title shown on every page unless the caller overrides it.
DEFAULT_DOCUMENT_TITLE = "Bittensor Subnet Directory"
#: Alias of :data:`DEFAULT_DOCUMENT_TITLE`.
DEFAULT_TITLE = DEFAULT_DOCUMENT_TITLE
#: Display-name template for an unnamed subnet: ``DEFAULT_SUBNET_NAME.format(netuid=...)``.
DEFAULT_SUBNET_NAME = "Subnet {netuid}"
#: Layer directory of a capability id given without a ``layer:`` prefix.
DEFAULT_CAPABILITY_LAYER = "capability"
#: Path of the directory overview.
INDEX_PATH = "index.md"
#: Path of the document rendered by :func:`render_latest_markdown`, at the site root.
LIST_PAGE_PATH = "latest.md"
#: Directory holding subnet pages.
SUBNET_PATH_PREFIX = "subnets"
#: Directory holding capability pages.
CAPABILITY_PATH_PREFIX = "capabilities"
#: Opening of every ATX heading, at every level.
MARKDOWN_HEADING_PREFIX = "#"
#: Separator between a truncated slug and its content hash.
SLUG_HASH_SEPARATOR = "~"
#: Characters of the SHA-256 hex digest appended to a truncated slug.
HASH_LENGTH = 4
#: Stand-in prefix for a label that contains no ASCII alphanumerics.
FALLBACK_SLUG_PREFIX = "x"

#: Readiness label of a subnet with no gap blocking its capabilities.
READINESS_READY = "ready"
#: Readiness label of a subnet with at least one capability blocked by a gap.
READINESS_BLOCKED = "blocked"
#: Readiness label of a subnet that lists no capabilities.
READINESS_EMPTY = "empty"

#: Capability ids longer than this keep a content hash in their slug.
MAX_CAPABILITY_LENGTH = 48
#: Longest slug kept before a content hash suffix is added.
MAX_SLUG_LENGTH = 32

# Any run of whitespace, including newlines, tabs and Unicode spaces.
_WHITESPACE = re.compile(r"\s+")
# C0, DEL and C1 control characters.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Any run of characters that are not ASCII letters or digits.
_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")

# Characters that are always backslash-escaped in running text, together with
# the full-width backslash and backtick that some Markdown renderers treat alike.
_ALWAYS_ESCAPED = frozenset("\\`[]<>|~\uff3c\uff40")
# Characters that are backslash-escaped when they could start emphasis.
_EMPHASIS = frozenset("*_")
# Link-text characters that force a code-span label: brackets, angle brackets
# (which would read as raw HTML), backticks, the pipe that would split a table
# cell, and the full-width backslash and backtick.
_STRING_UNSAFE = frozenset("[]<>`|\uff3c\uff40")

_FIELDS = ("netuid", "name", "capabilities", "summary", "gaps")
# Accepted aliases for the netuid field, in precedence order.
_NETUID_ALIASES = ("netuid", "subnet_id", "subnet")
_RECORD_KEYS = frozenset(_FIELDS) | frozenset(_NETUID_ALIASES)
_MISSING_NETUID = (
    "directory entry is missing the required field 'netuid' (aliases: subnet_id, subnet)"
)
_BAD_RECORD = (
    "each subnet must be a DirectoryEntry, a mapping, or an object with "
    "netuid/name/capabilities/summary/gaps attributes"
)


def _type_name(value: object) -> str:
    return type(value).__name__


def _flatten(value: object) -> str:
    """Return ``value`` as single-line text: controls become spaces, whitespace collapses."""
    return _WHITESPACE.sub(" ", _CONTROL.sub(" ", str(value))).strip()


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def _slug(text: str, limit: int) -> str:
    """Return the lower-case ``[a-z0-9-]`` slug of folded ``text``, at most ``limit`` characters."""
    slug = _SLUG_UNSAFE.sub("-", text).strip("-")
    if len(slug) > limit:
        slug = slug[:limit].rstrip("-")
    return slug


def _slug_or_hash(text: str, limit: int) -> str:
    """Return a non-empty slug for folded ``text``; un-sluggable text becomes ``x-<hash>``."""
    return _slug(text, limit) or f"{FALLBACK_SLUG_PREFIX}-{_short_hash(text)}"


def _normalise_capability(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"each {kind} must be a string, got {_type_name(value)}")
    label = _flatten(value).lower()
    if not label:
        raise ValueError(f"each {kind} must be a non-empty string")
    return label


def _labels(values: object, kind: str) -> tuple[str, ...]:
    """Return ``values`` as a sorted tuple of distinct lower-case labels."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{kind}s must be an iterable of strings")
    return tuple(sorted({_normalise_capability(value, kind) for value in values}))


def _capability_parts(capability: str) -> tuple[str | None, str]:
    """Split a normalised capability id into ``(layer, identifier)``.

    ``"inference:streaming"`` gives ``("inference", "streaming")``; a bare id
    gives ``(None, id)``. A ``layer:`` prefix counts only when both sides
    contain an ASCII letter or digit, so ``":x"``, ``"text : gen"`` and
    ``"日本語:x"`` are bare ids, while ``"text:gen:v2"`` is layer ``"text"``
    with identifier ``"gen:v2"``.
    """
    layer, separator, identifier = capability.partition(":")
    if separator and _slug(layer, len(layer)) and _slug(identifier, len(identifier)):
        return layer, identifier
    return None, capability


def capability_slug(capability: str) -> str:
    """Return the URL-safe page slug of a capability id.

    The slug is lower-case ASCII alphanumerics in hyphen-separated groups: runs
    of anything outside ``a-z0-9`` collapse to one hyphen and the ``layer:``
    prefix and surrounding whitespace are ignored (``"Inference: Text-Gen"``
    and ``"Text Gen"`` both give ``"text-gen"``). A label without ASCII
    alphanumerics falls back to ``x-<4 hex of its SHA-256>``. When the
    normalised id is longer than :data:`MAX_CAPABILITY_LENGTH` characters and
    the slug longer than :data:`MAX_SLUG_LENGTH`, the slug is capped and
    suffixed with ``~<4 hex of SHA-256(id)>`` (``~`` is the only character
    outside ``[a-z0-9-]`` a slug can contain). Raises ``ValueError`` for a
    blank or non-string capability.
    """
    label = _normalise_capability(capability, "capability")
    identifier = _capability_parts(label)[1]
    slug = _slug_or_hash(identifier, len(identifier))
    if len(label) > MAX_CAPABILITY_LENGTH and len(slug) > MAX_SLUG_LENGTH:
        prefix = _slug(identifier, MAX_SLUG_LENGTH) or FALLBACK_SLUG_PREFIX
        return f"{prefix}{SLUG_HASH_SEPARATOR}{_short_hash(label)}"
    return slug


def capability_page_path(capability: str) -> str:
    """Return the site-relative page path of a capability id.

    ``"inference:streaming"`` gives ``"capabilities/inference/streaming.md"``;
    a bare id such as ``"inference"`` gives
    ``"capabilities/capability/inference.md"``. The capability is normalised
    like an entry's capability id. Raises ``ValueError`` for a blank or
    non-string capability.
    """
    label = _normalise_capability(capability, "capability")
    layer, _ = _capability_parts(label)
    layer_dir = DEFAULT_CAPABILITY_LAYER if layer is None else _slug(layer, len(layer))
    return f"{CAPABILITY_PATH_PREFIX}/{layer_dir}/{capability_slug(label)}.md"


def _subnet_path(netuid: int) -> str:
    return f"{SUBNET_PATH_PREFIX}/sn{netuid}.md"


def _link_target(path: str) -> str:
    """Percent-encode the characters Markdown link destinations treat specially."""
    for character, escaped in (("%", "%25"), ("(", "%28"), (")", "%29"), ("<", "%3C"), (">", "%3E")):
        path = path.replace(character, escaped)
    return path


def _escape_text(text: str) -> str:
    """Escape plain running text (not a table cell, not a link label) for Markdown.

    ``\\``, backtick, brackets, ``<``, ``>``, ``|`` and ``~`` are always
    backslash-escaped. ``*`` and ``_`` are escaped unless they join two
    letters or digits (``agent_dev``, ``gpt_4`` stay as written), and a ``#``
    at the start of the text is escaped so a paragraph never becomes a heading.
    """
    pieces = []
    length = len(text)
    for position, character in enumerate(text):
        previous = text[position - 1] if position else ""
        following = text[position + 1] if position + 1 < length else ""
        if character in _ALWAYS_ESCAPED:
            pieces.append(f"\\{character}")
        elif character in _EMPHASIS:
            intraword = previous.isalnum() and following.isalnum()
            pieces.append(character if intraword else f"\\{character}")
        elif character == "#" and position == 0:
            pieces.append("\\#")
        else:
            pieces.append(character)
    return "".join(pieces)


def _escape_heading(text: str) -> str:
    """Escape heading text; a trailing ``#`` becomes ``\\#`` so it is not an ATX closing sequence."""
    escaped = _escape_text(text)
    if escaped.endswith("#") and not escaped.endswith("\\#"):
        return escaped[:-1] + "\\#"
    return escaped


def _escape_cell_text(text: str) -> str:
    """Escape ``text`` for a single-line Markdown table cell.

    Backslashes are doubled, pipes become ``\\|`` (so a cell never splits its
    column) and angle brackets become ``&lt;``/``&gt;`` entities (so raw HTML is
    never emitted). The remaining Markdown punctuation is escaped as in
    :func:`_escape_text`, except that the backslashes of ``\\|`` stay single.
    """
    pieces = []
    length = len(text)
    for position, character in enumerate(text):
        previous = text[position - 1] if position else ""
        following = text[position + 1] if position + 1 < length else ""
        if character == "\\":
            pieces.append("\\\\")
        elif character == "|":
            pieces.append("\\|")
        elif character == "<":
            pieces.append("&lt;")
        elif character == ">":
            pieces.append("&gt;")
        elif character in "`[]~":
            pieces.append(f"\\{character}")
        elif character in _EMPHASIS:
            intraword = previous.isalnum() and following.isalnum()
            pieces.append(character if intraword else f"\\{character}")
        elif character == "#" and position == 0:
            pieces.append("\\#")
        else:
            pieces.append(character)
    return "".join(pieces)


def _sanitize_cell(value: object) -> str:
    """Return ``value`` as a single-line, table-safe Markdown cell.

    Control characters become spaces and runs of whitespace collapse before the
    text is escaped by :func:`_escape_cell_text`: a literal ``|`` reads as
    ``\\|``, a backslash is doubled, ``<`` and ``>`` become entities and the
    remaining Markdown punctuation is backslash-escaped. ``None`` and blank
    text become ``"-"``.
    """
    if value is None:
        return "-"
    text = _flatten(value)
    return _escape_cell_text(text) if text else "-"


def _link_label(text: str) -> str:
    """Return link text that is always safe inside ``[label](target)``.

    Plain text is returned as written (the subnet labels and capability ids
    this module links to). Text containing ``[``, ``]``, ``<`` or ``>`` (raw
    HTML) or a pipe (a table column break) is returned as a code span
    (``"`text`"``) with every one of those characters, and every backtick,
    replaced by an apostrophe, so the label holds no unescaped bracket, angle
    bracket or code tick. A parenthesis or backtick alone is backslash-escaped
    inside the label and other punctuation (``*``, ``_``, ``~``) stays as
    written: none of it can end the label or the link.
    """
    if not any(character in _STRING_UNSAFE for character in text):
        return "".join(f"\\{character}" if character in "()" else character for character in text)
    for character in "`|[]()<>":
        text = text.replace(character, "'")
    return f"`{text}`"


def _link(text: str, target: str, *, prefix: str = "") -> str:
    """Return a Markdown link ``[text](prefix + target)``."""
    return f"[{_link_label(text)}]({_link_target(prefix + target)})"


def _require_netuid(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"netuid must be an integer, got {_type_name(value)}")
    if not 0 <= value <= NETUID_MAX:
        raise ValueError(f"netuid must be in 0..{NETUID_MAX}")
    return value


def _name(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"name must be a string, got {_type_name(value)}")
    return _flatten(value)


def _summary(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"summary must be a string, got {_type_name(value)}")
    return _flatten(value)


@dataclass(frozen=True)
class DirectoryEntry:
    """One subnet's record in the directory; instances normalise and validate on creation.

    Attributes:
        netuid: Subnet id in ``0..NETUID_MAX``.
        name: Display name, flattened to single-line text; blank means unnamed.
        capabilities: Capability ids normalised to a sorted tuple of distinct
            lower-case single-line strings (``" Inference "`` becomes ``"inference"``).
        summary: One-line description, flattened to single-line text.
        gaps: Open gap labels, normalised like ``capabilities``.
    """

    netuid: int
    name: str = ""
    capabilities: tuple[str, ...] = ()
    summary: str = ""
    gaps: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        object.__setattr__(self, "netuid", _require_netuid(self.netuid))
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(self, "capabilities", _labels(self.capabilities, "capability"))
        object.__setattr__(self, "summary", _summary(self.summary))
        object.__setattr__(self, "gaps", _labels(self.gaps, "gap"))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DirectoryEntry":
        """Build an entry from a mapping with keys ``netuid``, ``name``, ``capabilities``,
        ``summary`` and ``gaps`` (all but ``netuid`` optional).

        ``subnet_id`` and ``subnet`` are accepted as aliases of ``netuid`` when
        ``netuid`` is absent. ``None`` for ``name`` or ``summary`` means blank.
        Unknown keys raise ``ValueError``.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"directory entry must be a mapping, got {_type_name(data)}")
        unknown = sorted(set(map(str, data)) - _RECORD_KEYS)
        if unknown:
            raise ValueError(f"unknown directory entry field(s): {', '.join(unknown)}")
        if "netuid" in data:
            netuid: object = data["netuid"]
        else:
            netuid = next((data[alias] for alias in _NETUID_ALIASES[1:] if alias in data), None)
        if netuid is None:
            raise ValueError(_MISSING_NETUID)
        return cls(
            netuid=netuid,  # type: ignore[arg-type]
            name=data.get("name"),  # type: ignore[arg-type]
            capabilities=data.get("capabilities", ()),  # type: ignore[arg-type]
            summary=data.get("summary"),  # type: ignore[arg-type]
            gaps=data.get("gaps", ()),  # type: ignore[arg-type]
        )

    @property
    def subnet_id(self) -> int:
        """Alias of ``netuid``."""
        return self.netuid

    @property
    def subnet(self) -> int:
        """Alias of ``netuid``."""
        return self.netuid

    @property
    def display_name(self) -> str:
        """``name``, or :data:`DEFAULT_SUBNET_NAME` filled with the netuid when unnamed."""
        return self.name or DEFAULT_SUBNET_NAME.format(netuid=self.netuid)

    @property
    def blocked_capabilities(self) -> tuple[str, ...]:
        """Offered capabilities that an open gap of the same label currently blocks."""
        gaps = set(self.gaps)
        return tuple(capability for capability in self.capabilities if capability in gaps)

    @property
    def readiness(self) -> str:
        """``empty``, ``blocked`` or ``ready``; see the module docstring for the rule."""
        if not self.capabilities:
            return READINESS_EMPTY
        if self.blocked_capabilities:
            return READINESS_BLOCKED
        return READINESS_READY

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping with keys sorted by name."""
        return {
            "capabilities": list(self.capabilities),
            "gaps": list(self.gaps),
            "name": self.name,
            "netuid": self.netuid,
            "summary": self.summary,
        }


def _coerce_entry(record: object) -> DirectoryEntry:
    """Return ``record`` as a :class:`DirectoryEntry`; raise ``ValueError`` otherwise."""
    if isinstance(record, DirectoryEntry):
        return record
    if isinstance(record, Mapping):
        return DirectoryEntry.from_mapping(record)
    attributes = getattr(record, "__dict__", None)
    if isinstance(attributes, dict) and attributes:
        unknown = sorted(set(attributes) - _RECORD_KEYS)
        if unknown:
            raise ValueError(f"unknown directory entry field(s): {', '.join(unknown)}")
        if not any(alias in attributes for alias in _NETUID_ALIASES):
            raise ValueError(_MISSING_NETUID)
        return DirectoryEntry.from_mapping(attributes)
    raise ValueError(_BAD_RECORD)


def _normalise_entries(records: object) -> list[DirectoryEntry]:
    """Validate ``records`` and return the entries sorted by netuid."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("subnets must be an iterable of DirectoryEntry, mappings or records")
    entries = [_coerce_entry(record) for record in records]
    entries.sort(key=lambda entry: entry.netuid)
    for previous, current in zip(entries, entries[1:]):
        if previous.netuid == current.netuid:
            raise ValueError(f"duplicate directory entry for netuid {current.netuid}")
    return entries


def _capability_pages(entries: Iterable[DirectoryEntry]) -> dict[str, str]:
    """Return ``capability -> page path`` for every capability the entries list.

    Two distinct capability ids that resolve to the same page raise ``ValueError``.
    """
    paths: dict[str, str] = {}
    owners: dict[str, str] = {}
    for entry in entries:
        for capability in entry.capabilities:
            if capability in paths:
                continue
            path = capability_page_path(capability)
            owner = owners.get(path)
            if owner is not None:
                raise ValueError(
                    f"capabilities {owner!r} and {capability!r} both map to page {path}; "
                    "give them distinct layer prefixes"
                )
            owners[path] = capability
            paths[capability] = path
    return paths


def subnet_label(entry: DirectoryEntry) -> str:
    """Return the plain-text subnet label ``SN<netuid> <display name>``."""
    if not isinstance(entry, DirectoryEntry):
        raise ValueError("entry must be a DirectoryEntry")
    return f"SN{entry.netuid} {entry.display_name}"


def readiness(entry: DirectoryEntry) -> str:
    """Return the readiness of ``entry``: ``empty``, ``blocked`` or ``ready``."""
    if not isinstance(entry, DirectoryEntry):
        raise ValueError("entry must be a DirectoryEntry")
    return entry.readiness


def format_readiness(value: str) -> str:
    """Return the display label of a readiness value: ``No capabilities``, ``Blocked`` or ``Ready``."""
    labels = {
        READINESS_EMPTY: "No capabilities",
        READINESS_BLOCKED: "Blocked",
        READINESS_READY: "Ready",
    }
    if not isinstance(value, str) or value not in labels:
        raise ValueError(
            f"readiness must be one of: {READINESS_EMPTY}, {READINESS_BLOCKED}, {READINESS_READY}"
        )
    return labels[value]


def subnet_link(entry: DirectoryEntry | int) -> str:
    """Return an inline Markdown link to a subnet page, e.g. ``[SN18 Text generation](subnets/sn18.md)``.

    Accepts a :class:`DirectoryEntry` or a netuid in ``0..NETUID_MAX``.
    """
    if isinstance(entry, DirectoryEntry):
        return _link(subnet_label(entry), _subnet_path(entry.netuid))
    if isinstance(entry, bool) or not isinstance(entry, int):
        raise ValueError("entry must be a DirectoryEntry or an integer netuid")
    netuid = _require_netuid(entry)
    return _link(subnet_label(DirectoryEntry(netuid)), _subnet_path(netuid))


def _page(document_title: str, heading: str, body: list[str]) -> str:
    """Join a page ending with one newline: the escaped heading, the body, the site title."""
    lines = [f"# {_escape_heading(heading)}", "", *body, "", "--", "", _escape_text(document_title)]
    return "\n".join(lines) + "\n"


def _sorted_capabilities(paths: Mapping[str, str]) -> list[str]:
    """Return the capability ids ordered by layer directory, then id."""
    return sorted(paths, key=lambda capability: (capability_page_path(capability), capability))


def _overview_row(entry: DirectoryEntry, paths: Mapping[str, str]) -> str:
    """Return the overview table row of one subnet; every link is relative to ``index.md``."""
    capabilities = ", ".join(_link(capability, paths[capability]) for capability in entry.capabilities)
    cells = (
        _link(f"SN{entry.netuid}", _subnet_path(entry.netuid)),
        _sanitize_cell(entry.display_name),
        _sanitize_cell(format_readiness(entry.readiness)),
        _sanitize_cell(", ".join(entry.gaps)),
        capabilities or "-",
    )
    return "| " + " | ".join(cells) + " |"


def _overview_table(entries: list[DirectoryEntry], paths: Mapping[str, str]) -> list[str]:
    lines = ["| Subnet | Name | Readiness | Gaps | Capabilities |", "| --- | --- | --- | --- | --- |"]
    lines.extend(_overview_row(entry, paths) for entry in entries)
    return lines


def _render_index(
    document_title: str, entries: list[DirectoryEntry], paths: Mapping[str, str]
) -> str:
    counts = {
        state: sum(1 for entry in entries if entry.readiness == state)
        for state in (READINESS_READY, READINESS_BLOCKED, READINESS_EMPTY)
    }
    subnet_word = "subnet" if len(entries) == 1 else "subnets"
    capability_word = "capability" if len(paths) == 1 else "capabilities"
    body = [
        f"{len(entries)} {subnet_word} and {len(paths)} {capability_word}.",
        "",
        f"{counts[READINESS_READY]} {format_readiness(READINESS_READY).lower()}, "
        f"{counts[READINESS_BLOCKED]} {format_readiness(READINESS_BLOCKED).lower()}, "
        f"{counts[READINESS_EMPTY]} {format_readiness(READINESS_EMPTY).lower()}.",
        "",
        "## Subnets",
        "",
    ]
    if entries:
        body.extend(_overview_table(entries, paths))
    else:
        body.append("No subnets recorded.")
    body.extend(["", "## Capabilities", ""])
    if paths:
        for capability in _sorted_capabilities(paths):
            offering = sum(1 for entry in entries if capability in entry.capabilities)
            noun = "subnet" if offering == 1 else "subnets"
            body.append(f"- {_link(capability, paths[capability])} ({offering} {noun})")
    else:
        body.append("No capabilities recorded.")
    return _page(document_title, document_title, body)


def _render_subnet(document_title: str, entry: DirectoryEntry, paths: Mapping[str, str]) -> str:
    body = [
        f"- Netuid: {entry.netuid}",
        f"- Name: {_escape_text(entry.display_name)}",
        f"- Readiness: {format_readiness(entry.readiness)}",
    ]
    if entry.summary:
        body.append(f"- Summary: {_escape_text(entry.summary)}")
    body.extend(["", "## Capabilities", ""])
    if entry.capabilities:
        blocked = set(entry.blocked_capabilities)
        for capability in entry.capabilities:
            note = " (blocked)" if capability in blocked else ""
            body.append(f"- {_link(capability, paths[capability], prefix='../')}{note}")
    else:
        body.append("No capabilities recorded.")
    body.extend(["", "## Gaps", ""])
    if entry.gaps:
        body.extend(f"- {_escape_text(gap)}" for gap in entry.gaps)
    else:
        body.append("No open gaps.")
    if entry.blocked_capabilities:
        blocked_text = ", ".join(_escape_text(capability) for capability in entry.blocked_capabilities)
        body.extend(["", f"Blocked by gaps: {blocked_text}"])
    body.extend(["", f"Back to {_link('the directory', INDEX_PATH, prefix='../')}."])
    return _page(document_title, subnet_label(entry), body)


def _capability_heading(capability: str) -> str:
    """Return the heading of a capability page: the capability id with ``:`` read as ``: ``."""
    return capability.replace(":", ": ", 1)


def _render_capability(
    document_title: str, capability: str, members: list[DirectoryEntry]
) -> str:
    layer, identifier = _capability_parts(capability)
    body = [f"- Layer: {_escape_text(DEFAULT_CAPABILITY_LAYER if layer is None else layer)}"]
    if layer is not None:
        body.append(f"- Capability: {_escape_text(identifier)}")
    body.extend(["", "## Subnets", ""])
    if members:
        for entry in members:
            note = " (blocked)" if capability in entry.blocked_capabilities else ""
            link = _link(subnet_label(entry), _subnet_path(entry.netuid), prefix="../../")
            body.append(f"- {link}{note}")
    else:
        body.append("No subnets recorded.")
    body.extend(["", f"Back to {_link('the directory', INDEX_PATH, prefix='../../')}."])
    return _page(document_title, _capability_heading(capability), body)


def generate_static_markdown_directory(
    subnets: Iterable[object], *, document_title: str = DEFAULT_DOCUMENT_TITLE
) -> dict[str, str]:
    """Generate the static Markdown directory; return ``{site-relative path: content}``.

    ``subnets`` is any iterable of :class:`DirectoryEntry` instances, mappings
    or record objects (consumed once, never mutated). ``document_title`` is the
    site-wide title shown at the foot of every page. The result is sorted by
    path and holds :data:`INDEX_PATH`, one ``subnets/sn<netuid>.md`` page per
    subnet and one ``capabilities/<layer>/<slug>.md`` page per capability.
    Every page ends with a newline and every link from a page is relative to
    it. Raises ``ValueError`` for malformed or duplicate records, a blank
    ``document_title``, or two capability ids that map to the same page.
    """
    if not isinstance(document_title, str) or not _flatten(document_title):
        raise ValueError("document_title must be a non-blank string")
    title = _flatten(document_title)
    entries = _normalise_entries(subnets)
    paths = _capability_pages(entries)
    files: dict[str, str] = {INDEX_PATH: _render_index(title, entries, paths)}
    for entry in entries:
        files[_subnet_path(entry.netuid)] = _render_subnet(title, entry, paths)
    for capability, path in paths.items():
        members = [entry for entry in entries if capability in entry.capabilities]
        files[path] = _render_capability(title, capability, members)
    return dict(sorted(files.items()))


def generateStaticMarkdownDirectory(
    subnets: Iterable[object], *, document_title: str = DEFAULT_DOCUMENT_TITLE
) -> dict[str, str]:
    """CamelCase alias of :func:`generate_static_markdown_directory`."""
    return generate_static_markdown_directory(subnets, document_title=document_title)


def render_latest_markdown(
    records: Iterable[object], *, document_title: str = DEFAULT_DOCUMENT_TITLE
) -> str:
    """Render capability records as a deterministic ``latest.md`` document.

    Each record is a :class:`DirectoryEntry`, a mapping or an attribute object
    as accepted by :func:`generate_static_markdown_directory`; duplicate
    netuids raise ``ValueError``. Records are listed in the order given (pass
    the newest first); its links are relative to :data:`LIST_PAGE_PATH` at the
    site root. The document ends with a newline.
    """
    if not isinstance(document_title, str) or not _flatten(document_title):
        raise ValueError("document_title must be a non-blank string")
    title = _flatten(document_title)
    entries = _normalise_entries(records)
    paths = _capability_pages(entries)
    body = _overview_table(entries, paths) if entries else ["No subnets recorded."]
    return _page(title, title, body + ["", f"Back to {_link('the directory', INDEX_PATH)}."])
