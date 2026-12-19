"""Split long-form Capability Map Markdown articles into X thread posts (stdlib only).

:func:`split_article_to_thread` flattens the article into blocks (headings,
paragraphs, list items and fenced code blocks), then packs them greedily into
posts of at most ``max_chars`` characters, numbered indicator included.

* Fenced code blocks, inline code spans and URLs are never split; if one of
  them cannot fit into a single post a :class:`ThreadSplitError` is raised.
* Paragraphs that do not fit into one post are split between words.
* Every post ends with a ``\\n\\n{index}/{total}`` indicator.
* Before returning, the thread is checked by :func:`validate_public_copy`;
  any personal identifier or banned term raises :class:`PublicCopyError`.

Output is fully deterministic for a given input.
"""
from __future__ import annotations

import re
from typing import Iterable

DEFAULT_MAX_CHARS = 270
MIN_MAX_CHARS = 20
BANNED_TERMS = (
    "100x",
    "airdrop",
    "financial advice",
    "get rich",
    "guaranteed returns",
    "moon",
    "price prediction",
    "pump",
)

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING = re.compile(r"^\s*#{1,6}\s+(.*?)\s*#*\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_BULLET = re.compile(r"^\s*[-*+]\s+")
_RULE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_CODE_SPAN = re.compile(r"(`[^`]*`)")
_LINK = re.compile(r"!?\[([^\]]*)\]\(\s*(\S+?)(?:\s+\"[^\"]*\")?\s*\)")
_TOKEN = re.compile(r"(?:`[^`]*`|[^\s`]|`)+")
_PERSONAL_PATTERNS = (
    ("e-mail address", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("social handle", re.compile(r"(?<![\w@])@\w+")),
    ("personal name", re.compile(r"\b(?:Mr|Mrs|Ms|Mx|Dr|Prof)\.?\s+[A-Z][\w'-]+")),
)


class ThreadSplitError(ValueError):
    """Raised when an article cannot be split within the character limit."""


class PublicCopyError(ValueError):
    """Raised when thread copy contains personal identifiers or banned terms."""


def _clean_inline(text: str) -> str:
    """Rewrite links and drop bold markers outside inline code spans."""
    parts = _CODE_SPAN.split(text)
    for i in range(0, len(parts), 2):
        part = _LINK.sub(lambda m: f"{m.group(1)} {m.group(2)}".strip(), parts[i])
        parts[i] = part.replace("**", "")
    return "".join(parts)


def _parse_blocks(markdown: str) -> list[tuple[str, bool]]:
    """Return ``(text, atomic)`` blocks; atomic blocks are fenced code."""
    blocks: list[tuple[str, bool]] = []
    paragraph: list[str] = []
    fence: list[str] = []
    fence_marker = ""

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append((_clean_inline(" ".join(paragraph)), False))
            paragraph.clear()

    for line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if fence_marker:
            fence.append(line)
            if line.strip().startswith(fence_marker) and not line.strip().strip(fence_marker[0]):
                blocks.append(("\n".join(fence), True))
                fence, fence_marker = [], ""
            continue
        opening = _FENCE.match(line)
        if opening:
            flush_paragraph()
            fence, fence_marker = [line.strip()], opening.group(1)
            continue
        if not line.strip() or _RULE.match(line):
            flush_paragraph()
            continue
        heading = _HEADING.match(line)
        if heading or _LIST_ITEM.match(line):
            flush_paragraph()
            text = heading.group(1) if heading else _BULLET.sub("- ", line).strip()
            blocks.append((_clean_inline(text), False))
            continue
        paragraph.append(line.strip().lstrip(">").strip())
    flush_paragraph()
    if fence_marker:
        blocks.append(("\n".join(fence), True))
    return [(text, atomic) for text, atomic in blocks if text.strip()]


def _pack(blocks: list[tuple[str, bool]], budget: int) -> list[str]:
    posts: list[str] = []
    current = ""

    def fits(addition: str, separator: str) -> bool:
        return len(current) + len(separator) + len(addition) <= budget

    for text, atomic in blocks:
        tokens = [text] if atomic else _TOKEN.findall(text)
        block = text if atomic else " ".join(tokens)
        if current and fits(block, "\n\n"):
            current += "\n\n" + block
            continue
        if current:
            posts.append(current)
            current = ""
        if len(block) <= budget:
            current = block
            continue
        for token in tokens:
            if len(token) > budget:
                kind = "code block" if atomic else "token"
                raise ThreadSplitError(
                    f"{kind} of {len(token)} characters cannot fit in a post of {budget} characters"
                )
            if current and fits(token, " "):
                current += " " + token
            else:
                if current:
                    posts.append(current)
                current = token
    if current:
        posts.append(current)
    return posts


def split_article_to_thread(
    markdown: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    blocked_terms: Iterable[str] = (),
) -> list[str]:
    """Split ``markdown`` into numbered X posts of at most ``max_chars`` characters.

    ``blocked_terms`` adds caller-known personal names to the public-copy check.
    """
    if not isinstance(markdown, str):
        raise TypeError("markdown must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be an integer")
    if max_chars < MIN_MAX_CHARS:
        raise ValueError(f"max_chars must be at least {MIN_MAX_CHARS}")
    blocks = _parse_blocks(markdown)
    if not blocks:
        return []

    digits = 1
    while True:
        posts = _pack(blocks, max_chars - len("\n\n/") - 2 * digits)
        if len(str(len(posts))) <= digits:
            break
        digits = len(str(len(posts)))
    total = len(posts)
    thread = [f"{post}\n\n{index}/{total}" for index, post in enumerate(posts, start=1)]

    issues = validate_public_copy(thread, blocked_terms=blocked_terms)
    if issues:
        raise PublicCopyError("; ".join(issues))
    return thread


def validate_public_copy(posts: Iterable[str], *, blocked_terms: Iterable[str] = ()) -> list[str]:
    """Return human-readable issues for personal identifiers or banned terms in ``posts``.

    An empty list means the copy is safe to publish. Matching of banned and
    blocked terms is case-insensitive and respects word boundaries.
    """
    terms = sorted({t.strip().lower() for t in blocked_terms if t and t.strip()})
    issues: list[str] = []
    for index, post in enumerate(posts, start=1):
        if not isinstance(post, str):
            raise TypeError("each post must be a string")
        for label, pattern in _PERSONAL_PATTERNS:
            for match in pattern.finditer(post):
                issues.append(f"post {index}: {label} {match.group(0)!r}")
        for label, group in (("personal name", terms), ("banned term", BANNED_TERMS)):
            for term in group:
                if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", post, re.IGNORECASE):
                    issues.append(f"post {index}: {label} {term!r}")
    return issues
