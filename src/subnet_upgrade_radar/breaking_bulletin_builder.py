"""Crisp breaking-change bulletins for Bittensor Finney upgrades (stdlib only).

A bulletin spec is a mapping with:

* ``title`` (required) -- one-line headline;
* ``network`` (optional, default ``finney``) and ``summary`` (optional);
* ``affected_versions`` (required) -- SDK versions or ranges, e.g. ``"bittensor>=9.0,<9.2"``;
* ``affected_symbols`` (required) -- SDK symbols, e.g. ``"Subtensor.set_weights"``;
* ``migrations`` (optional) -- mappings with ``before`` and ``after`` code and an
  optional ``symbol`` and ``note``;
* ``sources`` (optional) -- official links, either URL strings or mappings with
  ``url`` and optional ``title``.

:func:`build_bulletin` validates and normalizes a spec; :func:`render_markdown`,
:func:`render_discord` and :func:`render_html` turn it into text. Only HTTPS
links to official Bittensor/OpenTensor hosts are accepted as sources. Output is
deterministic: lists keep their input order with duplicates removed. This module
never performs network I/O.
"""
from __future__ import annotations

import html
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlsplit

DEFAULT_NETWORK = "finney"
FORMATS = ("markdown", "discord", "html")
DISCORD_CONTENT_LIMIT = 2000
CODE_LANGUAGE = "python"

OFFICIAL_HOSTS = frozenset({"docs.bittensor.com", "docs.learnbittensor.org", "learnbittensor.org", "bittensor.com"})
OFFICIAL_GITHUB_ORGS = frozenset({"opentensor", "latent-to"})
OFFICIAL_PYPI_PATH = "/project/bittensor"

_ELLIPSIS = "…"
_MENTION_BREAK = "@\N{ZERO WIDTH SPACE}"
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|#])")
_BACKTICK_RUN_RE = re.compile(r"`+")
_WHITESPACE_RE = re.compile(r"\s+")


class BulletinError(ValueError):
    """Raised when a bulletin spec is malformed."""


@dataclass(frozen=True)
class Migration:
    """A before/after code example for migrating off a breaking change."""

    symbol: str
    before: str
    after: str
    note: str = ""


@dataclass(frozen=True)
class SourceLink:
    """An official reference link."""

    title: str
    url: str


@dataclass(frozen=True)
class BreakingBulletin:
    """Validated, normalized content of a breaking-change bulletin."""

    title: str
    network: str
    summary: str
    affected_versions: tuple[str, ...]
    affected_symbols: tuple[str, ...]
    migrations: tuple[Migration, ...]
    sources: tuple[SourceLink, ...]


def _line(value: Any, field: str, *, required: bool = False) -> str:
    """Return ``value`` as a single whitespace-collapsed line."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise BulletinError(f"{field}: must be a string")
    text = _WHITESPACE_RE.sub(" ", value).strip()
    if required and not text:
        raise BulletinError(f"{field}: must not be empty")
    return text


def _code(value: Any, field: str) -> str:
    """Return a dedented code snippet without surrounding blank lines."""
    if not isinstance(value, str) or not value.strip():
        raise BulletinError(f"{field}: must be a non-empty string")
    lines = textwrap.dedent(value.expandtabs(4)).strip("\n").splitlines()
    return "\n".join(line.rstrip() for line in lines)


def _items(spec: Mapping[str, Any], field: str) -> list[Any]:
    raw = spec.get(field)
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, (list, tuple)):
        raise BulletinError(f"{field}: must be a list")
    return list(raw)


def _unique_lines(spec: Mapping[str, Any], field: str) -> tuple[str, ...]:
    values: dict[str, None] = {}
    for index, raw in enumerate(_items(spec, field)):
        values.setdefault(_line(raw, f"{field}[{index}]", required=True))
    if not values:
        raise BulletinError(f"{field}: at least one entry is required")
    return tuple(values)


def is_official_url(url: str) -> bool:
    """Return whether ``url`` is an HTTPS link to an official Bittensor source."""
    if not isinstance(url, str) or _WHITESPACE_RE.search(url):
        return False
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return False
    if parts.scheme.lower() != "https" or parts.username is not None or parts.password is not None:
        return False
    if host in OFFICIAL_HOSTS:
        return True
    path = parts.path.lower()
    if host == "github.com":
        return path.split("/")[1] in OFFICIAL_GITHUB_ORGS if path.startswith("/") else False
    if host == "pypi.org":
        return path.rstrip("/") == OFFICIAL_PYPI_PATH or path.startswith(OFFICIAL_PYPI_PATH + "/")
    return False


def _migrations(spec: Mapping[str, Any]) -> tuple[Migration, ...]:
    migrations: dict[Migration, None] = {}
    for index, raw in enumerate(_items(spec, "migrations")):
        field = f"migrations[{index}]"
        if not isinstance(raw, Mapping):
            raise BulletinError(f"{field}: must be a mapping")
        migration = Migration(
            symbol=_line(raw.get("symbol"), f"{field}.symbol"),
            before=_code(raw.get("before"), f"{field}.before"),
            after=_code(raw.get("after"), f"{field}.after"),
            note=_line(raw.get("note"), f"{field}.note"),
        )
        migrations.setdefault(migration)
    return tuple(migrations)


def _sources(spec: Mapping[str, Any]) -> tuple[SourceLink, ...]:
    sources: dict[str, SourceLink] = {}
    for index, raw in enumerate(_items(spec, "sources")):
        field = f"sources[{index}]"
        if isinstance(raw, str):
            raw = {"url": raw}
        if not isinstance(raw, Mapping):
            raise BulletinError(f"{field}: must be a URL string or a mapping")
        url = _line(raw.get("url"), f"{field}.url", required=True)
        if not is_official_url(url):
            raise BulletinError(f"{field}.url: must be an HTTPS link to an official Bittensor source")
        title = _line(raw.get("title"), f"{field}.title") or url
        sources.setdefault(url, SourceLink(title=title, url=url))
    return tuple(sources.values())


def build_bulletin(spec: Mapping[str, Any]) -> BreakingBulletin:
    """Validate ``spec`` and return its normalized :class:`BreakingBulletin`."""
    if not isinstance(spec, Mapping):
        raise BulletinError("spec: must be a mapping")
    return BreakingBulletin(
        title=_line(spec.get("title"), "title", required=True),
        network=_line(spec.get("network"), "network").lower() or DEFAULT_NETWORK,
        summary=_line(spec.get("summary"), "summary"),
        affected_versions=_unique_lines(spec, "affected_versions"),
        affected_symbols=_unique_lines(spec, "affected_symbols"),
        migrations=_migrations(spec),
        sources=_sources(spec),
    )


def _as_bulletin(bulletin: BreakingBulletin | Mapping[str, Any]) -> BreakingBulletin:
    return bulletin if isinstance(bulletin, BreakingBulletin) else build_bulletin(bulletin)


def _headline(bulletin: BreakingBulletin) -> str:
    return f"Breaking change on {bulletin.network}: {bulletin.title}"


def _fence(code: str) -> str:
    """Return a backtick fence longer than any backtick run inside ``code``."""
    longest = max((len(run) for run in _BACKTICK_RUN_RE.findall(code)), default=0)
    return "`" * max(3, longest + 1)


def _code_block(code: str) -> str:
    fence = _fence(code)
    return f"{fence}{CODE_LANGUAGE}\n{code}\n{fence}"


def _inline_code(text: str) -> str:
    longest = max((len(run) for run in _BACKTICK_RUN_RE.findall(text)), default=0)
    ticks = "`" * (longest + 1)
    padding = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{ticks}{padding}{text}{padding}{ticks}"


def _md_escape(text: str) -> str:
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)


def _md_url(url: str) -> str:
    return url.replace("(", "%28").replace(")", "%29")


def render_markdown(bulletin: BreakingBulletin | Mapping[str, Any]) -> str:
    """Render the bulletin as GitHub-flavored Markdown."""
    bulletin = _as_bulletin(bulletin)
    lines = [f"# ⚠️ {_md_escape(_headline(bulletin))}", ""]
    if bulletin.summary:
        lines += [_md_escape(bulletin.summary), ""]
    lines += ["## Affected SDK versions", ""]
    lines += [f"- {_inline_code(version)}" for version in bulletin.affected_versions]
    lines += ["", "## Affected symbols", ""]
    lines += [f"- {_inline_code(symbol)}" for symbol in bulletin.affected_symbols]
    if bulletin.migrations:
        lines += ["", "## Migration"]
        for number, migration in enumerate(bulletin.migrations, start=1):
            heading = _inline_code(migration.symbol) if migration.symbol else f"Example {number}"
            lines += ["", f"### {heading}", ""]
            if migration.note:
                lines += [_md_escape(migration.note), ""]
            lines += ["**Before**", "", _code_block(migration.before), ""]
            lines += ["**After**", "", _code_block(migration.after)]
    if bulletin.sources:
        lines += ["", "## Official sources", ""]
        lines += [f"- [{_md_escape(source.title)}]({_md_url(source.url)})" for source in bulletin.sources]
    return "\n".join(lines) + "\n"


def _defuse_mentions(text: str) -> str:
    return text.replace("@", _MENTION_BREAK)


def _discord_migration(migration: Migration) -> str:
    label = f"Migration: {migration.symbol}" if migration.symbol else "Migration"
    if migration.note:
        label += f" ({migration.note})"
    return "\n".join([label, "Before:", _code_block(migration.before), "After:", _code_block(migration.after)])


def render_discord(bulletin: BreakingBulletin | Mapping[str, Any], *, limit: int = DISCORD_CONTENT_LIMIT) -> str:
    """Render the bulletin as a mention-safe Discord message of at most ``limit`` characters.

    Migration examples that do not fit are replaced by a count of omitted examples;
    if the remaining text still overflows it is truncated with an ellipsis.
    """
    bulletin = _as_bulletin(bulletin)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise BulletinError("limit: must be a positive integer")
    head = [f"BREAKING ({bulletin.network}): {bulletin.title}"]
    if bulletin.summary:
        head.append(bulletin.summary)
    head.append("Affected SDK versions: " + ", ".join(bulletin.affected_versions))
    head.append("Affected symbols: " + ", ".join(bulletin.affected_symbols))
    tail = []
    if bulletin.sources:
        tail = ["Official sources:"] + [
            f"- <{source.url}>" if source.title == source.url else f"- {source.title}: <{source.url}>"
            for source in bulletin.sources
        ]

    def assemble(blocks: list[str], omitted: int) -> str:
        parts = head + blocks
        if omitted:
            parts.append(f"(+{omitted} more migration example(s) omitted; see the full bulletin)")
        return _defuse_mentions("\n".join(parts + tail))

    blocks = [_discord_migration(migration) for migration in bulletin.migrations]
    kept = len(blocks)
    message = assemble(blocks, 0)
    while len(message) > limit and kept:
        kept -= 1
        message = assemble(blocks[:kept], len(blocks) - kept)
    if len(message) > limit:
        message = message[: limit - len(_ELLIPSIS)].rstrip() + _ELLIPSIS
    return message


def _html_code_block(label: str, code: str) -> str:
    return (
        f"<h4>{label}</h4>\n"
        f'<pre><code class="language-{CODE_LANGUAGE}">{html.escape(code)}</code></pre>'
    )


def render_html(bulletin: BreakingBulletin | Mapping[str, Any]) -> str:
    """Render the bulletin as a self-contained, escaped HTML ``<article>`` fragment."""
    bulletin = _as_bulletin(bulletin)
    esc = html.escape
    lines = [
        f'<article class="breaking-bulletin" data-network="{esc(bulletin.network)}">',
        f"<h1>{esc(_headline(bulletin))}</h1>",
    ]
    if bulletin.summary:
        lines.append(f"<p>{esc(bulletin.summary)}</p>")
    lines.append("<h2>Affected SDK versions</h2>")
    lines.append("<ul>" + "".join(f"<li><code>{esc(v)}</code></li>" for v in bulletin.affected_versions) + "</ul>")
    lines.append("<h2>Affected symbols</h2>")
    lines.append("<ul>" + "".join(f"<li><code>{esc(s)}</code></li>" for s in bulletin.affected_symbols) + "</ul>")
    if bulletin.migrations:
        lines.append("<h2>Migration</h2>")
        for number, migration in enumerate(bulletin.migrations, start=1):
            heading = f"<code>{esc(migration.symbol)}</code>" if migration.symbol else f"Example {number}"
            lines.append('<section class="migration">')
            lines.append(f"<h3>{heading}</h3>")
            if migration.note:
                lines.append(f"<p>{esc(migration.note)}</p>")
            lines.append(_html_code_block("Before", migration.before))
            lines.append(_html_code_block("After", migration.after))
            lines.append("</section>")
    if bulletin.sources:
        lines.append("<h2>Official sources</h2>")
        links = "".join(
            f'<li><a href="{esc(source.url)}" rel="noopener noreferrer">{esc(source.title)}</a></li>'
            for source in bulletin.sources
        )
        lines.append(f"<ul>{links}</ul>")
    lines.append("</article>")
    return "\n".join(lines) + "\n"


_RENDERERS = {"markdown": render_markdown, "discord": render_discord, "html": render_html}


def render_bulletin(bulletin: BreakingBulletin | Mapping[str, Any], fmt: str = "markdown") -> str:
    """Render the bulletin in one of :data:`FORMATS`."""
    renderer = _RENDERERS.get(fmt)
    if renderer is None:
        raise BulletinError(f"fmt: must be one of {', '.join(FORMATS)}")
    return renderer(bulletin)
