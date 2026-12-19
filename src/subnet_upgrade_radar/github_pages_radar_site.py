"""Deployable static Upgrade Radar site for GitHub Pages (stdlib only).

:func:`build_radar_site` turns runtime upgrade advisories (``UpgradeAdvisory``
objects or mappings accepted by :mod:`subnet_upgrade_radar.rss_atom_feed`) into
a mapping of site-relative paths to file contents:

* ``index.html``: overview listing every advisory, newest first.
* ``bulletins/<network>-<spec_version>.html``: one page per advisory.
* ``feed.xml`` (RSS 2.0) and ``atom.xml`` (Atom 1.0).
* ``api/advisories.json``: machine-readable copy of the advisories.
* ``.nojekyll``: disables Jekyll processing on GitHub Pages.
* ``manifest.sha256``: ``sha256sum``-compatible digests of every other file.

HTML pages use relative links only, so the site works from a project subpath;
``base_url`` is used for the absolute links that feeds and the JSON API need.
No wall-clock or random input is used: the caller supplies ``generated_at``
and repeated builds of the same advisories are byte-identical.
:func:`write_radar_site` writes the files into an empty (or new) directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import replace
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from .feed_atom import _utc, format_rfc3339
from .rss_atom_feed import (
    UpgradeAdvisory,
    _ordered,
    render_advisory_atom,
    render_advisory_rss,
)

__all__ = ["MANIFEST_PATH", "bulletin_path", "build_radar_site", "write_radar_site"]

DEFAULT_TITLE = "Bittensor Upgrade Radar"
MANIFEST_PATH = "manifest.sha256"
API_SCHEMA_VERSION = 1

_SLUG_INVALID = re.compile(r"[^a-z0-9]+")
_SAFE_LINK = re.compile(r"^https?://", re.IGNORECASE)

_STYLE = """\
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;max-width:960px;\
padding:1.5rem;color:#1f2328;background:#fff}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}
.badge{display:inline-block;padding:.1rem .5rem;border-radius:1rem;color:#fff;font-weight:600}
.badge-breaking{background:#cf222e}.badge-info{background:#0969da}"""


def bulletin_path(advisory: UpgradeAdvisory) -> str:
    """Return the site-relative path of an advisory's bulletin page."""
    network = _SLUG_INVALID.sub("-", advisory.network.strip().lower()).strip("-") or "network"
    return f"bulletins/{network}-{advisory.spec_version}.html"


def _normalise_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not _SAFE_LINK.match(base_url.strip()):
        raise ValueError("base_url must be an absolute http(s) URL")
    return base_url.strip().rstrip("/") + "/"


def _badge(severity: str) -> str:
    label = "Breaking" if severity == "breaking" else "Info"
    return f'<span class="badge badge-{severity}">{label}</span>'


def _page(title: str, body: list[str], *, root: str) -> str:
    safe_title = escape(title)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{safe_title}</title>",
        f'<link rel="alternate" type="application/rss+xml" href="{root}feed.xml">',
        f'<link rel="alternate" type="application/atom+xml" href="{root}atom.xml">',
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        *body,
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def _render_index(
    records: list[tuple[str, UpgradeAdvisory]], title: str, generated_at: str
) -> str:
    breaking = sum(1 for _, adv in records if adv.severity == "breaking")
    body = [
        f"<h1>{escape(title)}</h1>",
        f"<p>Updated: {generated_at} &middot; {len(records)} advisories, "
        f"{breaking} breaking</p>",
        '<p><a href="feed.xml">RSS</a> &middot; <a href="atom.xml">Atom</a> &middot; '
        '<a href="api/advisories.json">JSON API</a></p>',
    ]
    if not records:
        body.append("<p>No advisories published.</p>")
        return _page(title, body, root="")
    body += [
        "<table>",
        "<thead><tr><th>Published</th><th>Network</th><th>Spec version</th>"
        "<th>Severity</th><th>Advisory</th></tr></thead>",
        "<tbody>",
    ]
    for _, adv in records:
        body.append(
            f"<tr><td>{format_rfc3339(adv.published)}</td><td>{escape(adv.network)}</td>"
            f"<td>{adv.spec_version}</td><td>{_badge(adv.severity)}</td>"
            f'<td><a href="{bulletin_path(adv)}">{escape(adv.title.strip())}</a></td></tr>'
        )
    body += ["</tbody>", "</table>"]
    return _page(title, body, root="")


def _render_bulletin(guid: str, adv: UpgradeAdvisory, site_title: str) -> str:
    body = [
        f'<p><a href="../index.html">{escape(site_title)}</a></p>',
        f"<h1>{escape(adv.title.strip())}</h1>",
        f"<p>{_badge(adv.severity)} Network: {escape(adv.network)} &middot; "
        f"Spec version: {adv.spec_version} &middot; "
        f"Published: {format_rfc3339(adv.published)}</p>",
    ]
    if adv.summary:
        body.append(f"<p>{escape(adv.summary)}</p>")
    if _SAFE_LINK.match(adv.link):
        body.append(f'<p>Source: <a href="{escape(adv.link)}">{escape(adv.link)}</a></p>')
    body.append(f"<p>ID: <code>{escape(guid)}</code></p>")
    return _page(f"{adv.title.strip()} - {site_title}", body, root="../")


def _render_api(
    records: list[tuple[str, UpgradeAdvisory]], base_url: str, title: str, generated_at: str
) -> str:
    payload = {
        "schema_version": API_SCHEMA_VERSION,
        "title": title,
        "base_url": base_url,
        "generated_at": generated_at,
        "counts": {
            "total": len(records),
            "breaking": sum(1 for _, adv in records if adv.severity == "breaking"),
        },
        "advisories": [
            {
                "id": guid,
                "network": adv.network,
                "spec_version": adv.spec_version,
                "severity": adv.severity,
                "title": adv.title.strip(),
                "summary": adv.summary,
                "published": format_rfc3339(adv.published),
                "source_link": adv.link or None,
                "bulletin_url": base_url + bulletin_path(adv),
            }
            for guid, adv in records
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _render_manifest(files: dict[str, str]) -> str:
    lines = [
        f"{hashlib.sha256(content.encode('utf-8')).hexdigest()}  {path}"
        for path, content in sorted(files.items())
    ]
    return "".join(line + "\n" for line in lines)


def build_radar_site(
    advisories: Iterable[Any],
    *,
    base_url: str,
    generated_at: datetime,
    title: str = DEFAULT_TITLE,
) -> dict[str, str]:
    """Build every site file and return a ``{relative_path: content}`` mapping.

    Raises ValueError for a non-http(s) ``base_url``, a blank ``title``, duplicate
    advisories or two advisories that map to the same bulletin page, and
    TypeError/ValueError for malformed advisories or a non-datetime ``generated_at``.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-blank string")
    title = title.strip()
    root = _normalise_base_url(base_url)
    updated = _utc(generated_at, "generated_at")
    stamp = format_rfc3339(updated)
    records = _ordered(advisories)

    bulletins: dict[str, str] = {}
    feed_advisories: list[UpgradeAdvisory] = []
    for guid, adv in records:
        path = bulletin_path(adv)
        if path in bulletins:
            raise ValueError(f"advisories collide on bulletin page {path}")
        bulletins[path] = _render_bulletin(guid, adv, title)
        # Feed items point at the hosted bulletin; the source link stays on the page.
        feed_advisories.append(replace(adv, link=root + path))

    description = f"Runtime upgrade advisories published by {title}."
    files = {
        ".nojekyll": "",
        "index.html": _render_index(records, title, stamp),
        **bulletins,
        "feed.xml": render_advisory_rss(
            feed_advisories, title=title, link=root, description=description, updated=updated
        ),
        "atom.xml": render_advisory_atom(
            feed_advisories, feed_id=root + "atom.xml", title=title, link=root, updated=updated
        ),
        "api/advisories.json": _render_api(records, root, title, stamp),
    }
    files[MANIFEST_PATH] = _render_manifest(files)
    return dict(sorted(files.items()))


def write_radar_site(
    advisories: Iterable[Any],
    output_dir: str | Path,
    *,
    base_url: str,
    generated_at: datetime,
    title: str = DEFAULT_TITLE,
) -> list[Path]:
    """Build the site into ``output_dir`` and return the written paths, sorted.

    ``output_dir`` must not exist yet or be an empty directory, so the manifest
    always describes the complete deployed tree. Nothing is written when the
    build fails.
    """
    files = build_radar_site(
        advisories, base_url=base_url, generated_at=generated_at, title=title
    )
    directory = Path(output_dir)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"output_dir must be an empty directory: {directory}")
    written = []
    for relative, content in files.items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        written.append(target)
    return written
