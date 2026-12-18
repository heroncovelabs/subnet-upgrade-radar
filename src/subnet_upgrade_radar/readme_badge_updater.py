"""README compatibility badges for runtime upgrades (stdlib only).

A badge pairs a label such as ``Finney spec 508`` with a status message such
as ``Compatible``. This module renders that pair two ways:

* :func:`render_endpoint_json` produces a shields.io *endpoint* document
  (``https://shields.io/badges/endpoint-badge``) to be hosted as JSON.
* :func:`render_svg_badge` produces a standalone flat-style SVG that needs no
  external service.

:func:`update_readme` replaces the badge between marker comments in README
text. Everything is pure and deterministic; no network or filesystem I/O.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping
from xml.sax.saxutils import escape

from .diff import MetadataChange

SHIELDS_SCHEMA_VERSION = 1
DEFAULT_NETWORK = "finney"

STATUS_COMPATIBLE = "compatible"
STATUS_DEGRADED = "degraded"
STATUS_INCOMPATIBLE = "incompatible"
STATUS_UNKNOWN = "unknown"

# status -> (message, shields.io named colour)
_STATUSES: dict[str, tuple[str, str]] = {
    STATUS_COMPATIBLE: ("Compatible", "brightgreen"),
    STATUS_DEGRADED: ("Degraded", "yellow"),
    STATUS_INCOMPATIBLE: ("Incompatible", "red"),
    STATUS_UNKNOWN: ("Unknown", "lightgrey"),
}

# shields.io named colours -> hex, used for the standalone SVG.
_COLOR_HEX = {
    "brightgreen": "#4c1",
    "green": "#97ca00",
    "yellow": "#dfb317",
    "orange": "#fe7d37",
    "red": "#e05d44",
    "blue": "#007ec6",
    "grey": "#555",
    "lightgrey": "#9f9f9f",
}
LABEL_COLOR = "grey"

# Approximate advance widths (px) for 11px Verdana; other characters use the default.
_NARROW_CHARS = frozenset("fijlrtI|!.,:;'() ")
_WIDE_CHARS = frozenset("mwMW@%")
_CHAR_WIDTH = 7
_NARROW_WIDTH = 4
_WIDE_WIDTH = 10
_HORIZONTAL_PADDING = 10

README_START_MARKER = "<!-- subnet-upgrade-radar:badge:start -->"
README_END_MARKER = "<!-- subnet-upgrade-radar:badge:end -->"


@dataclass(frozen=True)
class Badge:
    """A rendered-ready badge: left ``label``, right ``message`` and its ``color``."""

    label: str
    message: str
    color: str


def _spec_version(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("spec_version must be a non-negative integer")
    return value


def _color_hex(color: str) -> str:
    if color in _COLOR_HEX:
        return _COLOR_HEX[color]
    raw = color[1:] if color.startswith("#") else color
    if len(raw) in (3, 6) and all(c in "0123456789abcdefABCDEF" for c in raw):
        return "#" + raw.lower()
    raise ValueError(f"unsupported badge color {color!r}")


def status_from_changes(changes: Iterable[MetadataChange | Mapping[str, Any]]) -> str:
    """Return ``incompatible`` if any change is breaking, else ``compatible``."""
    for change in changes:
        fields = asdict(change) if isinstance(change, MetadataChange) else change
        if not isinstance(fields, Mapping):
            raise TypeError("each change must be a MetadataChange or a mapping")
        if str(fields.get("severity", "")).strip().lower() == "breaking":
            return STATUS_INCOMPATIBLE
    return STATUS_COMPATIBLE


def build_badge(
    spec_version: int,
    status: str = STATUS_COMPATIBLE,
    network: str = DEFAULT_NETWORK,
) -> Badge:
    """Build the badge for ``network`` at ``spec_version`` with the given ``status``.

    >>> build_badge(508)
    Badge(label='Finney spec 508', message='Compatible', color='brightgreen')
    """
    version = _spec_version(spec_version)
    key = status.strip().lower() if isinstance(status, str) else ""
    if key not in _STATUSES:
        raise ValueError(f"unknown status {status!r}; expected one of {sorted(_STATUSES)}")
    name = network.strip() if isinstance(network, str) else ""
    if not name:
        raise ValueError("network must be a non-empty string")
    message, color = _STATUSES[key]
    return Badge(label=f"{name[0].upper()}{name[1:]} spec {version}", message=message, color=color)


def endpoint_payload(badge: Badge) -> dict[str, Any]:
    """Return the shields.io endpoint document for ``badge``."""
    return {
        "schemaVersion": SHIELDS_SCHEMA_VERSION,
        "label": badge.label,
        "message": badge.message,
        "color": badge.color,
        "labelColor": LABEL_COLOR,
    }


def render_endpoint_json(badge: Badge) -> str:
    """Serialize :func:`endpoint_payload` as stable, newline-terminated JSON."""
    return json.dumps(endpoint_payload(badge), indent=2, sort_keys=True) + "\n"


def text_width(text: str) -> int:
    """Return the deterministic approximate pixel width of ``text``."""
    width = 0
    for char in text:
        if char in _NARROW_CHARS:
            width += _NARROW_WIDTH
        elif char in _WIDE_CHARS:
            width += _WIDE_WIDTH
        else:
            width += _CHAR_WIDTH
    return width


def render_svg_badge(badge: Badge) -> str:
    """Render ``badge`` as a standalone flat-style SVG document."""
    label_w = text_width(badge.label) + _HORIZONTAL_PADDING
    message_w = text_width(badge.message) + _HORIZONTAL_PADDING
    total_w = label_w + message_w
    label = escape(badge.label)
    message = escape(badge.message)
    raw_title = f"{badge.label}: {badge.message}"
    title = escape(raw_title)
    aria_label = escape(raw_title, {'"': "&quot;"})
    label_fill = _color_hex(LABEL_COLOR)
    message_fill = _color_hex(badge.color)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
        f'role="img" aria-label="{aria_label}">\n'
        f"  <title>{title}</title>\n"
        f'  <linearGradient id="s" x2="0" y2="100%">\n'
        f'    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>\n'
        f'    <stop offset="1" stop-opacity=".1"/>\n'
        f"  </linearGradient>\n"
        f'  <clipPath id="r"><rect width="{total_w}" height="20" rx="3" fill="#fff"/></clipPath>\n'
        f'  <g clip-path="url(#r)">\n'
        f'    <rect width="{label_w}" height="20" fill="{label_fill}"/>\n'
        f'    <rect x="{label_w}" width="{message_w}" height="20" fill="{message_fill}"/>\n'
        f'    <rect width="{total_w}" height="20" fill="url(#s)"/>\n'
        f"  </g>\n"
        f'  <g fill="#fff" text-anchor="middle" '
        f'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">\n'
        f'    <text x="{label_w / 2:g}" y="14">{label}</text>\n'
        f'    <text x="{label_w + message_w / 2:g}" y="14">{message}</text>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def badge_markdown(badge: Badge, image_url: str, link_url: str | None = None) -> str:
    """Return a Markdown image (optionally linked) for ``badge`` hosted at ``image_url``."""
    if not image_url.strip():
        raise ValueError("image_url must be a non-empty string")
    alt = f"{badge.label} | {badge.message}".replace("[", "(").replace("]", ")")
    image = f"![{alt}]({image_url.strip()})"
    return f"[{image}]({link_url.strip()})" if link_url and link_url.strip() else image


def update_readme(readme: str, markdown: str) -> str:
    """Replace the content between the badge markers in ``readme`` with ``markdown``.

    If the markers are absent, the marked badge block is prepended to the README.
    Raises :class:`ValueError` if the markers are unbalanced or out of order.
    """
    block = f"{README_START_MARKER}\n{markdown.strip()}\n{README_END_MARKER}"
    starts = readme.count(README_START_MARKER)
    ends = readme.count(README_END_MARKER)
    if starts == 0 and ends == 0:
        return f"{block}\n\n{readme}" if readme else f"{block}\n"
    if starts != 1 or ends != 1:
        raise ValueError("README must contain exactly one pair of badge markers")
    start = readme.index(README_START_MARKER)
    end = readme.index(README_END_MARKER)
    if end < start:
        raise ValueError("README badge end marker precedes start marker")
    return readme[:start] + block + readme[end + len(README_END_MARKER):]
