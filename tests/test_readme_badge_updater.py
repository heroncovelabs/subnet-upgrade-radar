import json
import xml.etree.ElementTree as ET

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.readme_badge_updater import (
    README_END_MARKER,
    README_START_MARKER,
    SHIELDS_SCHEMA_VERSION,
    Badge,
    badge_markdown,
    build_badge,
    endpoint_payload,
    render_endpoint_json,
    render_svg_badge,
    status_from_changes,
    text_width,
    update_readme,
)

SVG_NS = "{http://www.w3.org/2000/svg}"

BREAKING = MetadataChange(
    kind="call_removed",
    pallet="SubtensorModule",
    item="sudo_set_subnet_emission_weights",
    severity="breaking",
    detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
)
INFO = {"kind": "call_added", "pallet": "Balances", "item": "transfer_all", "severity": "info"}


def test_build_badge_finney_508_compatible():
    assert build_badge(508) == Badge(
        label="Finney spec 508", message="Compatible", color="brightgreen"
    )


@pytest.mark.parametrize(
    ("status", "message", "color"),
    [
        ("compatible", "Compatible", "brightgreen"),
        ("degraded", "Degraded", "yellow"),
        ("incompatible", "Incompatible", "red"),
        ("unknown", "Unknown", "lightgrey"),
        ("  INCOMPATIBLE ", "Incompatible", "red"),
    ],
)
def test_build_badge_statuses(status, message, color):
    badge = build_badge(508, status)
    assert (badge.message, badge.color) == (message, color)


def test_build_badge_custom_network_is_capitalised():
    assert build_badge(12, network=" testnet ").label == "Testnet spec 12"


@pytest.mark.parametrize("version", [-1, True, 508.0, "508", None])
def test_build_badge_rejects_invalid_spec_version(version):
    with pytest.raises(ValueError, match="spec_version"):
        build_badge(version)


def test_build_badge_accepts_spec_version_zero():
    assert build_badge(0).label == "Finney spec 0"


@pytest.mark.parametrize("status", ["", "ok", None])
def test_build_badge_rejects_unknown_status(status):
    with pytest.raises(ValueError, match="unknown status"):
        build_badge(508, status)


@pytest.mark.parametrize("network", ["", "   ", None])
def test_build_badge_rejects_empty_network(network):
    with pytest.raises(ValueError, match="network"):
        build_badge(508, network=network)


def test_status_from_changes():
    assert status_from_changes([]) == "compatible"
    assert status_from_changes([INFO]) == "compatible"
    assert status_from_changes([INFO, BREAKING]) == "incompatible"
    assert status_from_changes([{"severity": " Breaking "}]) == "incompatible"


def test_status_from_changes_rejects_non_mapping():
    with pytest.raises(TypeError):
        status_from_changes(["breaking"])


def test_endpoint_payload_matches_shields_schema():
    assert endpoint_payload(build_badge(508)) == {
        "schemaVersion": SHIELDS_SCHEMA_VERSION,
        "label": "Finney spec 508",
        "message": "Compatible",
        "color": "brightgreen",
        "labelColor": "grey",
    }
    assert SHIELDS_SCHEMA_VERSION == 1


def test_render_endpoint_json_is_stable():
    badge = build_badge(508)
    text = render_endpoint_json(badge)
    assert text == render_endpoint_json(badge)
    assert text.endswith("}\n")
    assert json.loads(text) == endpoint_payload(badge)
    assert text.index('"color"') < text.index('"schemaVersion"')


def test_render_svg_badge_structure():
    badge = build_badge(508)
    svg = render_svg_badge(badge)
    assert svg == render_svg_badge(badge)
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG_NS}svg"
    assert root.get("height") == "20"
    assert root.get("aria-label") == "Finney spec 508: Compatible"
    assert root.find(f"{SVG_NS}title").text == "Finney spec 508: Compatible"
    texts = [t.text for t in root.iter(f"{SVG_NS}text")]
    assert texts == ["Finney spec 508", "Compatible"]
    fills = [r.get("fill") for r in root.iter(f"{SVG_NS}rect")]
    assert "#555" in fills and "#4c1" in fills


def test_render_svg_badge_width_is_sum_of_parts():
    badge = build_badge(508)
    svg = render_svg_badge(badge)
    expected = text_width(badge.label) + text_width(badge.message) + 20
    assert ET.fromstring(svg).get("width") == str(expected)


def test_render_svg_badge_incompatible_colour():
    root = ET.fromstring(render_svg_badge(build_badge(509, "incompatible")))
    assert "#e05d44" in [r.get("fill") for r in root.iter(f"{SVG_NS}rect")]


def test_render_svg_badge_escapes_markup():
    badge = Badge(label='a<b>&"c"', message="x & y", color="#ABC")
    svg = render_svg_badge(badge)
    root = ET.fromstring(svg)
    assert root.get("aria-label") == 'a<b>&"c": x & y'
    assert [t.text for t in root.iter(f"{SVG_NS}text")] == ['a<b>&"c"', "x & y"]
    assert "#abc" in [r.get("fill") for r in root.iter(f"{SVG_NS}rect")]


@pytest.mark.parametrize("color", ["purple-ish", "#12345", "#ggg"])
def test_render_svg_badge_rejects_unknown_colour(color):
    with pytest.raises(ValueError, match="color"):
        render_svg_badge(Badge(label="l", message="m", color=color))


def test_text_width_is_deterministic():
    assert text_width("") == 0
    assert text_width("i") < text_width("a") < text_width("W")
    assert text_width("Finney spec 508") == text_width("Finney spec 508")


def test_badge_markdown():
    badge = build_badge(508)
    assert badge_markdown(badge, "badge.svg") == "![Finney spec 508 | Compatible](badge.svg)"
    assert badge_markdown(badge, " badge.svg ", "https://example.org/radar") == (
        "[![Finney spec 508 | Compatible](badge.svg)](https://example.org/radar)"
    )
    with pytest.raises(ValueError):
        badge_markdown(badge, "  ")


def test_badge_markdown_neutralises_brackets_in_alt_text():
    badge = Badge(label="[x]", message="y", color="red")
    assert badge_markdown(badge, "b.svg") == "![(x) | y](b.svg)"


def test_update_readme_replaces_existing_block():
    readme = (
        "# Project\n"
        f"{README_START_MARKER}\nold badge\n{README_END_MARKER}\n"
        "Body text.\n"
    )
    updated = update_readme(readme, "![new](b.svg)\n")
    assert updated == (
        "# Project\n"
        f"{README_START_MARKER}\n![new](b.svg)\n{README_END_MARKER}\n"
        "Body text.\n"
    )
    assert update_readme(updated, "![new](b.svg)") == updated


def test_update_readme_prepends_when_markers_absent():
    assert update_readme("# Project\n", "![b](b.svg)") == (
        f"{README_START_MARKER}\n![b](b.svg)\n{README_END_MARKER}\n\n# Project\n"
    )
    assert update_readme("", "![b](b.svg)") == (
        f"{README_START_MARKER}\n![b](b.svg)\n{README_END_MARKER}\n"
    )


@pytest.mark.parametrize(
    "readme",
    [
        f"{README_START_MARKER}\nonly start\n",
        f"only end\n{README_END_MARKER}\n",
        f"{README_END_MARKER}\nx\n{README_START_MARKER}\n",
        f"{README_START_MARKER}{README_END_MARKER}{README_START_MARKER}{README_END_MARKER}",
    ],
)
def test_update_readme_rejects_malformed_markers(readme):
    with pytest.raises(ValueError, match="marker"):
        update_readme(readme, "![b](b.svg)")
