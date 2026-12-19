from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET

import pytest

from subnet_upgrade_radar.capability_map.static_site_rss_builder import (
    AUTHOR,
    DEFAULT_SITE_URL,
    ENTRY_ID_PREFIX,
    FEED_ID,
    MapUpdateItem,
    build_capmap_atom_xml,
    build_capmap_rss_xml,
)

ATOM = {"a": "http://www.w3.org/2005/Atom"}
DC_CREATOR = "{http://purl.org/dc/elements/1.1/}creator"
T0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _item(kind="map_update", key="map/2024-06-01", **kw):
    params = {
        "kind": kind,
        "key": key,
        "title": f"{key} title",
        "published": T0,
        "link": f"https://example.com/{key}",
        "summary": "Finney spec 506 coverage.",
        "verified": kind == "benchmark_publication",
    }
    params.update(kw)
    return params


def _mixed():
    return [
        _item("map_update", "map/a", published=T0),
        _item("benchmark_publication", "bench/b", published=T0 + timedelta(hours=1)),
        _item("x_article", "article/c", published=T0 + timedelta(hours=2)),
    ]


def test_atom_feed_structure_and_entries_newest_first():
    root = ET.fromstring(build_capmap_atom_xml(_mixed()))
    assert root.tag == "{http://www.w3.org/2005/Atom}feed"
    assert root.findtext("a:id", namespaces=ATOM) == FEED_ID
    assert root.findtext("a:updated", namespaces=ATOM) == "2024-06-01T14:00:00Z"
    assert root.find("a:link", ATOM).get("href") == DEFAULT_SITE_URL
    assert root.findtext("a:author/a:name", namespaces=ATOM) == AUTHOR
    entries = root.findall("a:entry", ATOM)
    assert [e.find("a:category", ATOM).get("term") for e in entries] == [
        "x_article",
        "benchmark_publication",
        "map_update",
    ]
    assert [e.findtext("a:title", namespaces=ATOM) for e in entries] == [
        "[X Article] article/c title",
        "[Verified benchmark] bench/b title",
        "[Capability Map update] map/a title",
    ]
    first = entries[0]
    assert first.findtext("a:id", namespaces=ATOM) == MapUpdateItem(**_item("x_article", "article/c")).entry_id
    assert first.findtext("a:published", namespaces=ATOM) == "2024-06-01T14:00:00Z"
    assert first.findtext("a:updated", namespaces=ATOM) == "2024-06-01T14:00:00Z"
    assert first.find("a:link", ATOM).get("href") == "https://example.com/article/c"
    assert first.find("a:summary", ATOM).get("type") == "text"
    assert first.findtext("a:summary", namespaces=ATOM) == "Finney spec 506 coverage."


def test_rss_feed_structure_and_items_newest_first():
    text = build_capmap_rss_xml(_mixed())
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>\n')
    root = ET.fromstring(text)
    assert root.tag == "rss" and root.get("version") == "2.0"
    channel = root.find("channel")
    assert channel.findtext("link") == DEFAULT_SITE_URL
    assert channel.findtext("lastBuildDate") == "Sat, 01 Jun 2024 14:00:00 GMT"
    assert channel.findtext(DC_CREATOR) == AUTHOR
    items = channel.findall("item")
    assert [i.findtext("category") for i in items] == ["x_article", "benchmark_publication", "map_update"]
    assert items[0].findtext("pubDate") == "Sat, 01 Jun 2024 14:00:00 GMT"
    assert items[0].findtext("link") == "https://example.com/article/c"
    assert items[0].findtext("description") == "Finney spec 506 coverage."
    assert items[0].find("guid").get("isPermaLink") == "false"
    assert items[0].findtext("guid").startswith(ENTRY_ID_PREFIX)


def test_every_item_is_attributed_only_to_the_ormas_team():
    atom = ET.fromstring(build_capmap_atom_xml(_mixed()))
    names = [e.text for e in atom.iter("{http://www.w3.org/2005/Atom}name")]
    assert names == [AUTHOR] * 4
    rss = ET.fromstring(build_capmap_rss_xml(_mixed()))
    assert [e.text for e in rss.iter(DC_CREATOR)] == [AUTHOR] * 4
    assert rss.find("channel/item/author") is None
    assert AUTHOR == "The Ormas team"


def test_output_is_deterministic_and_input_order_independent():
    items = _mixed()
    for build in (build_capmap_atom_xml, build_capmap_rss_xml):
        first = build(items)
        assert build(items) == first
        assert build(list(reversed(items))) == first
        assert first.endswith("</feed>\n") or first.endswith("</rss>\n")


def test_accepts_dataclass_items_and_mappings_equally():
    as_items = [MapUpdateItem(**params) for params in _mixed()]
    assert build_capmap_atom_xml(as_items) == build_capmap_atom_xml(_mixed())
    assert build_capmap_rss_xml(as_items) == build_capmap_rss_xml(_mixed())


def test_ties_on_published_are_broken_by_entry_id():
    items = [_item("map_update", "map/x"), _item("x_article", "article/y")]
    root = ET.fromstring(build_capmap_rss_xml(items))
    guids = [i.findtext("guid") for i in root.findall("channel/item")]
    assert guids == sorted(guids)


def test_entry_id_depends_only_on_kind_and_key():
    base = MapUpdateItem(**_item())
    reworded = MapUpdateItem(**_item(title="Other", summary="", published=T0 + timedelta(days=3)))
    assert base.entry_id == reworded.entry_id
    assert base.entry_id != MapUpdateItem(**_item(key="map/other")).entry_id
    assert base.entry_id != MapUpdateItem(**_item("x_article")).entry_id


def test_naive_and_offset_datetimes_are_normalised_to_utc():
    offset = timezone(timedelta(hours=2))
    items = [
        _item("map_update", "map/naive", published=datetime(2024, 6, 1, 12, 0)),
        _item("x_article", "article/offset", published=datetime(2024, 6, 1, 15, 30, tzinfo=offset)),
    ]
    root = ET.fromstring(build_capmap_atom_xml(items))
    stamps = [e.findtext("a:published", namespaces=ATOM) for e in root.findall("a:entry", ATOM)]
    assert stamps == ["2024-06-01T13:30:00Z", "2024-06-01T12:00:00Z"]


def test_empty_feeds_are_valid_and_use_fixed_timestamp():
    atom = ET.fromstring(build_capmap_atom_xml([]))
    assert atom.findall("a:entry", ATOM) == []
    assert atom.findtext("a:updated", namespaces=ATOM) == "1970-01-01T00:00:00Z"
    rss = ET.fromstring(build_capmap_rss_xml([]))
    assert rss.findall("channel/item") == []
    assert rss.findtext("channel/lastBuildDate") == "Thu, 01 Jan 1970 00:00:00 GMT"


def test_special_characters_are_escaped_and_invalid_xml_stripped():
    items = [_item(title="<b>A & B</b>\x00", summary="  x < y \x0b ", link="https://example.com/?a=1&b=2")]
    for build in (build_capmap_atom_xml, build_capmap_rss_xml):
        text = build(items)
        assert "<b>" not in text and "\x00" not in text and "\x0b" not in text
        root = ET.fromstring(text)
        titles = [e.text for e in root.iter() if e.tag.endswith("title") and e.text.startswith("[")]
        assert titles == ["[Capability Map update] <b>A & B</b>"]
    rss = ET.fromstring(build_capmap_rss_xml(items))
    assert rss.findtext("channel/item/description") == "x < y"
    assert rss.findtext("channel/item/link") == "https://example.com/?a=1&b=2"


def test_blank_summary_is_omitted():
    items = [_item(summary="   ")]
    assert ET.fromstring(build_capmap_atom_xml(items)).find("a:entry/a:summary", ATOM) is None
    assert ET.fromstring(build_capmap_rss_xml(items)).find("channel/item/description") is None


def test_custom_site_url():
    url = "https://capmap.example.net/"
    assert ET.fromstring(build_capmap_atom_xml([], site_url=url)).find("a:link", ATOM).get("href") == url
    assert ET.fromstring(build_capmap_rss_xml([], site_url=url)).findtext("channel/link") == url


@pytest.mark.parametrize("site_url", ["", "ftp://example.com/", "/relative/", "https://a b/"])
def test_invalid_site_url_rejected(site_url):
    with pytest.raises(ValueError, match="site_url"):
        build_capmap_atom_xml([], site_url=site_url)
    with pytest.raises(ValueError, match="site_url"):
        build_capmap_rss_xml([], site_url=site_url)


def test_unverified_benchmark_publication_rejected():
    with pytest.raises(ValueError, match="verified"):
        build_capmap_rss_xml([_item("benchmark_publication", "bench/x", verified=False)])


def test_other_authors_rejected():
    with pytest.raises(ValueError, match="author"):
        MapUpdateItem(**_item(author="Someone Else"))
    with pytest.raises(ValueError, match="author"):
        MapUpdateItem(**_item(author="the ormas team"))
    assert MapUpdateItem(**_item(author=AUTHOR)).author == AUTHOR


def test_duplicate_items_rejected():
    items = [_item(), _item(title="Reworded")]
    with pytest.raises(ValueError, match="duplicate"):
        build_capmap_atom_xml(items)


@pytest.mark.parametrize(
    ("override", "error", "message"),
    [
        ({"kind": "rfc_opened"}, ValueError, "kind"),
        ({"key": "  "}, ValueError, "key"),
        ({"title": ""}, ValueError, "title"),
        ({"link": "example.com/x"}, ValueError, "link"),
        ({"link": "https://example.com/a b"}, ValueError, "link"),
        ({"title": 3}, TypeError, "title"),
        ({"verified": "yes"}, TypeError, "verified"),
        ({"published": "2024-06-01"}, TypeError, "published"),
    ],
)
def test_invalid_items_rejected(override, error, message):
    with pytest.raises(error, match=message):
        MapUpdateItem(**_item(**override))


def test_unknown_item_type_rejected():
    with pytest.raises(TypeError, match="MapUpdateItem"):
        build_capmap_atom_xml(["not an item"])
