from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET

import pytest

from subnet_upgrade_radar.capability_map.changelog_feed import (
    GUID_PREFIX,
    KINDS,
    ChangelogEvent,
    changelog_guid,
    render_changelog_atom,
    render_changelog_rss,
    select_changelog_events,
)

ATOM = {"a": "http://www.w3.org/2005/Atom"}
T0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _ev(kind="capability_verified", key="cap/text-generation", **kw):
    params = {
        "kind": kind,
        "key": key,
        "title": f"{key} event",
        "occurred": T0,
        "summary": "Verified on Finney spec 506.",
        "link": f"https://example.com/{key}",
    }
    params.update(kw)
    return params


def _mixed():
    return [
        _ev("capability_verified", "cap/a", occurred=T0),
        _ev("integration_reproduced", "int/b", occurred=T0 + timedelta(hours=1)),
        _ev("rfc_opened", "rfc/c", occurred=T0 + timedelta(hours=2)),
    ]


def _rss(events, **kw):
    params = {"title": "Capability map", "link": "https://example.com/", "description": "Changelog"}
    params.update(kw)
    return render_changelog_rss(events, **params)


def _atom(events, **kw):
    params = {"feed_id": "urn:test:capmap", "title": "Capability map"}
    params.update(kw)
    return render_changelog_atom(events, **params)


def test_rss_lists_all_kinds_newest_first():
    root = ET.fromstring(_rss(_mixed()))
    assert root.tag == "rss" and root.get("version") == "2.0"
    items = root.findall("channel/item")
    assert [i.findtext("category") for i in items] == ["rfc_opened", "integration_reproduced", "capability_verified"]
    assert [i.findtext("title") for i in items] == [
        "[New RFC] rfc/c event",
        "[Reproduced integration] int/b event",
        "[Verified capability] cap/a event",
    ]
    assert items[0].findtext("link") == "https://example.com/rfc/c"
    assert items[0].findtext("pubDate") == "Sat, 01 Jun 2024 14:00:00 GMT"
    assert items[0].find("guid").get("isPermaLink") == "false"
    assert root.findtext("channel/lastBuildDate") == "Sat, 01 Jun 2024 14:00:00 GMT"


def test_atom_structure_and_entries():
    root = ET.fromstring(_atom(_mixed(), link="https://example.com/"))
    assert root.tag == "{http://www.w3.org/2005/Atom}feed"
    assert root.findtext("a:id", namespaces=ATOM) == "urn:test:capmap"
    assert root.findtext("a:updated", namespaces=ATOM) == "2024-06-01T14:00:00Z"
    assert root.find("a:link", ATOM).get("href") == "https://example.com/"
    entries = root.findall("a:entry", ATOM)
    assert [e.find("a:category", ATOM).get("term") for e in entries] == list(reversed(KINDS))
    first = entries[0]
    assert first.findtext("a:id", namespaces=ATOM) == changelog_guid(_ev("rfc_opened", "rfc/c"))
    assert first.findtext("a:published", namespaces=ATOM) == "2024-06-01T14:00:00Z"
    assert first.find("a:summary", ATOM).get("type") == "text"


def test_renders_are_byte_identical_regardless_of_input_order():
    events = _mixed()
    assert _rss(events) == _rss(list(reversed(events)))
    assert _atom(events) == _atom(list(reversed(events)))
    assert _rss(events).endswith("</rss>\n")
    assert _atom(events).endswith("</feed>\n")


def test_guid_is_stable_across_rewording_and_depends_on_kind_and_key():
    base = changelog_guid(_ev())
    assert base.startswith(GUID_PREFIX)
    assert changelog_guid(_ev(title="Renamed", summary="Other", occurred=T0 + timedelta(days=1))) == base
    assert changelog_guid(_ev(kind="rfc_opened")) != base
    assert changelog_guid(_ev(key="cap/other")) != base
    assert changelog_guid(_ev(guid="custom")) != base
    assert changelog_guid(ChangelogEvent(**_ev())) == base


def test_ties_broken_by_guid():
    events = [_ev(key=f"cap/{n}") for n in range(5)]
    guids = [guid for guid, _ in select_changelog_events(events)]
    assert guids == sorted(guids)


def test_since_keeps_only_strictly_newer_events():
    records = select_changelog_events(_mixed(), since=T0 + timedelta(hours=1))
    assert [ev.key for _, ev in records] == ["rfc/c"]
    naive_since = datetime(2024, 6, 1, 12, 0, 0)
    assert len(select_changelog_events(_mixed(), since=naive_since)) == 2


def test_limit_caps_items():
    root = ET.fromstring(_rss(_mixed(), limit=2))
    assert len(root.findall("channel/item")) == 2
    assert select_changelog_events(_mixed(), limit=0) == []


@pytest.mark.parametrize("limit, exc", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_limit(limit, exc):
    with pytest.raises(exc):
        select_changelog_events(_mixed(), limit=limit)


def test_empty_feed_requires_updated():
    with pytest.raises(ValueError, match="updated"):
        _rss([])
    with pytest.raises(ValueError, match="updated"):
        _atom(_mixed(), since=T0 + timedelta(days=1))
    root = ET.fromstring(_atom([], updated=T0))
    assert root.findall("a:entry", ATOM) == []
    assert root.findtext("a:updated", namespaces=ATOM) == "2024-06-01T12:00:00Z"
    assert ET.fromstring(_rss([], updated=T0)).findall("channel/item") == []


def test_explicit_updated_overrides_default():
    later = T0 + timedelta(days=3)
    assert ET.fromstring(_rss(_mixed(), updated=later)).findtext("channel/lastBuildDate") == "Tue, 04 Jun 2024 12:00:00 GMT"


def test_non_utc_and_naive_datetimes_normalised():
    plus2 = timezone(timedelta(hours=2))
    ev = ChangelogEvent(**_ev(occurred=datetime(2024, 6, 1, 14, 0, tzinfo=plus2)))
    assert ev.occurred == T0 and ev.occurred.tzinfo == timezone.utc
    naive = ChangelogEvent(**_ev(occurred=datetime(2024, 6, 1, 12, 0)))
    assert naive.occurred == T0


def test_optional_fields_omitted_when_empty():
    rss = _rss([_ev(summary="", link="")])
    item = ET.fromstring(rss).find("channel/item")
    assert item.find("link") is None and item.find("description") is None
    entry = ET.fromstring(_atom([_ev(summary="", link="")])).find("a:entry", ATOM)
    assert entry.find("a:link", ATOM) is None and entry.find("a:summary", ATOM) is None
    assert ET.fromstring(_atom([_ev()])).find("a:link", ATOM) is None


def test_text_is_escaped_and_control_chars_removed():
    ev = _ev(title="A <b> & \"c\"\x01", summary="x < y & z", link="https://e.com/?a=1&b=2")
    for doc in (_rss([ev]), _atom([ev])):
        assert "\x01" not in doc and "<b>" not in doc
    item = ET.fromstring(_rss([ev])).find("channel/item")
    assert item.findtext("title") == '[Verified capability] A <b> & "c"'
    assert item.findtext("description") == "x < y & z"
    entry = ET.fromstring(_atom([ev])).find("a:entry", ATOM)
    assert entry.find("a:link", ATOM).get("href") == "https://e.com/?a=1&b=2"


def test_duplicate_guids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        _rss([_ev(), _ev(title="Same key, new wording")])
    with pytest.raises(ValueError, match="duplicate"):
        _atom([_ev(key="x", guid="g"), _ev(kind="rfc_opened", key="y", guid="g")])


@pytest.mark.parametrize(
    "override, exc",
    [
        ({"kind": "capability_removed"}, ValueError),
        ({"key": "  "}, ValueError),
        ({"title": ""}, ValueError),
        ({"title": 5}, TypeError),
        ({"occurred": "2024-06-01"}, TypeError),
    ],
)
def test_invalid_events_rejected(override, exc):
    with pytest.raises(exc):
        ChangelogEvent(**_ev(**override))


def test_non_mapping_event_rejected():
    with pytest.raises(TypeError):
        _rss([("capability_verified", "cap/a")])
    with pytest.raises(TypeError):
        _rss([_ev(unknown_field=1)])


def test_accepts_dataclass_and_generator_inputs():
    events = (ChangelogEvent(**e) for e in _mixed())
    assert _rss(events) == _rss(_mixed())
