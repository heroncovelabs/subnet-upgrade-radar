from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET

import pytest

from subnet_upgrade_radar.rss_atom_feed import (
    GUID_PREFIX,
    UpgradeAdvisory,
    advisory_guid,
    render_advisory_atom,
    render_advisory_rss,
)

ATOM = {"a": "http://www.w3.org/2005/Atom"}
T0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _adv(spec_version=506, **kw):
    params = {
        "spec_version": spec_version,
        "title": f"Finney runtime {spec_version}",
        "published": T0,
        "summary": "SubtensorModule.SubnetEmissionWeights changed to Vec<u64>.",
        "link": f"https://example.com/finney/{spec_version}",
    }
    params.update(kw)
    return params


def _rss(advisories, **kw):
    params = {"title": "Finney advisories", "link": "https://example.com/", "description": "Runtime upgrades"}
    params.update(kw)
    return render_advisory_rss(advisories, **params)


def _atom(advisories, **kw):
    params = {"feed_id": "urn:test:finney", "title": "Finney advisories"}
    params.update(kw)
    return render_advisory_atom(advisories, **params)


def _parse(xml_text):
    return ET.fromstring(xml_text.encode("utf-8"))


def test_rss_happy_path():
    root = _parse(_rss([_adv(severity="breaking")]))
    assert root.tag == "rss" and root.get("version") == "2.0"
    channel = root.find("channel")
    assert channel.findtext("title") == "Finney advisories"
    assert channel.findtext("link") == "https://example.com/"
    assert channel.findtext("description") == "Runtime upgrades"
    assert channel.findtext("lastBuildDate") == "Sat, 01 Jun 2024 12:00:00 GMT"
    item = channel.find("item")
    assert item.findtext("title") == "[BREAKING] Finney runtime 506"
    assert item.findtext("link") == "https://example.com/finney/506"
    assert item.findtext("description") == "SubtensorModule.SubnetEmissionWeights changed to Vec<u64>."
    assert item.findtext("pubDate") == "Sat, 01 Jun 2024 12:00:00 GMT"
    guid = item.find("guid")
    assert guid.get("isPermaLink") == "false"
    assert guid.text == advisory_guid(_adv())
    assert [c.text for c in item.findall("category")] == ["breaking", "finney"]


def test_atom_happy_path():
    root = _parse(_atom([_adv()], link="https://example.com/"))
    assert root.tag == "{http://www.w3.org/2005/Atom}feed"
    assert root.findtext("a:id", namespaces=ATOM) == "urn:test:finney"
    assert root.findtext("a:updated", namespaces=ATOM) == "2024-06-01T12:00:00Z"
    assert root.find("a:link", ATOM).get("href") == "https://example.com/"
    assert root.findtext("a:author/a:name", namespaces=ATOM) == "subnet-upgrade-radar"
    entry = root.find("a:entry", ATOM)
    assert entry.findtext("a:id", namespaces=ATOM) == advisory_guid(_adv())
    assert entry.findtext("a:title", namespaces=ATOM) == "Finney runtime 506"
    assert entry.findtext("a:published", namespaces=ATOM) == "2024-06-01T12:00:00Z"
    assert entry.find("a:link", ATOM).get("href") == "https://example.com/finney/506"
    assert entry.find("a:summary", ATOM).get("type") == "text"
    assert [c.get("term") for c in entry.findall("a:category", ATOM)] == ["info", "finney"]


def test_renders_are_byte_identical_and_order_independent():
    advisories = [_adv(505, published=T0), _adv(506, published=T0 + timedelta(days=1))]
    assert _rss(advisories) == _rss(list(reversed(advisories)))
    assert _atom(advisories) == _atom(list(reversed(advisories)))


def test_items_newest_first_with_guid_tiebreak():
    advisories = [
        _adv(505, published=T0 - timedelta(days=1)),
        _adv(507, published=T0),
        _adv(506, published=T0),
    ]
    channel = _parse(_rss(advisories)).find("channel")
    guids = [item.findtext("guid") for item in channel.findall("item")]
    tied = sorted([advisory_guid(advisories[1]), advisory_guid(advisories[2])])
    assert guids == tied + [advisory_guid(advisories[0])]
    assert channel.findtext("lastBuildDate") == "Sat, 01 Jun 2024 12:00:00 GMT"


def test_guid_stable_across_wording_changes():
    base = advisory_guid(_adv())
    assert base.startswith(GUID_PREFIX)
    assert advisory_guid(_adv(title="Edited", summary="", link="")) == base
    assert advisory_guid(_adv(published=T0 + timedelta(hours=1))) == base
    assert advisory_guid(_adv(network=" FINNEY ")) == base
    assert advisory_guid(_adv(507)) != base
    assert advisory_guid(_adv(network="testnet")) != base
    assert advisory_guid(_adv(guid="custom")) != base


def test_guid_is_pinned_sha256_of_network_and_spec_version():
    # sha256("finney|506"); pinned so a refactor cannot silently re-key feeds.
    assert advisory_guid(_adv()) == (
        GUID_PREFIX + "7034724ffcb7bfae44683a03fc8c865356839ffdb4a6e82adfd8945269df1004"
    )


def test_xml_escaping_and_control_characters():
    nasty = _adv(
        title='<script>alert("x")</script> & co',
        summary="a < b && c > d\x00\x1b",
        link="https://example.com/?a=1&b=2",
        network="fin'ney",
    )
    rss = _rss([nasty], title="A & B", description="<desc>")
    atom = _atom([nasty], title="A & B", link="https://example.com/?x=1&y=2")
    assert "<script>" not in rss and "<script>" not in atom
    assert "\x00" not in rss and "\x1b" not in atom
    item = _parse(rss).find("channel/item")
    assert item.findtext("title") == '<script>alert("x")</script> & co'
    assert item.findtext("description") == "a < b && c > d"
    assert item.findtext("link") == "https://example.com/?a=1&b=2"
    assert _parse(rss).findtext("channel/title") == "A & B"
    root = _parse(atom)
    assert root.find("a:link", ATOM).get("href") == "https://example.com/?x=1&y=2"
    entry = root.find("a:entry", ATOM)
    assert entry.findtext("a:title", namespaces=ATOM) == '<script>alert("x")</script> & co'
    assert [c.get("term") for c in entry.findall("a:category", ATOM)] == ["info", "fin'ney"]


def test_optional_fields_omitted():
    advisory = _adv(summary="", link="")
    item = _parse(_rss([advisory])).find("channel/item")
    assert item.find("link") is None and item.find("description") is None
    root = _parse(_atom([advisory]))
    entry = root.find("a:entry", ATOM)
    assert entry.find("a:link", ATOM) is None and entry.find("a:summary", ATOM) is None
    assert root.find("a:link", ATOM) is None


def test_naive_and_offset_datetimes_normalized_to_utc():
    offset = datetime(2024, 6, 1, 14, 0, tzinfo=timezone(timedelta(hours=2)))
    naive = datetime(2024, 6, 1, 12, 0)
    for published in (offset, naive):
        adv = UpgradeAdvisory(spec_version=506, title="t", published=published)
        assert adv.published == T0
        assert adv.published.tzinfo == timezone.utc
    entry = _parse(_atom([_adv(published=offset)])).find("a:entry", ATOM)
    assert entry.findtext("a:updated", namespaces=ATOM) == "2024-06-01T12:00:00Z"


def test_explicit_updated_overrides_default():
    later = T0 + timedelta(days=3)
    assert "<lastBuildDate>Tue, 04 Jun 2024 12:00:00 GMT</lastBuildDate>" in _rss([_adv()], updated=later)
    assert "<updated>2024-06-04T12:00:00Z</updated>" in _atom([_adv()], updated=later)


def test_empty_feeds_require_updated():
    with pytest.raises(ValueError):
        _rss([])
    with pytest.raises(ValueError):
        _atom([])
    assert _parse(_rss([], updated=T0)).find("channel/item") is None
    assert _parse(_atom([], updated=T0)).find("a:entry", ATOM) is None


def test_accepts_dataclass_and_mapping_equally():
    advisory = UpgradeAdvisory(**_adv())
    assert _rss([advisory]) == _rss([_adv()])
    assert _atom([advisory]) == _atom([_adv()])


def test_output_format():
    text = _rss([_adv()])
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>\n')
    assert text.endswith("</rss>\n")
    assert "\r" not in text
    assert _atom([_adv()]).endswith("</feed>\n")


def test_duplicate_guids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        _rss([_adv(title="a"), _adv(title="b")])
    with pytest.raises(ValueError, match="duplicate"):
        _atom([_adv(505, guid="x"), _adv(506, guid="x")])


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"spec_version": -1}, ValueError),
        ({"spec_version": True}, TypeError),
        ({"spec_version": "506"}, TypeError),
        ({"title": "   "}, ValueError),
        ({"title": None}, TypeError),
        ({"severity": "critical"}, ValueError),
        ({"network": ""}, ValueError),
        ({"published": "2024-06-01"}, TypeError),
        ({"unknown": 1}, TypeError),
    ],
)
def test_invalid_advisories_rejected(overrides, error):
    with pytest.raises(error):
        _rss([_adv(**overrides)])


def test_non_mapping_advisory_rejected():
    with pytest.raises(TypeError):
        _atom(["not an advisory"])
