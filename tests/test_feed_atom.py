from datetime import datetime, timedelta, timezone
import xml.etree.ElementTree as ET

import pytest

from subnet_upgrade_radar.feed_atom import (
    ATOM_NS,
    escape_xml,
    format_rfc3339,
    make_entry_id,
    render_upgrade_atom_feed,
)

NS = {"a": ATOM_NS}
UPDATED = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _render(events, **kw):
    params = {"feed_id": "urn:test:feed", "title": "Upgrades", "updated_utc": UPDATED}
    params.update(kw)
    return render_upgrade_atom_feed(events, **params)


def _parse(xml_text):
    return ET.fromstring(xml_text.encode("utf-8"))


def test_empty_feed_is_valid_atom():
    root = _parse(_render([]))
    assert root.tag == f"{{{ATOM_NS}}}feed"
    assert root.find("a:id", NS).text == "urn:test:feed"
    assert root.find("a:title", NS).text == "Upgrades"
    assert root.find("a:updated", NS).text == "2024-06-01T12:00:00Z"
    assert root.findall("a:entry", NS) == []


def test_single_entry_fields():
    ev = {
        "start": datetime(2024, 5, 1, 8, 30, tzinfo=timezone.utc),
        "subnet_id": 7,
        "kind": "upgrade",
        "description": "Runtime 505 -> 506",
        "link": "https://example.com/7",
    }
    root = _parse(_render([ev]))
    entry = root.find("a:entry", NS)
    assert entry.find("a:title", NS).text == "Subnet 7 upgrade"
    assert entry.find("a:updated", NS).text == "2024-05-01T08:30:00Z"
    assert entry.find("a:published", NS).text == "2024-05-01T08:30:00Z"
    assert entry.find("a:summary", NS).text == "Runtime 505 -> 506"
    assert entry.find("a:summary", NS).get("type") == "text"
    assert entry.find("a:link", NS).get("href") == "https://example.com/7"
    assert entry.find("a:category", NS).get("term") == "upgrade"
    assert entry.find("a:id", NS).text.startswith("urn:subnet-upgrade-radar:")


def test_default_title_without_subnet_or_kind():
    root = _parse(_render([{"start": UPDATED}]))
    assert root.find("a:entry/a:title", NS).text == "Upgrade"


def test_explicit_summary_used_as_title():
    root = _parse(_render([{"start": UPDATED, "summary": "Custom"}]))
    assert root.find("a:entry/a:title", NS).text == "Custom"


def test_titles_and_summaries_are_escaped():
    ev = {
        "start": UPDATED,
        "summary": 'A < B & "C" \'D\' > E',
        "description": "<b>bold</b> & more",
    }
    xml_text = _render([ev])
    assert "<b>bold</b>" not in xml_text
    root = _parse(xml_text)
    assert root.find("a:entry/a:title", NS).text == 'A < B & "C" \'D\' > E'
    assert root.find("a:entry/a:summary", NS).text == "<b>bold</b> & more"


def test_control_characters_are_stripped():
    root = _parse(_render([{"start": UPDATED, "summary": "a\x00b\x07c"}]))
    assert root.find("a:entry/a:title", NS).text == "abc"


def test_unicode_is_preserved():
    root = _parse(_render([{"start": UPDATED, "summary": "サブネット ✓"}]))
    assert root.find("a:entry/a:title", NS).text == "サブネット ✓"


def test_entries_sorted_by_start_then_id():
    later = {"start": datetime(2024, 7, 1, tzinfo=timezone.utc), "subnet_id": 1}
    early_b = {"start": datetime(2024, 1, 1, tzinfo=timezone.utc), "subnet_id": 2}
    early_a = {"start": datetime(2024, 1, 1, tzinfo=timezone.utc), "subnet_id": 1}
    root = _parse(_render([later, early_b, early_a]))
    titles = [e.find("a:title", NS).text for e in root.findall("a:entry", NS)]
    assert titles[-1] == "Subnet 1 upgrade"
    assert sorted(titles[:2]) == ["Subnet 1 upgrade", "Subnet 2 upgrade"]


def test_output_is_deterministic_regardless_of_input_order():
    events = [
        {"start": UPDATED, "subnet_id": 3},
        {"start": UPDATED + timedelta(days=1), "subnet_id": 4, "kind": "tempo"},
    ]
    assert _render(events) == _render(list(reversed(events)))
    assert _render(events) == _render(events)


def test_entry_ids_are_stable_and_distinct():
    events = [{"start": UPDATED, "subnet_id": 1}, {"start": UPDATED, "subnet_id": 2}]
    ids_a = [e.find("a:id", NS).text for e in _parse(_render(events)).findall("a:entry", NS)]
    ids_b = [e.find("a:id", NS).text for e in _parse(_render(events)).findall("a:entry", NS)]
    assert ids_a == ids_b
    assert len(set(ids_a)) == 2


def test_explicit_uid_overrides_identity():
    a = _render([{"start": UPDATED, "uid": "same", "summary": "x"}])
    b = _render([{"start": UPDATED, "uid": "same", "summary": "y"}])
    id_a = _parse(a).find("a:entry/a:id", NS).text
    id_b = _parse(b).find("a:entry/a:id", NS).text
    assert id_a == id_b


def test_feed_id_changes_entry_ids():
    ev = [{"start": UPDATED, "subnet_id": 1}]
    id1 = _parse(_render(ev, feed_id="urn:a")).find("a:entry/a:id", NS).text
    id2 = _parse(_render(ev, feed_id="urn:b")).find("a:entry/a:id", NS).text
    assert id1 != id2


def test_naive_datetimes_treated_as_utc():
    naive = datetime(2024, 5, 1, 8, 30)
    root = _parse(_render([{"start": naive}]))
    assert root.find("a:entry/a:updated", NS).text == "2024-05-01T08:30:00Z"


def test_non_utc_timezone_converted():
    tz = timezone(timedelta(hours=2))
    root = _parse(_render([{"start": datetime(2024, 5, 1, 10, 0, tzinfo=tz)}]))
    assert root.find("a:entry/a:updated", NS).text == "2024-05-01T08:00:00Z"


def test_naive_updated_utc_accepted():
    root = _parse(_render([], updated_utc=datetime(2024, 1, 2, 3, 4, 5)))
    assert root.find("a:updated", NS).text == "2024-01-02T03:04:05Z"


def test_invalid_start_type_raises():
    with pytest.raises(TypeError):
        _render([{"start": "2024-01-01"}])


def test_xml_declaration_and_newline():
    xml_text = _render([])
    assert xml_text.startswith('<?xml version="1.0" encoding="utf-8"?>\n')
    assert xml_text.endswith("</feed>\n")


def test_object_events_supported():
    class Ev:
        start = UPDATED
        subnet_id = 9
        kind = "tempo"
        summary = None
        description = None
        link = None
        uid = None

    root = _parse(_render([Ev()]))
    assert root.find("a:entry/a:title", NS).text == "Subnet 9 tempo"


def test_escape_xml_direct():
    assert escape_xml("&<>\"'") == "&amp;&lt;&gt;&quot;&apos;"


def test_format_rfc3339_direct():
    assert format_rfc3339(datetime(2020, 2, 29, 23, 59, 59)) == "2020-02-29T23:59:59Z"


def test_make_entry_id_deterministic():
    a = make_entry_id("f", "upgrade", 1, UPDATED, "t")
    b = make_entry_id("f", "upgrade", 1, UPDATED, "t")
    assert a == b
    assert a.startswith("urn:subnet-upgrade-radar:")
