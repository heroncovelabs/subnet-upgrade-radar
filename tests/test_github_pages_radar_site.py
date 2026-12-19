import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.github_pages_radar_site import (
    MANIFEST_PATH,
    build_radar_site,
    bulletin_path,
    write_radar_site,
)
from subnet_upgrade_radar.rss_atom_feed import UpgradeAdvisory, advisory_guid

BASE = "https://example.github.io/radar"
GENERATED = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def _advisories():
    return [
        {
            "spec_version": 505,
            "title": "Finney runtime 505",
            "published": datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
            "summary": "Routine upgrade.",
        },
        UpgradeAdvisory(
            spec_version=506,
            title="Emission weights moved to Vec<u64>",
            published=datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc),
            summary="sudo_set_subnet_emission_weights removed & replaced.",
            link="https://github.com/opentensor/subtensor/releases/tag/v506",
            severity="breaking",
        ),
    ]


def _build(advisories=None, **kwargs):
    kwargs.setdefault("base_url", BASE)
    kwargs.setdefault("generated_at", GENERATED)
    return build_radar_site(_advisories() if advisories is None else advisories, **kwargs)


def test_builds_complete_site_layout():
    files = _build()
    assert list(files) == sorted(files)
    assert set(files) == {
        ".nojekyll",
        "api/advisories.json",
        "atom.xml",
        "bulletins/finney-505.html",
        "bulletins/finney-506.html",
        "feed.xml",
        "index.html",
        MANIFEST_PATH,
    }
    assert files[".nojekyll"] == ""


def test_build_is_deterministic():
    assert _build() == _build()
    assert _build() == _build(list(reversed(_advisories())))


def test_index_lists_advisories_newest_first_with_relative_links():
    html = _build()["index.html"]
    assert html.startswith("<!DOCTYPE html>\n") and html.endswith("</html>\n")
    assert "Updated: 2026-12-19T12:00:00Z &middot; 2 advisories, 1 breaking" in html
    assert html.index("finney-506.html") < html.index("finney-505.html")
    assert '<a href="bulletins/finney-506.html">Emission weights moved to Vec&lt;u64&gt;</a>' in html
    assert '<a href="feed.xml">RSS</a>' in html
    assert '<a href="api/advisories.json">JSON API</a>' in html
    assert BASE not in html
    assert "<script" not in html.lower()


def test_bulletin_page_content_and_escaping():
    page = _build()["bulletins/finney-506.html"]
    assert "<h1>Emission weights moved to Vec&lt;u64&gt;</h1>" in page
    assert "removed &amp; replaced." in page
    assert '<span class="badge badge-breaking">Breaking</span>' in page
    assert "Spec version: 506" in page
    assert "Published: 2026-12-10T09:00:00Z" in page
    assert '<a href="../index.html">' in page
    assert 'href="../feed.xml"' in page
    assert (
        '<a href="https://github.com/opentensor/subtensor/releases/tag/v506">' in page
    )
    assert advisory_guid(_advisories()[1]) in page


def test_bulletin_omits_unsafe_or_missing_source_link():
    advisory = dict(_advisories()[0], link="javascript:alert(1)")
    page = _build([advisory])["bulletins/finney-505.html"]
    assert "javascript:" not in page
    assert "Source:" not in page


def test_rss_feed_items_link_to_hosted_bulletins():
    root = ET.fromstring(_build()["feed.xml"])
    channel = root.find("channel")
    assert channel.findtext("link") == BASE + "/"
    assert channel.findtext("lastBuildDate") == "Sat, 19 Dec 2026 12:00:00 GMT"
    links = [item.findtext("link") for item in channel.findall("item")]
    assert links == [BASE + "/bulletins/finney-506.html", BASE + "/bulletins/finney-505.html"]


def test_atom_feed_is_valid_and_identified_by_site_url():
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(_build()["atom.xml"])
    assert root.findtext("a:id", namespaces=ns) == BASE + "/atom.xml"
    assert root.findtext("a:updated", namespaces=ns) == "2026-12-19T12:00:00Z"
    entries = root.findall("a:entry", ns)
    assert [e.find("a:link", ns).get("href") for e in entries] == [
        BASE + "/bulletins/finney-506.html",
        BASE + "/bulletins/finney-505.html",
    ]


def test_json_api_payload():
    payload = json.loads(_build()["api/advisories.json"])
    assert payload["schema_version"] == 1
    assert payload["base_url"] == BASE + "/"
    assert payload["generated_at"] == "2026-12-19T12:00:00Z"
    assert payload["counts"] == {"total": 2, "breaking": 1}
    first, second = payload["advisories"]
    assert first["spec_version"] == 506
    assert first["id"] == advisory_guid(_advisories()[1])
    assert first["bulletin_url"] == BASE + "/bulletins/finney-506.html"
    assert first["source_link"].endswith("/v506")
    assert second["source_link"] is None
    assert second["severity"] == "info"


def test_manifest_covers_every_other_file():
    files = _build()
    lines = files[MANIFEST_PATH].splitlines()
    expected = sorted(path for path in files if path != MANIFEST_PATH)
    assert [line.split("  ", 1)[1] for line in lines] == expected
    for line in lines:
        digest, path = line.split("  ", 1)
        assert digest == hashlib.sha256(files[path].encode("utf-8")).hexdigest()
    assert files[MANIFEST_PATH].endswith("\n")


def test_empty_site_still_publishes_feeds_and_api():
    files = _build([])
    assert "No advisories published." in files["index.html"]
    assert not any(path.startswith("bulletins/") for path in files)
    assert ET.fromstring(files["feed.xml"]).find("channel/item") is None
    assert json.loads(files["api/advisories.json"])["counts"] == {"total": 0, "breaking": 0}


def test_base_url_trailing_slash_is_normalised():
    assert _build(base_url=BASE + "/") == _build(base_url=BASE + "///")
    assert _build(base_url=BASE + "/") == _build()


def test_naive_generated_at_is_treated_as_utc():
    naive = GENERATED.replace(tzinfo=None)
    other = GENERATED.astimezone(timezone(timedelta(hours=5)))
    assert _build(generated_at=naive) == _build() == _build(generated_at=other)


def test_custom_title_is_escaped():
    files = _build(title="  Radar <beta>  ")
    assert "<title>Radar &lt;beta&gt;</title>" in files["index.html"]
    assert "<title>Radar &lt;beta&gt;</title>" in files["feed.xml"]
    assert json.loads(files["api/advisories.json"])["title"] == "Radar <beta>"


def test_bulletin_path_slugifies_network():
    advisory = UpgradeAdvisory(
        spec_version=7, title="t", published=GENERATED, network=" Test Net/2 "
    )
    assert bulletin_path(advisory) == "bulletins/test-net-2-7.html"
    odd = UpgradeAdvisory(spec_version=7, title="t", published=GENERATED, network="***")
    assert bulletin_path(odd) == "bulletins/network-7.html"


@pytest.mark.parametrize("base_url", ["", "ftp://example.org", "example.org", None])
def test_rejects_invalid_base_url(base_url):
    with pytest.raises(ValueError, match="base_url"):
        _build(base_url=base_url)


@pytest.mark.parametrize("title", ["", "   ", None])
def test_rejects_blank_title(title):
    with pytest.raises(ValueError, match="title"):
        _build(title=title)


def test_rejects_non_datetime_generated_at():
    with pytest.raises(TypeError, match="generated_at"):
        _build(generated_at="2026-12-19")


def test_rejects_duplicate_advisories():
    with pytest.raises(ValueError, match="duplicate"):
        _build([_advisories()[0], _advisories()[0]])


def test_rejects_bulletin_page_collision():
    first = _advisories()[0]
    second = dict(first, guid="custom-id")
    with pytest.raises(ValueError, match="bulletins/finney-505.html"):
        _build([first, second])


def test_rejects_malformed_advisory():
    with pytest.raises(TypeError):
        _build(["not an advisory"])


def test_write_creates_site_matching_build(tmp_path):
    out = tmp_path / "site"
    written = write_radar_site(_advisories(), out, base_url=BASE, generated_at=GENERATED)
    files = _build()
    assert written == [out / path for path in files]
    for path, content in files.items():
        assert (out / path).read_bytes() == content.encode("utf-8")
    on_disk = sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    )
    assert on_disk == sorted(files)


def test_write_accepts_existing_empty_directory(tmp_path):
    write_radar_site([], tmp_path, base_url=BASE, generated_at=GENERATED)
    assert (tmp_path / "index.html").is_file()


def test_write_refuses_non_empty_directory_without_writing(tmp_path):
    (tmp_path / "stale.html").write_text("old", encoding="utf-8")
    with pytest.raises(ValueError, match="empty directory"):
        write_radar_site(_advisories(), tmp_path, base_url=BASE, generated_at=GENERATED)
    assert [p.name for p in tmp_path.iterdir()] == ["stale.html"]


def test_write_refuses_file_as_output_dir(tmp_path):
    target = tmp_path / "file"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="empty directory"):
        write_radar_site([], target, base_url=BASE, generated_at=GENERATED)


def test_write_does_not_touch_disk_when_build_fails(tmp_path):
    out = tmp_path / "site"
    with pytest.raises(ValueError):
        write_radar_site([], out, base_url="nope", generated_at=GENERATED)
    assert not out.exists()
