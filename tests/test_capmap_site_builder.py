import re

import pytest

from subnet_upgrade_radar.capability_map.site_builder import (
    VIEWS,
    build_capability_site,
    write_capability_site,
)

VIEW_PATHS = [
    "capability-stack.html",
    "evidence-and-changes.html",
    "index.html",
    "integration-map.html",
    "interface-directory.html",
    "requests-for-capabilities.html",
]


def _data():
    return {
        "capabilities": [
            {"id": "cap-llm", "name": "Text generation", "layer": "Inference", "subnet": "SN1",
             "status": "live", "summary": "LLM completions"},
            {"id": "cap-store", "name": "Object storage", "layer": "Data", "subnet": "SN21",
             "status": "beta", "summary": "Decentralised storage"},
            {"id": "cap-misc", "name": "Misc"},
        ],
        "interfaces": [
            {"name": "Completions API", "kind": "REST", "subnet": "SN1",
             "endpoint": "/v1/completions", "capabilities": ["cap-llm"],
             "docs_url": "https://docs.example.org/sn1"},
            {"name": "StoreSynapse", "kind": "synapse", "subnet": "SN21",
             "docs_url": "javascript:alert(1)"},
        ],
        "integrations": [
            {"source": "SN21", "target": "SN1", "kind": "data", "description": "Feeds corpora"},
        ],
        "requests": [
            {"title": "Video generation", "status": "closed", "requested_by": "alice"},
            {"title": "Speech to text", "status": "open", "capabilities": ["cap-llm"]},
        ],
        "evidence": [
            {"date": "2026-11-01", "subject": "SN1", "kind": "release", "summary": "v1 shipped",
             "source_url": "https://github.com/example/sn1/releases/v1"},
            {"date": "2026-12-01", "subject": "SN21", "kind": "upgrade", "summary": "v2 shipped"},
        ],
    }


def test_builds_index_and_all_five_views():
    files = build_capability_site(_data())
    assert list(files) == VIEW_PATHS
    assert [heading for _, heading, _, _ in VIEWS] == [
        "Capability Stack",
        "Interface Directory",
        "Integration Map",
        "Requests for Capabilities",
        "Evidence & Changes",
    ]
    for content in files.values():
        assert content.startswith("<!DOCTYPE html>\n")
        assert content.endswith("</html>\n")
        for path, _, _, _ in VIEWS:
            assert f'href="{path}"' in content


def test_index_lists_record_counts_and_generated_at():
    index = build_capability_site(_data(), generated_at="2026-12-19T12:00:00Z")["index.html"]
    assert "<title>Bittensor Capability Map</title>" in index
    assert "<p>Updated: 2026-12-19T12:00:00Z</p>" in index
    assert '<a href="capability-stack.html">Capability Stack</a></td><td>3</td>' in index
    assert '<a href="evidence-and-changes.html">Evidence &amp; Changes</a></td><td>2</td>' in index
    assert "Updated:" not in build_capability_site(_data())["index.html"]


def test_capability_stack_groups_by_sorted_layer():
    page = build_capability_site(_data())["capability-stack.html"]
    headings = re.findall(r"<h2>(.*?)</h2>", page)
    assert headings == ["Data", "Inference", "Unassigned"]
    assert "<td>cap-llm</td><td>Text generation</td><td>SN1</td><td>live</td>" in page


def test_interface_directory_links_only_safe_urls():
    page = build_capability_site(_data())["interface-directory.html"]
    assert '<a href="https://docs.example.org/sn1">https://docs.example.org/sn1</a>' in page
    assert 'href="javascript:' not in page
    assert "<td>javascript:alert(1)</td>" in page
    assert "<td>cap-llm</td>" in page


def test_integration_map_renders_edges():
    page = build_capability_site(_data())["integration-map.html"]
    assert "<td>SN21</td><td>&rarr;</td><td>SN1</td><td>data</td><td>Feeds corpora</td>" in page


def test_requests_list_open_first():
    page = build_capability_site(_data())["requests-for-capabilities.html"]
    assert page.index("Speech to text") < page.index("Video generation")
    assert "<td>alice</td>" in page


def test_request_status_defaults_to_open():
    page = build_capability_site({"requests": [{"title": "Need oracle"}]})[
        "requests-for-capabilities.html"
    ]
    assert "<td>Need oracle</td><td>open</td>" in page


def test_evidence_sorted_newest_first():
    page = build_capability_site(_data())["evidence-and-changes.html"]
    assert page.index("2026-12-01") < page.index("2026-11-01")
    assert 'href="https://github.com/example/sn1/releases/v1"' in page


def test_all_text_and_attributes_are_escaped():
    evil = '<script>alert("x")</script>&\''
    data = {
        "capabilities": [{"id": evil, "name": evil, "layer": evil, "summary": evil}],
        "interfaces": [{"name": evil, "endpoint": evil, "capabilities": [evil],
                        "docs_url": 'https://ok.example/"><script>'}],
        "integrations": [{"source": evil, "target": evil, "description": evil}],
        "requests": [{"title": evil, "requested_by": evil}],
        "evidence": [{"date": evil, "summary": evil,
                      "source_url": "https://ok.example/?a=1&b=<x>"}],
    }
    files = build_capability_site(data, title=evil, generated_at=evil)
    for content in files.values():
        assert "<script>" not in content
        assert '"x"' not in content
        assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;&#x27;" in content
    evidence = files["evidence-and-changes.html"]
    assert 'href="https://ok.example/?a=1&amp;b=&lt;x&gt;"' in evidence
    # A URL containing a quote cannot break out of the attribute.
    interfaces = files["interface-directory.html"]
    assert 'href="https://ok.example/&quot;&gt;&lt;script&gt;"' in interfaces


def test_empty_input_renders_placeholders():
    files = build_capability_site({})
    assert list(files) == VIEW_PATHS
    assert "No capabilities recorded." in files["capability-stack.html"]
    assert "No interfaces recorded." in files["interface-directory.html"]
    assert "No integrations recorded." in files["integration-map.html"]
    assert "No requests for capabilities." in files["requests-for-capabilities.html"]
    assert "No evidence or changes recorded." in files["evidence-and-changes.html"]
    assert "<td>0</td>" in files["index.html"]


def test_output_is_deterministic_regardless_of_input_order():
    data = _data()
    shuffled = {key: list(reversed(value)) for key, value in data.items()}
    assert build_capability_site(data) == build_capability_site(data)
    assert build_capability_site(data) == build_capability_site(shuffled)


def test_blank_title_falls_back_to_default():
    index = build_capability_site({}, title="   ")["index.html"]
    assert "<h1>Bittensor Capability Map</h1>" in index


@pytest.mark.parametrize(
    "data, message",
    [
        ([], "must be a mapping"),
        ({"capabilities": "cap"}, "capabilities must be a list"),
        ({"interfaces": [42]}, r"interfaces\[0\] must be a mapping"),
        ({"capabilities": [{"id": "x"}]}, "missing required field 'name'"),
        ({"integrations": [{"source": "SN1", "target": "  "}]}, "'target'"),
        ({"requests": [{}]}, "'title'"),
        ({"evidence": [{"date": "2026-01-01"}]}, "'summary'"),
    ],
)
def test_rejects_malformed_input(data, message):
    with pytest.raises(ValueError, match=message):
        build_capability_site(data)


def test_write_capability_site(tmp_path):
    out = tmp_path / "site"
    written = write_capability_site(_data(), out, generated_at="2026-12-19")
    assert [p.name for p in written] == VIEW_PATHS
    expected = build_capability_site(_data(), generated_at="2026-12-19")
    for path in written:
        assert path.read_text(encoding="utf-8") == expected[path.name]
