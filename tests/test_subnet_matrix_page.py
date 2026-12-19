import re
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.subnet_matrix_page import (
    MAX_NETUID,
    format_utc,
    render_subnet_matrix_html,
)


def _results():
    return [
        {"netuid": 18, "name": "Cortex", "status": "breaking",
         "last_scanned": "2026-12-18T10:00:00Z", "note": "uses removed call"},
        {"netuid": 1, "name": "Apex", "status": "compatible",
         "last_scanned": datetime(2026, 12, 18, 9, 30, tzinfo=timezone.utc)},
        {"netuid": 9, "name": "Pretrain", "status": "Warning",
         "last_scanned": "2026-12-18T12:15:00+02:00"},
    ]


def _row(html, netuid):
    match = re.search(rf'<tr class="row-(\w+)" data-netuid="{netuid}">(.*?)</tr>', html)
    assert match, f"no row for SN{netuid}"
    return match.group(1), match.group(2)


def test_renders_self_contained_page_with_all_subnets():
    html = render_subnet_matrix_html(_results(), generated_at="2026-12-18T12:00:00Z")
    assert html.startswith("<!DOCTYPE html>")
    assert html.endswith("</html>\n")
    assert "<title>finney subnet compatibility matrix</title>" in html
    assert "<script" not in html
    assert "http://" not in html and "https://" not in html
    assert html.count("<tr class=\"row-") == MAX_NETUID
    netuids = [int(n) for n in re.findall(r'data-netuid="(\d+)"', html)]
    assert netuids == list(range(1, MAX_NETUID + 1))
    assert '<time datetime="2026-12-18T12:00:00Z">' in html


def test_rows_carry_badges_and_utc_timestamps():
    html = render_subnet_matrix_html(_results())
    status, cells = _row(html, 18)
    assert status == "breaking"
    assert "<td>SN18</td><td>Cortex</td>" in cells
    assert '<span class="badge badge-breaking">Breaking</span>' in cells
    assert '<time datetime="2026-12-18T10:00:00Z">2026-12-18T10:00:00Z</time>' in cells
    assert "<td>uses removed call</td>" in cells

    assert _row(html, 1)[0] == "compatible"
    assert "2026-12-18T09:30:00Z" in _row(html, 1)[1]
    status, cells = _row(html, 9)
    assert status == "warning"
    assert "2026-12-18T10:15:00Z" in cells


def test_missing_subnets_render_as_unscanned():
    html = render_subnet_matrix_html(_results())
    status, cells = _row(html, 128)
    assert status == "unscanned"
    assert '<span class="badge badge-unscanned">Unscanned</span>' in cells
    assert "<td>SN128</td><td>-</td>" in cells
    assert "<time" not in cells


def test_filter_controls_and_counts():
    html = render_subnet_matrix_html(_results())
    for status in ("all", "compatible", "warning", "breaking", "unscanned"):
        assert f'id="filter-{status}"' in html
    assert 'id="filter-all" value="all" checked>' in html
    assert '<label for="filter-all">All (128)</label>' in html
    assert '<label for="filter-compatible">Compatible (1)</label>' in html
    assert '<label for="filter-warning">Warning (1)</label>' in html
    assert '<label for="filter-breaking">Breaking (1)</label>' in html
    assert '<label for="filter-unscanned">Unscanned (125)</label>' in html
    assert "#filter-breaking:checked~table tbody tr:not(.row-breaking){display:none}" in html


def test_empty_results_render_all_unscanned():
    html = render_subnet_matrix_html([])
    assert html.count('class="row-unscanned"') == MAX_NETUID
    assert '<label for="filter-unscanned">Unscanned (128)</label>' in html
    assert "Generated" not in html


def test_output_is_deterministic_and_order_independent():
    first = render_subnet_matrix_html(_results(), generated_at="2026-12-18T12:00:00Z")
    second = render_subnet_matrix_html(
        list(reversed(_results())), generated_at="2026-12-18T12:00:00Z"
    )
    assert first == second


def test_values_are_html_escaped():
    html = render_subnet_matrix_html(
        [{"netuid": 5, "name": "<script>x</script>", "status": "warning", "note": 'a&"b'}],
        network="<fin>",
    )
    assert "<script>" not in html
    assert "&lt;script&gt;x&lt;/script&gt;" in html
    assert "a&amp;&quot;b" in html
    assert "&lt;fin&gt; subnet compatibility matrix" in html


def test_boundary_netuids_accepted():
    html = render_subnet_matrix_html([
        {"netuid": 1, "status": "compatible"},
        {"netuid": MAX_NETUID, "status": "breaking"},
    ])
    assert _row(html, 1)[0] == "compatible"
    assert _row(html, MAX_NETUID)[0] == "breaking"


@pytest.mark.parametrize("netuid", [0, MAX_NETUID + 1, -1, "5", True, None, 1.0])
def test_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError, match="netuid"):
        render_subnet_matrix_html([{"netuid": netuid, "status": "compatible"}])


@pytest.mark.parametrize("status", [None, "", "unknown", "unscanned", 3])
def test_rejects_invalid_status(status):
    with pytest.raises(ValueError, match="SN7: status"):
        render_subnet_matrix_html([{"netuid": 7, "status": status}])


def test_rejects_duplicate_netuid():
    with pytest.raises(ValueError, match="duplicate scan result for SN3"):
        render_subnet_matrix_html([
            {"netuid": 3, "status": "compatible"},
            {"netuid": 3, "status": "breaking"},
        ])


def test_rejects_non_mapping_result():
    with pytest.raises(ValueError, match="mapping"):
        render_subnet_matrix_html([("netuid", 1)])


@pytest.mark.parametrize(
    "value",
    ["2026-12-18T10:00:00", datetime(2026, 12, 18), "yesterday", 1700000000],
)
def test_rejects_ambiguous_or_malformed_timestamps(value):
    with pytest.raises(ValueError, match="timestamp"):
        render_subnet_matrix_html([{"netuid": 2, "status": "warning", "last_scanned": value}])


def test_format_utc_normalizes_offsets():
    tz = timezone(timedelta(hours=-5))
    assert format_utc(datetime(2026, 12, 31, 22, 0, 0, 999, tzinfo=tz)) == "2027-01-01T03:00:00Z"
    assert format_utc(" 2026-12-18T10:00:00z ") == "2026-12-18T10:00:00Z"
    assert format_utc("2026-12-18T10:00:00+00:00") == "2026-12-18T10:00:00Z"
