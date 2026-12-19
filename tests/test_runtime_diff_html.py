import pytest

from subnet_upgrade_radar.runtime_diff_html import (
    DiffRow,
    diff_runtime_items,
    render_runtime_diff_html,
)


def _before():
    return {
        "spec_version": 505,
        "pallets": {
            "SubtensorModule": {
                "calls": {
                    "set_weights": [("netuid", "u16"), ("dests", "Vec<u16>")],
                    "sudo_set_subnet_emission_weights": [("weights", "Vec<u16>")],
                    "burned_register": [("netuid", "u16"), ("hotkey", "AccountId")],
                },
                "storage": {
                    "SubnetEmissionWeights": "Vec<u16>",
                    "Tempo": "u16",
                    "LegacyBonds": "Vec<u16>",
                },
            },
            "Balances": {"calls": ["transfer_keep_alive"], "storage": {"TotalIssuance": "u128"}},
        },
    }


def _after():
    return {
        "spec_version": 506,
        "pallets": {
            "SubtensorModule": {
                "calls": {
                    "set_weights": [("netuid", "u16"), ("dests", "Vec<u16>"), ("version_key", "u64")],
                    "sudo_set_subnet_emission_weights_v2": [("weights", "Vec<u64>")],
                    "burned_register": [("netuid", "u16"), ("hotkey", "AccountId")],
                },
                "storage": {
                    "SubnetEmissionWeights": "Vec<u64>",
                    "Tempo": "u16",
                    "AlphaBonds": "Vec<u64>",
                },
            },
            "Balances": {"calls": ["transfer_keep_alive"], "storage": {"TotalIssuance": "u128"}},
            "Crowdloan": {"calls": ["contribute"]},
        },
    }


def test_diff_rows_cover_added_removed_and_changed_in_sorted_order():
    assert diff_runtime_items(_before(), _after()) == [
        DiffRow("extrinsics", "added", "Crowdloan", "contribute", None, "()"),
        DiffRow(
            "extrinsics", "changed", "SubtensorModule", "set_weights",
            "(netuid: u16, dests: Vec<u16>)",
            "(netuid: u16, dests: Vec<u16>, version_key: u64)",
        ),
        DiffRow(
            "extrinsics", "removed", "SubtensorModule", "sudo_set_subnet_emission_weights",
            "(weights: Vec<u16>)", None,
        ),
        DiffRow(
            "extrinsics", "added", "SubtensorModule", "sudo_set_subnet_emission_weights_v2",
            None, "(weights: Vec<u64>)",
        ),
        DiffRow("storage", "added", "SubtensorModule", "AlphaBonds", None, "Vec<u64>"),
        DiffRow("storage", "removed", "SubtensorModule", "LegacyBonds", "Vec<u16>", None),
        DiffRow(
            "storage", "changed", "SubtensorModule", "SubnetEmissionWeights", "Vec<u16>", "Vec<u64>",
        ),
    ]


def test_render_is_standalone_side_by_side_page():
    page = render_runtime_diff_html(_before(), _after())
    assert page.startswith("<!DOCTYPE html>")
    assert page.endswith("</html>\n")
    assert "<script" not in page
    assert "http://" not in page and "https://" not in page
    assert "<th>Before</th><th>After</th>" in page
    assert "Spec 505 &rarr; 506" in page
    assert '<span class="count-added">added: 3</span>' in page
    assert '<span class="count-removed">removed: 2</span>' in page
    assert '<span class="count-changed">changed: 2</span>' in page
    assert "<h2>Extrinsics</h2>" in page and "<h2>Storage items</h2>" in page


def test_render_row_cells_place_values_on_correct_side():
    page = render_runtime_diff_html(_before(), _after())
    assert (
        '<tr class="changed"><td class="status">changed</td>'
        '<td class="before"><code>SubtensorModule.SubnetEmissionWeights Vec&lt;u16&gt;</code></td>'
        '<td class="after"><code>SubtensorModule.SubnetEmissionWeights Vec&lt;u64&gt;</code></td></tr>'
    ) in page
    assert (
        '<tr class="removed"><td class="status">removed</td>'
        '<td class="before"><code>SubtensorModule.LegacyBonds Vec&lt;u16&gt;</code></td>'
        '<td class="after empty">&mdash;</td></tr>'
    ) in page
    assert (
        '<tr class="added"><td class="status">added</td>'
        '<td class="before empty">&mdash;</td>'
        '<td class="after"><code>Crowdloan.contribute ()</code></td></tr>'
    ) in page


def test_unchanged_items_are_omitted():
    page = render_runtime_diff_html(_before(), _after())
    assert "TotalIssuance" not in page
    assert "transfer_keep_alive" not in page
    assert "burned_register" not in page
    assert "Tempo" not in page


def test_identical_snapshots_render_placeholders():
    page = render_runtime_diff_html(_before(), _before())
    assert diff_runtime_items(_before(), _before()) == []
    assert page.count('<p class="empty">No differences.</p>') == 2
    assert "<table>" not in page
    assert '<span class="count-changed">changed: 0</span>' in page


def test_output_is_deterministic_regardless_of_input_order():
    before, after = _before(), _after()
    shuffled_after = {
        "spec_version": 506,
        "pallets": dict(reversed(list(after["pallets"].items()))),
    }
    shuffled_after["pallets"]["SubtensorModule"] = {
        "storage": dict(reversed(list(after["pallets"]["SubtensorModule"]["storage"].items()))),
        "calls": dict(reversed(list(after["pallets"]["SubtensorModule"]["calls"].items()))),
    }
    assert render_runtime_diff_html(before, after) == render_runtime_diff_html(before, shuffled_after)
    assert render_runtime_diff_html(before, after) == render_runtime_diff_html(before, after)


def test_values_and_title_are_html_escaped():
    before = {"pallets": {"P<x>": {"storage": {"Item&": "<script>alert(1)</script>"}}}}
    after = {"pallets": {}}
    page = render_runtime_diff_html(before, after, title="Diff <b>&</b>")
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "P&lt;x&gt;.Item&amp;" in page
    assert "<title>Diff &lt;b&gt;&amp;&lt;/b&gt;</title>" in page
    assert "Spec unknown &rarr; unknown" in page


def test_pallet_removed_and_missing_sections():
    before = {"pallets": {"Old": {"calls": ["a", "b"], "storage": {"S": "u8"}}, "Empty": None}}
    after = {}
    assert diff_runtime_items(before, after) == [
        DiffRow("extrinsics", "removed", "Old", "a", "()", None),
        DiffRow("extrinsics", "removed", "Old", "b", "()", None),
        DiffRow("storage", "removed", "Old", "S", "u8", None),
    ]


def test_signature_formats_are_normalized():
    before = {"pallets": {"P": {"calls": {
        "a": "(x: u8)",
        "b": None,
        "c": [{"name": "x", "type": "u8"}],
        "d": ["u8", " u16 "],
    }}}}
    after = {"pallets": {"P": {"calls": {
        "a": " (x: u8) ",
        "b": [],
        "c": [("x", "u8")],
        "d": ["u8", "u32"],
    }}}}
    assert diff_runtime_items(before, after) == [
        DiffRow("extrinsics", "changed", "P", "d", "(u8, u16)", "(u8, u32)"),
    ]


def test_list_calls_compare_by_name_only():
    before = {"pallets": {"P": {"calls": ["x", "y"]}}}
    after = {"pallets": {"P": {"calls": ["y", "x"]}}}
    assert diff_runtime_items(before, after) == []


@pytest.mark.parametrize(
    "snapshot, message",
    [
        ([], "before metadata must be a mapping"),
        ({"pallets": []}, "before pallets must be a mapping"),
        ({"pallets": {"": {}}}, "before pallet names must be non-empty strings"),
        ({"pallets": {"P": "x"}}, "before pallet P must be a mapping"),
        ({"pallets": {"P": {"calls": "x"}}}, "calls must be a list or a mapping"),
        ({"pallets": {"P": {"calls": ["a", "a"]}}}, "duplicate call names"),
        ({"pallets": {"P": {"calls": {"a": 5}}}}, "signature must be a string"),
        ({"pallets": {"P": {"calls": {"a": [1]}}}}, "arguments must be strings"),
        ({"pallets": {"P": {"calls": {"a": [("x", "")]}}}}, "argument type names must be non-empty"),
        ({"pallets": {"P": {"storage": ["S"]}}}, "storage must be a mapping"),
        ({"pallets": {"P": {"storage": {"S": ""}}}}, "storage S type names must be non-empty"),
        ({"pallets": {"P": {"storage": {"S": "u8", " S ": "u8"}}}}, "duplicate storage names"),
    ],
)
def test_invalid_metadata_is_rejected(snapshot, message):
    with pytest.raises(ValueError, match=message):
        diff_runtime_items(snapshot, {})
    with pytest.raises(ValueError, match=message):
        render_runtime_diff_html(snapshot, {})
