import re

import pytest

from subnet_upgrade_radar.dashboard import build_timeline, render_dashboard_html
from subnet_upgrade_radar.normalize import snapshot_sha256


def snapshot(spec_version, calls, storage):
    return {
        "spec_version": spec_version,
        "pallets": {"SubtensorModule": {"calls": calls, "storage": storage}},
    }


FINNEY_505 = snapshot(
    505,
    ["sudo_set_subnet_emission_weights"],
    {"SubnetEmissionWeights": "Vec<u16>", "MinerEmissionFloor": "u16"},
)
FINNEY_506 = snapshot(
    506,
    ["sudo_set_subnet_emission_weights", "sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u16"},
)
FINNEY_507 = snapshot(
    507,
    ["sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u16"},
)
FINNEY_508 = snapshot(
    508,
    ["sudo_set_subnet_emission_weights_v2"],
    {"SubnetEmissionWeights": "Vec<u64>", "MinerEmissionFloor": "u64"},
)
FINNEY_SNAPSHOTS = [FINNEY_505, FINNEY_506, FINNEY_507, FINNEY_508]


def test_finney_505_to_508_timeline_sorted_with_transitions_and_digests():
    timeline = build_timeline([FINNEY_508, FINNEY_506, FINNEY_505, FINNEY_507])

    assert timeline["spec_versions"] == [505, 506, 507, 508]
    assert timeline["snapshots"] == [
        {"spec_version": snap["spec_version"], "snapshot_sha256": snapshot_sha256(snap), "pallet_count": 1}
        for snap in FINNEY_SNAPSHOTS
    ]
    transitions = timeline["transitions"]
    assert [(t["before_spec"], t["after_spec"]) for t in transitions] == [(505, 506), (506, 507), (507, 508)]
    assert all(t["breaking"] for t in transitions)

    step_506, step_507, step_508 = transitions
    assert [(c["kind"], c["item"], c["guidance"]) for c in step_506["changes"]] == [
        ("storage_type_changed", "SubnetEmissionWeights", ["FINNEY-506-EMISSION-WEIGHTS-U64"]),
    ]
    assert [(c["kind"], c["item"], c["guidance"]) for c in step_507["changes"]] == [
        ("call_removed", "sudo_set_subnet_emission_weights", ["FINNEY-507-EMISSION-WEIGHTS-V2-CALL"]),
    ]
    assert [(c["kind"], c["item"], c["guidance"]) for c in step_508["changes"]] == [
        ("storage_type_changed", "MinerEmissionFloor", ["FINNEY-508-MINER-VALIDATOR-FLOORS"]),
    ]
    assert [[g["rule_id"] for g in t["migration_guidance"]] for t in transitions] == [
        ["FINNEY-506-EMISSION-WEIGHTS-U64"],
        ["FINNEY-507-EMISSION-WEIGHTS-V2-CALL"],
        ["FINNEY-508-MINER-VALIDATOR-FLOORS"],
    ]
    assert step_508["summary"] == {"breaking": 1, "info": 0}


def test_identical_snapshots_produce_compatible_transition():
    same_507 = dict(FINNEY_506, spec_version=507)
    timeline = build_timeline([FINNEY_506, same_507])
    (transition,) = timeline["transitions"]
    assert transition["breaking"] is False
    assert transition["changes"] == []
    html = render_dashboard_html(timeline)
    assert "Compatible" in html
    assert "No compatibility changes detected." in html


def test_empty_timeline():
    timeline = build_timeline([])
    assert timeline == {"spec_versions": [], "snapshots": [], "transitions": []}
    html = render_dashboard_html(timeline)
    assert html.startswith("<!DOCTYPE html>")
    assert "No runtime snapshots provided." in html
    assert "At least two snapshots are needed" in html


def test_single_snapshot_timeline():
    timeline = build_timeline([FINNEY_505])
    assert timeline["spec_versions"] == [505]
    assert timeline["snapshots"][0]["snapshot_sha256"] == snapshot_sha256(FINNEY_505)
    assert timeline["transitions"] == []
    html = render_dashboard_html(timeline)
    assert snapshot_sha256(FINNEY_505) in html
    assert "At least two snapshots are needed" in html


@pytest.mark.parametrize(
    "snapshots",
    [
        [{"pallets": {}}],
        [{"spec_version": "505", "pallets": {}}],
        [{"spec_version": True, "pallets": {}}],
        [FINNEY_505, dict(FINNEY_506, spec_version=505)],
    ],
)
def test_rejects_missing_invalid_or_duplicate_spec_versions(snapshots):
    with pytest.raises(ValueError):
        build_timeline(snapshots)


def test_untrusted_strings_are_html_escaped():
    evil = '<script>alert("x")</script>'
    before = snapshot(505, [evil], {"<img src=x onerror=alert(1)>": "Vec<u16>"})
    after = snapshot(506, [], {"<img src=x onerror=alert(1)>": "Vec<u64>"})
    html = render_dashboard_html(build_timeline([before, after]), title=f"Radar {evil} & co")

    assert "<script" not in html.lower()
    assert "<img" not in html
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html
    assert "<title>Radar &lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; co</title>" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "Vec&lt;u16&gt; to Vec&lt;u64&gt;" in html


def test_html_is_self_contained_and_deterministic():
    first = render_dashboard_html(build_timeline(FINNEY_SNAPSHOTS))
    second = render_dashboard_html(build_timeline(list(reversed(FINNEY_SNAPSHOTS))))

    assert first == second
    assert first.startswith("<!DOCTYPE html>\n<html lang=\"en\">")
    assert first.rstrip().endswith("</html>")
    assert "<title>Bittensor Finney Upgrade Radar</title>" in first
    assert not re.search(r"https?://|<script|<link|<iframe|\bsrc=|eval\(|javascript:", first, re.IGNORECASE)
    for rule_id in (
        "FINNEY-506-EMISSION-WEIGHTS-U64",
        "FINNEY-507-EMISSION-WEIGHTS-V2-CALL",
        "FINNEY-508-MINER-VALIDATOR-FLOORS",
    ):
        assert rule_id in first
    for snap in FINNEY_SNAPSHOTS:
        assert snapshot_sha256(snap) in first
