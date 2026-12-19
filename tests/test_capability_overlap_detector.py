"""Deterministic tests for :mod:`subnet_upgrade_radar.capability_overlap_detector`."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from subnet_upgrade_radar.capability_overlap_detector import (
    MAX_NETUID,
    OVERLAP_PRECISION,
    CapabilityOverlap,
    CapabilityOverlapReport,
    SubnetCapabilities,
    detectCapabilityOverlaps,
    detect_capability_overlaps,
)


def _sample():
    return [
        (4, ["inference", "compute", "storage"]),
        (76, ["agents", "applications", "inference"]),
        (53, ["applications", "agents"]),
        (21, ["storage"]),
    ]


# --- happy paths -----------------------------------------------------------------


def test_happy_path_reports_every_overlapping_pair():
    report = detect_capability_overlaps(_sample())

    assert isinstance(report, CapabilityOverlapReport)
    assert [s.netuid for s in report.subnets] == [4, 21, 53, 76]
    assert report.pairs_checked == 6
    assert report.has_overlaps

    by_pair = {(o.netuid_a, o.netuid_b): o for o in report.overlaps}
    assert set(by_pair) == {(4, 21), (4, 76), (53, 76)}

    # Subnets are always reported with the lower netuid first.
    assert by_pair[(4, 76)] == CapabilityOverlap(
        netuid_a=4,
        netuid_b=76,
        shared=("inference",),
        intersection_size=1,
        union_size=5,
        coefficient=0.2,
    )
    assert by_pair[(4, 21)] == CapabilityOverlap(
        netuid_a=4,
        netuid_b=21,
        shared=("storage",),
        intersection_size=1,
        union_size=3,
        coefficient=0.3333,
    )
    assert by_pair[(53, 76)] == CapabilityOverlap(
        netuid_a=53,
        netuid_b=76,
        shared=("agents", "applications"),
        intersection_size=2,
        union_size=3,
        coefficient=0.6667,
    )


def test_ranked_report_orders_by_coefficient_then_shared_count_then_netuids():
    report = detect_capability_overlaps(_sample())

    assert report.ranked == (
        CapabilityOverlap(53, 76, ("agents", "applications"), 2, 3, 0.6667),
        CapabilityOverlap(4, 21, ("storage",), 1, 3, 0.3333),
        CapabilityOverlap(4, 76, ("inference",), 1, 5, 0.2),
    )
    assert report.top_overlap == report.ranked[0]
    assert report.overlaps == tuple(sorted(report.overlaps, key=lambda o: (o.netuid_a, o.netuid_b)))


def test_tie_on_coefficient_prefers_more_shared_capabilities():
    report = detect_capability_overlaps(
        [
            (1, ["a", "b"]),
            (2, ["c", "d"]),
            (3, ["a", "b", "c", "d"]),
        ]
    )
    # (1, 3) shares 2 of 4 -> 0.5; (2, 3) shares 2 of 4 -> 0.5; (1, 2) shares none.
    ranked = report.ranked
    assert [o.coefficient for o in ranked] == [0.5, 0.5]
    assert [(o.netuid_a, o.netuid_b, o.intersection_size) for o in ranked] == [
        (1, 3, 2),
        (2, 3, 2),
    ]
    # (1, 3) and (2, 3) tie on coefficient and shared count; netuid tie-break applies.
    assert (ranked[0].netuid_a, ranked[0].netuid_b) == (1, 3)


def test_tie_on_everything_is_broken_by_lower_netuid_pair():
    report = detect_capability_overlaps(
        [
            (10, ["x"]),
            (11, ["x"]),
            (20, ["x"]),
            (21, ["x"]),
        ]
    )
    assert [(o.netuid_a, o.netuid_b) for o in report.ranked] == [
        (10, 11),
        (10, 20),
        (10, 21),
        (11, 20),
        (11, 21),
        (20, 21),
    ]
    assert all(o.coefficient == 1.0 for o in report.ranked)


def test_identical_sets_have_coefficient_one():
    report = detect_capability_overlaps([(1, ["agents", "inference"]), (2, ["inference", "agents"])])
    assert report.ranked == (
        CapabilityOverlap(1, 2, ("agents", "inference"), 2, 2, 1.0),
    )


def test_disjoint_sets_report_no_overlaps():
    report = detect_capability_overlaps([(1, ["compute"]), (2, ["agents"]), (3, ["storage"])])
    assert report.overlaps == ()
    assert report.ranked == ()
    assert report.top_overlap is None
    assert not report.has_overlaps
    assert report.pairs_checked == 3
    assert len(report.subnets) == 3


def test_coefficient_is_rounded_to_four_decimals():
    report = detect_capability_overlaps([(1, ["a", "b"]), (2, ["a", "c", "d"])])
    overlap = report.top_overlap
    assert overlap.intersection_size == 1
    assert overlap.union_size == 4
    assert overlap.coefficient == 0.25

    report = detect_capability_overlaps([(1, ["a"]), (2, ["a", "b", "c"])])
    assert report.top_overlap.coefficient == round(1 / 3, OVERLAP_PRECISION) == 0.3333


# --- normalisation and order independence -----------------------------------------


def test_capabilities_are_normalised_to_sorted_lowercase_unique():
    report = detect_capability_overlaps([(1, ["  Agents ", "AGENTS", "inference", "inference "])])
    subnet = report.subnets[0]
    assert subnet == SubnetCapabilities(1, ("agents", "inference"))
    assert subnet.capabilities == ("agents", "inference")
    assert isinstance(subnet.capabilities, tuple)


def test_input_order_does_not_change_report():
    forward = detect_capability_overlaps(_sample())
    backward = detect_capability_overlaps(list(reversed(_sample())))
    assert forward == backward
    assert forward.to_json() == backward.to_json()


def test_shared_capabilities_are_sorted_lexically():
    report = detect_capability_overlaps([(1, ["zeta", "alpha", "mid"]), (2, ["mid", "zeta", "alpha"])])
    assert report.top_overlap.shared == ("alpha", "mid", "zeta")


def test_accepts_generators():
    report = detect_capability_overlaps(iter(_sample()))
    assert report == detect_capability_overlaps(_sample())


def test_accepts_subnet_capabilities_instances():
    items = [
        SubnetCapabilities(4, ["inference", "storage"]),
        SubnetCapabilities(76, ["agents", "inference"]),
    ]
    report = detect_capability_overlaps(items)
    assert report.top_overlap == CapabilityOverlap(4, 76, ("inference",), 1, 3, 0.3333)


def test_accepts_mappings():
    report = detect_capability_overlaps(
        [
            {"netuid": 4, "capabilities": ["inference"]},
            {"netuid": 76, "capabilities": ["inference", "agents"]},
        ]
    )
    assert report.top_overlap == CapabilityOverlap(4, 76, ("inference",), 1, 2, 0.5)


def test_lists_and_sets_are_both_accepted():
    report = detect_capability_overlaps(
        [
            (1, {"a", "b"}),
            (2, frozenset({"b", "c"})),
        ]
    )
    assert report.top_overlap == CapabilityOverlap(1, 2, ("b",), 1, 3, 0.3333)


# --- edge cases -------------------------------------------------------------------


def test_empty_input():
    report = detect_capability_overlaps([])
    assert report.subnets == ()
    assert report.overlaps == ()
    assert report.ranked == ()
    assert report.pairs_checked == 0
    assert not report.has_overlaps
    assert report.to_dict() == {"subnets": [], "overlaps": [], "ranked": []}


def test_single_subnet_has_no_pairs():
    report = detect_capability_overlaps([(1, ["inference"])])
    assert report.pairs_checked == 0
    assert report.overlaps == ()
    assert report.ranked == ()


def test_subnet_with_empty_capability_set_never_overlaps():
    report = detect_capability_overlaps([(1, []), (2, []), (3, ["inference"])])
    assert [s.netuid for s in report.subnets] == [1, 2, 3]
    assert report.subnets[0].capabilities == ()
    assert report.overlaps == ()
    assert report.ranked == ()


def test_netuid_bounds_are_inclusive():
    report = detect_capability_overlaps([(0, ["a"]), (MAX_NETUID, ["a"])])
    assert report.top_overlap == CapabilityOverlap(0, MAX_NETUID, ("a",), 1, 1, 1.0)


def test_duplicate_capabilities_do_not_inflate_counts():
    report = detect_capability_overlaps(
        [(1, ["a", "a", "a", "b"]), (2, ["a", "a", "c"])]
    )
    overlap = report.top_overlap
    assert overlap.shared == ("a",)
    assert overlap.intersection_size == 1
    assert overlap.union_size == 3
    assert overlap.coefficient == 0.3333


def test_overlap_for_lookup_is_order_independent():
    report = detect_capability_overlaps(_sample())
    assert report.overlap_for(53, 76) == report.overlap_for(76, 53)
    assert report.overlap_for(4, 53) is None
    assert report.overlap_for(4, 4) is None


def test_scales_to_many_subnets():
    subnets = [(i, [f"cap{i % 5}", "common"]) for i in range(60)]
    report = detect_capability_overlaps(subnets)
    assert report.pairs_checked == 60 * 59 // 2
    assert len(report.overlaps) == report.pairs_checked
    assert report.top_overlap.coefficient == 1.0


# --- serialisation ----------------------------------------------------------------


def test_to_dict_shape():
    report = detect_capability_overlaps([(1, ["b", "a"]), (2, ["a"])])
    payload = report.to_dict()
    assert payload["subnets"] == [
        {"netuid": 1, "capabilities": ["a", "b"]},
        {"netuid": 2, "capabilities": ["a"]},
    ]
    assert payload["overlaps"] == [
        {
            "netuid_a": 1,
            "netuid_b": 2,
            "shared": ["a"],
            "intersection_size": 1,
            "union_size": 2,
            "coefficient": 0.5,
        }
    ]
    assert payload["ranked"] == payload["overlaps"]


def test_to_json_is_valid_deterministic_and_sorted():
    report = detect_capability_overlaps(_sample())
    text = report.to_json()
    assert text == detect_capability_overlaps(list(reversed(_sample()))).to_json()
    assert text.endswith("}\n")
    parsed = json.loads(text)
    assert parsed == report.to_dict()


def test_overlap_to_dict():
    overlap = CapabilityOverlap(1, 2, ("a",), 1, 4, 0.25)
    assert overlap.to_dict() == {
        "netuid_a": 1,
        "netuid_b": 2,
        "shared": ["a"],
        "intersection_size": 1,
        "union_size": 4,
        "coefficient": 0.25,
    }


# --- aliases and exports ----------------------------------------------------------


def test_camel_case_alias_matches_snake_case():
    assert detectCapabilityOverlaps(_sample()) == detect_capability_overlaps(_sample())
    assert detectCapabilityOverlaps([(1, ["a"])]).to_dict() == detect_capability_overlaps(
        [(1, ["a"])]
    ).to_dict()


def test_alias_is_exported():
    module = sys.modules[CapabilityOverlap.__module__]
    assert "detectCapabilityOverlaps" in module.__all__
    assert "CapabilityOverlap" in module.__all__
    assert "detect_capability_overlaps" in module.__all__


def test_subnet_capabilities_normalises_on_construction():
    subnet = SubnetCapabilities(5, ["B", "a", "A"])
    assert subnet.capabilities == ("a", "b")


# --- validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad, exc, match",
    [
        ([(True, ["a"])], TypeError, "netuid"),
        ([(1, ["a"]), (2.0, ["b"])], TypeError, "netuid"),
        ([("1", ["a"])], TypeError, "netuid"),
        ([(-1, ["a"])], ValueError, "netuid"),
        ([(MAX_NETUID + 1, ["a"])], ValueError, "netuid"),
        ([(1, "inference")], TypeError, "capabilities"),
        ([(1, {"inference": True})], TypeError, "capabilities"),
        ([(1, [1])], TypeError, "capability"),
        ([(1, ["inference", ""])], ValueError, "capability"),
        ([(1, ["inference", "   "])], ValueError, "capability"),
        ([(1, ["inference"]), (1, ["agents"])], ValueError, "duplicate netuid 1"),
        (["not-a-pair"], TypeError, "expected"),
        ([(1, ["a"], "extra")], TypeError, "expected"),
        (["ab"], TypeError, "expected"),
        ([{"netuid": 1}], ValueError, "missing required key 'capabilities'"),
        ([{"capabilities": ["a"]}], ValueError, "missing required key 'netuid'"),
        ([{"netuid": 1, "capabilities": "agents"}], TypeError, "capabilities"),
        ([{"netuid": "1", "capabilities": ["a"]}], TypeError, "netuid"),
        ({"netuid": 1, "capabilities": ["a"]}, TypeError, "iterable"),
        ("abc", TypeError, "iterable"),
        (None, TypeError, "iterable"),
        (5, TypeError, "iterable"),
    ],
)
def test_rejects_malformed_input(bad, exc, match):
    with pytest.raises(exc, match=match):
        detect_capability_overlaps(bad)


def test_malformed_subnet_capabilities_raises():
    with pytest.raises(TypeError, match="capabilities"):
        SubnetCapabilities(1, "inference")
    with pytest.raises(ValueError, match="netuid"):
        SubnetCapabilities(-1, ["a"])


# --- hygiene ----------------------------------------------------------------------


def test_module_uses_only_the_standard_library():
    source = Path(sys.modules[CapabilityOverlap.__module__].__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names
    assert "from __future__ import annotations" in source
