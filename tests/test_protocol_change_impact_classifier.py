import pytest

from subnet_upgrade_radar.protocol_change_impact_classifier import (
    ImpactClassification,
    classifyProtocolChangeImpact,
)


def test_empty():
    out = classifyProtocolChangeImpact([])
    assert out["classifications"] == []
    assert out["summary"]["overall"] == "none"
    assert out["summary"]["total"] == 0


def test_breaking_and_ids():
    out = classifyProtocolChangeImpact(
        [{"id": "a", "kind": "call_removed", "surface": "extrinsic"}, {"kind": "call_added"}]
    )
    first, second = out["classifications"]
    assert isinstance(first, ImpactClassification)
    assert first.impact == "breaking" and first.change_id == "a"
    assert second.impact == "compatible" and second.change_id == "change-1"
    assert out["summary"]["overall"] == "breaking"
    assert out["summary"]["breaking_ids"] == ["a"]
    assert out["summary"]["counts"]["compatible"] == 1


def test_surface_escalation_and_normalization():
    out = classifyProtocolChangeImpact(
        [
            {"kind": "Default_Changed", "surfaces": ["Storage", "storage", "docs"]},
            {"kind": "default_changed", "surface": "docs"},
        ]
    )
    a, b = out["classifications"]
    assert a.impact == "breaking" and a.surfaces == ("docs", "storage")
    assert b.impact == "risky"


def test_additive_change_not_escalated():
    out = classifyProtocolChangeImpact([{"kind": "call_added", "surface": "extrinsic"}])
    assert out["classifications"][0].impact == "compatible"


def test_unknown_kind_and_none_kind():
    out = classifyProtocolChangeImpact([{"kind": "weird"}, {"kind": "docs_changed"}])
    assert [c.impact for c in out["classifications"]] == ["risky", "none"]


def test_deterministic():
    data = [{"kind": "fee_changed", "surfaces": {"rpc", "axon"}}]
    assert classifyProtocolChangeImpact(data) == classifyProtocolChangeImpact(data)


@pytest.mark.parametrize("bad", [None, "x", {"kind": "a"}])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        classifyProtocolChangeImpact(bad)


@pytest.mark.parametrize(
    "change", [{}, {"kind": ""}, {"kind": "x", "surface": 3}, {"kind": "x", "surfaces": 5}]
)
def test_bad_change(change):
    with pytest.raises(ValueError):
        classifyProtocolChangeImpact([change])
