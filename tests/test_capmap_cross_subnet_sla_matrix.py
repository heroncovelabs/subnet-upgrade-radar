import math

import pytest

from subnet_upgrade_radar.capability_map.cross_subnet_sla_matrix import (
    CompositeSlaReport,
    LayerSla,
    evaluate_composite_sla,
)


def _chain():
    return [
        LayerSla("inference", 0.99, 800),
        LayerSla("storage", 0.999, 150),
        LayerSla("verification", 0.995, 50),
    ]


def test_composite_availability_is_product_of_layers():
    report = evaluate_composite_sla(_chain())
    assert isinstance(report, CompositeSlaReport)
    assert math.isclose(report.composite_availability, 0.99 * 0.999 * 0.995)
    assert math.isclose(report.composite_failure_rate, 1 - 0.99 * 0.999 * 0.995)


def test_composite_p95_latency_is_sum_upper_bound():
    report = evaluate_composite_sla(_chain())
    assert report.composite_p95_latency_ms == 1000.0
    assert [row.latency_share for row in report.layers] == [0.8, 0.15, 0.05]


def test_weakest_link_is_lowest_availability():
    assert evaluate_composite_sla(_chain()).weakest_link == "inference"


def test_weakest_link_tie_picks_earliest_layer():
    chain = [LayerSla("a", 0.999, 1), LayerSla("b", 0.98, 1), LayerSla("c", 0.98, 1)]
    assert evaluate_composite_sla(chain).weakest_link == "b"


def test_failure_budget_propagates_along_chain():
    report = evaluate_composite_sla(_chain())
    inference, storage, verification = report.layers
    assert [row.name for row in report.layers] == ["inference", "storage", "verification"]
    assert inference.reach_probability == 1.0
    assert math.isclose(storage.reach_probability, 0.99)
    assert math.isclose(verification.reach_probability, 0.99 * 0.999)
    assert math.isclose(inference.failure_contribution, 0.01)
    assert math.isclose(storage.failure_contribution, 0.99 * 0.001)
    assert math.isclose(verification.failure_contribution, 0.99 * 0.999 * 0.005)
    total = sum(row.failure_contribution for row in report.layers)
    assert math.isclose(total, report.composite_failure_rate)
    assert math.isclose(sum(row.failure_share for row in report.layers), 1.0)
    assert inference.failure_share > verification.failure_share > storage.failure_share


def test_target_budget_met():
    report = evaluate_composite_sla(_chain(), target_availability=0.98)
    assert math.isclose(report.failure_budget, 0.02)
    assert math.isclose(report.budget_consumed, report.composite_failure_rate / 0.02)
    assert report.budget_consumed < 1
    assert report.meets_target is True


def test_target_budget_exceeded():
    report = evaluate_composite_sla(_chain(), target_availability=0.999)
    assert report.budget_consumed > 1
    assert report.meets_target is False


def test_no_target_leaves_budget_fields_unset():
    report = evaluate_composite_sla(_chain())
    assert report.target_availability is None
    assert report.failure_budget is None
    assert report.budget_consumed is None
    assert report.meets_target is None


def test_single_layer_chain():
    report = evaluate_composite_sla([LayerSla("inference", 0.9, 120)])
    assert report.composite_availability == 0.9
    assert report.composite_p95_latency_ms == 120.0
    assert report.weakest_link == "inference"
    assert math.isclose(report.layers[0].failure_share, 1.0)
    assert report.layers[0].latency_share == 1.0


def test_perfect_layers_have_zero_failure_shares():
    report = evaluate_composite_sla([LayerSla("a", 1, 0), LayerSla("b", 1.0, 0)])
    assert report.composite_availability == 1.0
    assert report.composite_failure_rate == 0.0
    assert report.composite_p95_latency_ms == 0.0
    assert all(row.failure_share == 0.0 for row in report.layers)
    assert all(row.latency_share == 0.0 for row in report.layers)


def test_fully_down_layer_blocks_downstream_layers():
    report = evaluate_composite_sla([LayerSla("a", 0.0, 10), LayerSla("b", 0.5, 10)])
    assert report.composite_availability == 0.0
    assert report.layer("a").failure_share == 1.0
    assert report.layer("b").reach_probability == 0.0
    assert report.layer("b").failure_contribution == 0.0
    assert report.weakest_link == "a"


def test_layer_lookup_and_missing_layer():
    report = evaluate_composite_sla(_chain())
    assert report.layer("storage").availability == 0.999
    with pytest.raises(KeyError):
        report.layer("missing")


def test_accepts_generator_and_is_deterministic():
    first = evaluate_composite_sla(layer for layer in _chain())
    second = evaluate_composite_sla(_chain())
    assert first == second


def test_layer_name_is_stripped_and_values_normalised():
    layer = LayerSla("  storage ", 1, 5)
    assert layer.name == "storage"
    assert isinstance(layer.availability, float)
    assert isinstance(layer.p95_latency_ms, float)
    assert math.isclose(LayerSla("x", 0.97, 1).failure_rate, 0.03)


@pytest.mark.parametrize("name", ["", "   ", None, 3])
def test_layer_rejects_bad_name(name):
    with pytest.raises(ValueError):
        LayerSla(name, 0.9, 1)


@pytest.mark.parametrize("availability", [-0.01, 1.01, math.nan, math.inf, True, "0.9", None])
def test_layer_rejects_bad_availability(availability):
    with pytest.raises(ValueError):
        LayerSla("a", availability, 1)


@pytest.mark.parametrize("latency", [-1, math.nan, math.inf, False, "5", None])
def test_layer_rejects_bad_latency(latency):
    with pytest.raises(ValueError):
        LayerSla("a", 0.9, latency)


def test_rejects_empty_chain():
    with pytest.raises(ValueError, match="at least one layer"):
        evaluate_composite_sla([])


def test_rejects_non_layer_items():
    with pytest.raises(ValueError, match="expected LayerSla"):
        evaluate_composite_sla([{"name": "a", "availability": 0.9, "p95_latency_ms": 1}])


def test_rejects_duplicate_layer_names():
    with pytest.raises(ValueError, match="duplicate layer name: a"):
        evaluate_composite_sla([LayerSla("a", 0.9, 1), LayerSla(" a ", 0.8, 1)])


@pytest.mark.parametrize("target", [0, 1, 1.0, -0.5, 1.5, math.nan, "0.9", True])
def test_rejects_bad_target(target):
    with pytest.raises(ValueError):
        evaluate_composite_sla(_chain(), target_availability=target)
