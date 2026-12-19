import math

import pytest

from subnet_upgrade_radar.capability_map.phase_gate_evaluator import (
    GATES,
    PHASE_NAMES,
    PhaseGateInput,
    PhaseGateVerdict,
    evaluate_phase_gates,
)

PHASE_2_EVIDENCE = {"mapped_capabilities": 10, "baseline_coverage": 0.8}
PHASE_3_EVIDENCE = {**PHASE_2_EVIDENCE, "verified_pipelines": 3, "pipeline_reproduction_rate": 0.9}
PHASE_4_EVIDENCE = {**PHASE_3_EVIDENCE, "multi_subnet_workflows": 2, "swap_success_rate": 0.95}


def test_no_evidence_stays_in_phase_one_with_every_first_gate_criterion_unmeasured():
    verdict = evaluate_phase_gates({})
    assert isinstance(verdict, PhaseGateVerdict)
    assert (verdict.phase, verdict.phase_name, verdict.next_phase) == (1, "Map & Baseline", 2)
    assert verdict.unmet_messages == (
        "mapped_capabilities >= 10 (not measured)",
        "baseline_coverage >= 0.8 (not measured)",
    )


@pytest.mark.parametrize(
    ("metrics", "phase"),
    [(PHASE_2_EVIDENCE, 2), (PHASE_3_EVIDENCE, 3), (PHASE_4_EVIDENCE, 4)],
)
def test_meeting_gates_exactly_at_threshold_advances(metrics, phase):
    verdict = evaluate_phase_gates(metrics)
    assert verdict.phase == phase
    assert verdict.phase_name == PHASE_NAMES[phase]


def test_phase_two_lists_exact_unmet_pipeline_criteria():
    verdict = evaluate_phase_gates({**PHASE_2_EVIDENCE, "verified_pipelines": 1, "pipeline_reproduction_rate": 0.95})
    assert (verdict.phase, verdict.next_phase) == (2, 3)
    assert verdict.phase_name == "Verified Composable Pipelines"
    assert verdict.unmet_messages == ("verified_pipelines >= 3 (measured 1)",)
    [unmet] = verdict.unmet_criteria
    assert (unmet.criterion.metric, unmet.criterion.threshold, unmet.measured) == ("verified_pipelines", 3, 1)


def test_phase_three_lists_unmet_swap_criteria():
    verdict = evaluate_phase_gates({**PHASE_3_EVIDENCE, "multi_subnet_workflows": 5, "swap_success_rate": 0.949})
    assert verdict.phase == 3
    assert verdict.phase_name == "Swappable Multi-Subnet Workflows"
    assert verdict.unmet_messages == ("swap_success_rate >= 0.95 (measured 0.949)",)


def test_final_phase_has_no_next_phase_or_unmet_criteria():
    verdict = evaluate_phase_gates(PHASE_4_EVIDENCE)
    assert verdict.phase_name == "Open Ecosystem Parity"
    assert verdict.next_phase is None
    assert verdict.unmet_criteria == ()
    assert all(result.passed for result in verdict.gates)


def test_gates_are_sequential_later_evidence_cannot_skip_unmet_gate():
    metrics = {**PHASE_4_EVIDENCE, "baseline_coverage": 0.79}
    verdict = evaluate_phase_gates(metrics)
    assert verdict.phase == 1
    assert verdict.unmet_messages == ("baseline_coverage >= 0.8 (measured 0.79)",)
    assert [result.passed for result in verdict.gates] == [False, True, True]


def test_every_gate_reports_its_own_unmet_criteria():
    verdict = evaluate_phase_gates({"mapped_capabilities": 3, "swap_success_rate": 1.0})
    unmet = [[item.message for item in result.unmet] for result in verdict.gates]
    assert unmet == [
        ["mapped_capabilities >= 10 (measured 3)", "baseline_coverage >= 0.8 (not measured)"],
        ["verified_pipelines >= 3 (not measured)", "pipeline_reproduction_rate >= 0.9 (not measured)"],
        ["multi_subnet_workflows >= 2 (not measured)"],
    ]
    assert [(r.gate.from_phase, r.gate.to_phase) for r in verdict.gates] == [(1, 2), (2, 3), (3, 4)]


def test_zero_measurement_is_unmet_but_reported_as_measured():
    verdict = evaluate_phase_gates({"mapped_capabilities": 0, "baseline_coverage": 0})
    assert verdict.unmet_messages == (
        "mapped_capabilities >= 10 (measured 0)",
        "baseline_coverage >= 0.8 (measured 0)",
    )


def test_explicit_none_is_treated_as_unmeasured():
    verdict = evaluate_phase_gates({**PHASE_2_EVIDENCE, "mapped_capabilities": None})
    assert verdict.phase == 1
    assert verdict.unmet_messages == ("mapped_capabilities >= 10 (not measured)",)


def test_accepts_phase_gate_input_and_mapping_equivalently():
    from_input = evaluate_phase_gates(PhaseGateInput(**PHASE_3_EVIDENCE))
    from_mapping = evaluate_phase_gates(PHASE_3_EVIDENCE)
    assert from_input == from_mapping


def test_evaluation_is_deterministic():
    metrics = {"mapped_capabilities": 12, "baseline_coverage": 0.5}
    assert evaluate_phase_gates(metrics) == evaluate_phase_gates(dict(metrics))


@pytest.mark.parametrize("key", ["target_date", "phase_2_deadline", "quarter"])
def test_calendar_inputs_are_rejected(key):
    with pytest.raises(ValueError, match=f"unknown metrics: {key}"):
        evaluate_phase_gates({**PHASE_4_EVIDENCE, key: "2027-01-01"})


def test_unknown_metrics_are_listed_sorted():
    with pytest.raises(ValueError, match="unknown metrics: a_metric, z_metric"):
        evaluate_phase_gates({"z_metric": 1, "a_metric": 2})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mapped_capabilities": -1},
        {"mapped_capabilities": 2.5},
        {"verified_pipelines": True},
        {"multi_subnet_workflows": "3"},
        {"baseline_coverage": 1.01},
        {"pipeline_reproduction_rate": -0.1},
        {"swap_success_rate": math.nan},
        {"swap_success_rate": math.inf},
        {"baseline_coverage": False},
        {"baseline_coverage": "0.9"},
    ],
)
def test_invalid_metric_values_raise(kwargs):
    with pytest.raises(ValueError):
        PhaseGateInput(**kwargs)
    with pytest.raises(ValueError):
        evaluate_phase_gates(kwargs)


def test_integer_rate_bounds_are_accepted():
    assert evaluate_phase_gates({"mapped_capabilities": 10, "baseline_coverage": 1}).phase == 2


@pytest.mark.parametrize("metrics", [None, [("mapped_capabilities", 10)], "mapped_capabilities"])
def test_non_mapping_metrics_raise_type_error(metrics):
    with pytest.raises(TypeError):
        evaluate_phase_gates(metrics)


def test_gate_table_covers_each_transition_once():
    assert [(gate.from_phase, gate.to_phase) for gate in GATES] == [(1, 2), (2, 3), (3, 4)]
    assert sorted(PHASE_NAMES) == [1, 2, 3, 4]
