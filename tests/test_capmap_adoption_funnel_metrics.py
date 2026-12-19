import dataclasses

import pytest

from subnet_upgrade_radar.capability_map.adoption_funnel_metrics import (
    STAGES,
    FunnelStageMetrics,
    compute_adoption_funnel,
)


def _entry(subnet_uid, reviewed=False, benchmarked=False, composed=False):
    return {
        "subnet_uid": subnet_uid,
        "partner_reviewed": reviewed,
        "independently_benchmarked": benchmarked,
        "composed_in_pipeline": composed,
    }


def _sample_entries():
    return [
        _entry(1, True, True, True),
        _entry(4, True, True, False),
        _entry(19, True, False, False),
        _entry(52, True, True, True),
        _entry(56, False, False, False),
        _entry(64, True, True, False),
        _entry(8, False, False, False),
        _entry(9, True, False, False),
    ]


def test_happy_path_counts_and_conversions():
    funnel = compute_adoption_funnel(_sample_entries())
    assert funnel.stages == (
        FunnelStageMetrics("listed", 8, 100.0, 100.0, False),
        FunnelStageMetrics("partner_reviewed", 6, 75.0, 75.0, False),
        FunnelStageMetrics("independently_benchmarked", 4, 66.7, 50.0, False),
        FunnelStageMetrics("composed_in_pipeline", 2, 50.0, 25.0, False),
    )
    assert funnel.bottleneck_alerts == ()


def test_stage_order_matches_funnel():
    funnel = compute_adoption_funnel(_sample_entries())
    assert tuple(m.stage for m in funnel.stages) == STAGES
    assert funnel.stage("partner_reviewed").count == 6
    with pytest.raises(KeyError):
        funnel.stage("unknown")


def test_bottleneck_alert_below_threshold():
    funnel = compute_adoption_funnel(_sample_entries(), alert_below_pct=70.0)
    assert [m.stage for m in funnel.stages if m.is_bottleneck] == [
        "independently_benchmarked",
        "composed_in_pipeline",
    ]
    assert funnel.bottleneck_alerts == (
        "Bottleneck at independently_benchmarked: 4/6 subnets (66.7%) advanced "
        "from partner_reviewed, below the 70.0% threshold.",
        "Bottleneck at composed_in_pipeline: 2/4 subnets (50.0%) advanced "
        "from independently_benchmarked, below the 70.0% threshold.",
    )


def test_conversion_equal_to_threshold_is_not_a_bottleneck():
    funnel = compute_adoption_funnel(_sample_entries(), alert_below_pct=50.0)
    assert not funnel.stage("composed_in_pipeline").is_bottleneck


def test_zero_threshold_disables_alerts():
    entries = [_entry(1), _entry(2)]
    funnel = compute_adoption_funnel(entries, alert_below_pct=0)
    assert funnel.bottleneck_alerts == ()


def test_funnel_is_strict_and_skipped_stages_do_not_count():
    entries = [
        _entry(1, reviewed=False, benchmarked=True, composed=True),
        _entry(2, reviewed=True, benchmarked=False, composed=True),
    ]
    funnel = compute_adoption_funnel(entries)
    assert [m.count for m in funnel.stages] == [2, 1, 0, 0]


def test_missing_flags_default_to_false():
    funnel = compute_adoption_funnel([{"subnet_uid": 3}, {"subnet_uid": 7, "partner_reviewed": True}])
    assert [m.count for m in funnel.stages] == [2, 1, 0, 0]
    assert funnel.stage("partner_reviewed").conversion_from_previous_pct == 50.0


def test_empty_entries_yield_zero_metrics_without_alerts():
    funnel = compute_adoption_funnel([])
    assert funnel.stages == tuple(FunnelStageMetrics(stage, 0, 0.0, 0.0, False) for stage in STAGES)
    assert funnel.bottleneck_alerts == ()


def test_alerts_stop_once_a_stage_is_empty():
    funnel = compute_adoption_funnel([_entry(1), _entry(2)])
    assert funnel.bottleneck_alerts == (
        "Bottleneck at partner_reviewed: 0/2 subnets (0.0%) advanced from listed, below the 50.0% threshold.",
    )
    assert funnel.stage("independently_benchmarked").conversion_from_previous_pct == 0.0
    assert not funnel.stage("independently_benchmarked").is_bottleneck


def test_full_adoption_reports_one_hundred_percent():
    funnel = compute_adoption_funnel([_entry(1, True, True, True), _entry(2, True, True, True)])
    assert all(m.conversion_from_previous_pct == 100.0 for m in funnel.stages)
    assert all(m.conversion_from_listed_pct == 100.0 for m in funnel.stages)


def test_accepts_generators_and_is_deterministic():
    first = compute_adoption_funnel(e for e in _sample_entries())
    second = compute_adoption_funnel(list(reversed(_sample_entries())))
    assert first == second


def test_extra_fields_never_leak_into_output():
    entry = _entry(1, True)
    entry["maintainer"] = "PERSON-NAME-SENTINEL"
    funnel = compute_adoption_funnel([entry, _entry(2)], alert_below_pct=100.0)
    assert "SENTINEL" not in repr(funnel)


def test_metrics_are_frozen():
    metrics = compute_adoption_funnel(_sample_entries()).stages[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        metrics.count = 0


@pytest.mark.parametrize("subnet_uid", [None, -1, "1", True, 1.0])
def test_invalid_subnet_uid_rejected(subnet_uid):
    with pytest.raises(ValueError, match="subnet_uid"):
        compute_adoption_funnel([{"subnet_uid": subnet_uid}])


def test_duplicate_subnet_uid_rejected():
    with pytest.raises(ValueError, match="duplicate subnet_uid 4"):
        compute_adoption_funnel([_entry(4), _entry(4, True)])


def test_non_boolean_flag_rejected():
    with pytest.raises(ValueError, match="partner_reviewed must be a boolean"):
        compute_adoption_funnel([{"subnet_uid": 1, "partner_reviewed": "yes"}])


def test_non_mapping_entry_rejected():
    with pytest.raises(TypeError):
        compute_adoption_funnel([(1, True, True, True)])


@pytest.mark.parametrize("threshold", [-0.1, 100.1, True, "50"])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="alert_below_pct"):
        compute_adoption_funnel([], alert_below_pct=threshold)
