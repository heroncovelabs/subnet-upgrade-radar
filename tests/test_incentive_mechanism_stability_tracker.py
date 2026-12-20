import json
from decimal import Decimal, ROUND_DOWN, localcontext
from types import MappingProxyType

import pytest

from subnet_upgrade_radar.incentive_mechanism_stability_tracker import (
    DEFAULT_DECIMALS,
    DEFAULT_QUANTUM,
    DEFAULT_TOLERANCE,
    SCORE_DECIMALS,
    SCORE_QUANTUM,
    STATUS_STABLE,
    STATUS_UNSTABLE,
    TRANSITION_ADDED,
    TRANSITION_CHANGED,
    TRANSITION_REMOVED,
    TRANSITION_UNCHANGED,
    ParameterStability,
    StabilityReport,
    StabilityTransition,
    trackIncentiveStability,
    track_incentive_stability,
)


def by_name(report):
    return {entry.name: entry for entry in report.parameters}


def test_public_constants_are_consistent():
    assert DEFAULT_TOLERANCE == Decimal(0)
    assert DEFAULT_QUANTUM == Decimal("0.000001")
    assert DEFAULT_DECIMALS == 6
    assert SCORE_QUANTUM == Decimal("0.000001")
    assert SCORE_DECIMALS == 6
    assert STATUS_STABLE == "stable"
    assert STATUS_UNSTABLE == "unstable"
    assert (TRANSITION_ADDED, TRANSITION_REMOVED, TRANSITION_CHANGED, TRANSITION_UNCHANGED) == (
        "added",
        "removed",
        "changed",
        "unchanged",
    )


def test_snake_case_alias_is_the_same_function():
    assert track_incentive_stability is trackIncentiveStability


def test_happy_path_reports_change_counts_net_drift_and_scores():
    snapshots = [
        {"emission_split": 50, "kappa": "0.5", "tempo": 360},
        {"emission_split": 50, "kappa": "0.7", "tempo": 360},
        {"emission_split": 40, "kappa": "0.7", "tempo": 360},
    ]
    report = trackIncentiveStability(snapshots)

    assert isinstance(report, StabilityReport)
    assert report.snapshot_count == 3
    assert report.transition_count == 2
    assert report.parameter_count == 3
    assert report.tolerance == Decimal(0)
    assert report.parameter_names == ("emission_split", "kappa", "tempo")
    assert [entry.name for entry in report.parameters] == ["emission_split", "kappa", "tempo"]
    assert report.status == STATUS_UNSTABLE
    assert report.unstable_parameters == ("emission_split", "kappa")

    entries = by_name(report)
    assert entries["emission_split"] == ParameterStability(
        name="emission_split",
        first_value=Decimal("50"),
        last_value=Decimal("40"),
        change_count=1,
        added_count=0,
        removed_count=0,
        absent_count=0,
        net_drift=Decimal("-10.000000"),
        stability_score=Decimal("0.800000"),
    )
    assert entries["kappa"].first_value == Decimal("0.5")
    assert entries["kappa"].last_value == Decimal("0.7")
    assert entries["kappa"].change_count == 1
    assert entries["kappa"].net_drift == Decimal("0.2")
    assert entries["kappa"].stability_score == Decimal("0.800000")

    tempo = entries["tempo"]
    assert tempo.change_count == 0
    assert tempo.net_drift == Decimal("0")
    assert tempo.stability_score == Decimal("1")
    assert report.stable_parameters == ("tempo",)


def test_total_changes_sums_parameter_change_counts():
    report = trackIncentiveStability(
        [
            {"a": 1, "b": 2},
            {"a": 2, "b": 2},
            {"a": 3, "b": 3},
        ]
    )
    assert report.total_changes == 3
    assert sum(p.change_count for p in report.parameters) == 3
    assert trackIncentiveStability([]).total_changes == 0


def test_mapping_views_are_keyed_by_parameter_in_name_order():
    report = trackIncentiveStability([{"b": 1, "a": 10}, {"b": 2, "a": 10}])
    assert list(report.change_counts.items()) == [("a", 0), ("b", 1)]
    assert list(report.net_drifts.items()) == [("a", Decimal(0)), ("b", Decimal(1))]
    assert [name for name in report.stability_scores] == ["a", "b"]
    assert report.stability_scores["a"] == Decimal(1)
    assert report.change_counts == {"a": 0, "b": 1}


def test_transitions_record_added_removed_changed_and_unchanged_in_order():
    report = trackIncentiveStability(
        [
            {"a": 1, "b": 2},
            {"a": 1, "b": 3, "c": 4},
            {"b": 3, "c": 4},
        ]
    )
    assert report.transitions == (
        StabilityTransition(
            index=1, added=("c",), removed=(), changed=("b",), unchanged=("a",)
        ),
        StabilityTransition(
            index=2, added=(), removed=("a",), changed=(), unchanged=("b", "c")
        ),
    )
    assert [t.index for t in report.transitions] == [1, 2]


def test_single_snapshot_is_stable_with_full_score():
    report = trackIncentiveStability([{"kappa": "0.5"}])
    assert report.snapshot_count == 1
    assert report.transition_count == 0
    assert report.transitions == ()
    assert report.status == STATUS_STABLE
    assert report.unstable_parameters == ()
    entry = report.parameters[0]
    assert entry.change_count == 0
    assert entry.absent_count == 0
    assert entry.net_drift == Decimal(0)
    assert entry.stability_score == Decimal(1)


def test_empty_sequence_yields_empty_stable_report():
    report = trackIncentiveStability([])
    assert report.snapshot_count == 0
    assert report.transition_count == 0
    assert report.parameter_count == 0
    assert report.parameters == ()
    assert report.transitions == ()
    assert report.parameter_names == ()
    assert report.status == STATUS_STABLE
    assert report.unstable_parameters == ()
    assert len(report.report_digest) == 64


def test_identical_snapshots_are_stable_regardless_of_numeric_spelling():
    report = trackIncentiveStability(
        [
            {"kappa": 0.5, "split": "50"},
            {"kappa": Decimal("0.50"), "split": 50.0},
            {"kappa": "0.500", "split": Decimal(50)},
        ]
    )
    assert report.status == STATUS_STABLE
    assert report.unstable_parameters == ()
    assert report.stable_parameters == ("kappa", "split")
    assert all(entry.change_count == 0 for entry in report.parameters)
    assert all(entry.stability_score == Decimal(1) for entry in report.parameters)


def test_every_transition_changing_lowers_the_score():
    report = trackIncentiveStability([{"a": 1}, {"a": 2}, {"a": 3}])
    entry = report.parameters[0]
    assert entry.change_count == 2
    assert entry.first_value == Decimal(1)
    assert entry.last_value == Decimal(3)
    assert entry.net_drift == Decimal(2)
    # 1 - (change_count + absent_count) / (transitions + snapshots) = 1 - 2/5.
    assert entry.stability_score == Decimal("0.600000")
    assert report.status == STATUS_UNSTABLE


def test_absence_counts_as_changes_and_penalises_score():
    report = trackIncentiveStability([{"a": 1}, {}, {"a": 1}])
    entry = report.parameters[0]
    assert entry.change_count == 0
    assert entry.added_count == 1
    assert entry.removed_count == 1
    assert entry.absent_count == 1
    # 1 - (0 + 1) / (2 + 3) = 0.8
    assert entry.stability_score == Decimal("0.800000")
    assert report.status == STATUS_UNSTABLE
    assert report.unstable_parameters == ("a",)
    transitions = report.transitions
    assert transitions[0].removed == ("a",)
    assert transitions[1].added == ("a",)


def test_parameter_added_mid_sequence_counts_from_later_transitions():
    report = trackIncentiveStability([{"a": 1}, {"a": 1, "b": 5}, {"a": 1, "b": 5}])
    b = report.parameter("b")
    assert b is not None
    assert b.added_count == 1
    assert b.removed_count == 0
    assert b.absent_count == 1
    assert b.change_count == 0
    assert b.first_value == Decimal(5)
    assert b.net_drift == Decimal(0)
    # 1 - (0 + 1) / (2 + 3)
    assert b.stability_score == Decimal("0.800000")
    assert report.status == STATUS_UNSTABLE


def test_parameter_only_in_one_snapshot_still_reports_values_and_zero_drift():
    report = trackIncentiveStability([{}, {"solo": "7.5"}, {}])
    solo = report.parameter("solo")
    assert solo.first_value == Decimal("7.5")
    assert solo.last_value == Decimal("7.5")
    assert solo.net_drift == Decimal(0)
    assert solo.change_count == 0
    assert solo.absent_count == 2
    assert solo.added_count == 1
    assert solo.removed_count == 1
    # 1 - (0 + 2) / (2 + 3)
    assert solo.stability_score == Decimal("0.600000")


def test_absence_heavy_parameter_stays_within_unit_interval():
    report = trackIncentiveStability([{"a": 1}, {}, {"a": 1}, {}, {"a": 1}])
    entry = report.parameters[0]
    # 1 - (0 + 2) / (4 + 5) = 0.777778
    assert entry.stability_score == Decimal("0.777778")
    assert Decimal(0) <= entry.stability_score <= Decimal(1)


def test_negative_parameter_values_are_supported():
    report = trackIncentiveStability([{"a": -5}, {"a": -2}, {"a": 8}])
    entry = report.parameters[0]
    assert entry.first_value == Decimal(-5)
    assert entry.last_value == Decimal(8)
    assert entry.net_drift == Decimal(13)
    assert entry.change_count == 2
    assert entry.stability_score == Decimal("0.600000")


def test_parameter_names_are_stripped_casefolded_and_deduplicated_across_snapshots():
    report = trackIncentiveStability([{" Kappa ": 1}, {"KAPPA": 1}, {"kappa": 2}])
    assert report.parameter_names == ("kappa",)
    assert by_name(report)["kappa"].change_count == 1
    assert report.parameter("KAPPA") is report.parameter("kappa")
    assert report.parameter("missing") is None


def test_same_parameter_twice_in_one_snapshot_is_rejected():
    with pytest.raises(ValueError, match="more than once"):
        trackIncentiveStability([{"a": 1, "A": 2}])


def test_snapshots_may_be_iterables_of_pairs_and_mappings_proxies():
    report = trackIncentiveStability(
        [
            [("kappa", 1), ("split", 2)],
            (("kappa", 3), ("split", 2)),
            MappingProxyType({"kappa": 3, "split": 2}),
        ]
    )
    assert report.parameter_count == 2
    assert by_name(report)["kappa"].change_count == 1
    assert by_name(report)["split"].change_count == 0


def test_envelope_snapshots_read_the_inner_parameter_mapping():
    report = trackIncentiveStability(
        [
            {"subnet": 7, "block": 100, "parameters": {"kappa": "0.5", "split": 50}},
            {"subnet": 7, "block": 200, "hyperparameters": {"kappa": "0.6", "split": 50}},
            {"subnet": 7, "params": {"kappa": "0.6", "split": 50}},
        ]
    )
    assert report.parameter_names == ("kappa", "split")
    kappa = by_name(report)["kappa"]
    assert kappa.change_count == 1
    assert kappa.net_drift == Decimal("0.1")
    assert report.status == STATUS_UNSTABLE


def test_mapping_of_snapshots_is_compared_in_insertion_order():
    report = trackIncentiveStability(
        {
            "block-100": {"kappa": "0.5"},
            "block-200": {"kappa": "0.6"},
        }
    )
    assert report.snapshot_count == 2
    assert report.parameters[0].change_count == 1
    assert report.parameters[0].net_drift == Decimal("0.1")


def test_labeled_snapshot_tuples_use_the_mapping_body():
    report = trackIncentiveStability(
        [("epoch-1", {"a": 1}), ("epoch-2", {"a": 2})]
    )
    assert report.snapshot_count == 2
    assert report.parameters[0].change_count == 1
    assert report.parameters[0].net_drift == Decimal(1)


def test_snapshot_generator_is_consumed_in_order():
    report = trackIncentiveStability({"a": value} for value in (1, 2, 2))
    assert report.snapshot_count == 3
    assert report.parameters[0].change_count == 1
    assert report.parameters[0].net_drift == Decimal(1)


def test_tolerance_absorbs_small_moves_and_sets_drift_quantum():
    report = trackIncentiveStability(
        [{"a": "1.0000000"}, {"a": "1.0000005"}, {"a": "1.0000015"}],
        tolerance=Decimal("0.000001"),
    )
    entry = report.parameters[0]
    assert entry.change_count == 0
    assert report.status == STATUS_STABLE
    assert entry.stability_score == Decimal(1)
    assert report.tolerance == Decimal("0.000001")
    assert entry.net_drift == Decimal("0.000002")


def test_change_equal_to_tolerance_is_not_a_change_but_beyond_it_is():
    at_tolerance = trackIncentiveStability([{"a": "1"}, {"a": "1.000001"}], tolerance="0.000001")
    assert at_tolerance.parameters[0].change_count == 0
    assert at_tolerance.status == STATUS_STABLE
    beyond = trackIncentiveStability([{"a": "1"}, {"a": "1.000002"}], tolerance="0.000001")
    assert beyond.parameters[0].change_count == 1
    assert beyond.status == STATUS_UNSTABLE


def test_zero_tolerance_counts_any_distinct_value_and_uses_default_drift_quantum():
    report = trackIncentiveStability([{"a": 1}, {"a": "1.0000001"}], tolerance=0)
    entry = report.parameters[0]
    assert entry.change_count == 1
    assert report.status == STATUS_UNSTABLE
    assert report.tolerance == Decimal(0)
    assert entry.net_drift == Decimal(0)  # quantized to the 6-decimal drift quantum


def test_tolerance_aliases_and_string_values_are_accepted():
    by_epsilon = trackIncentiveStability([{"a": 1}, {"a": "1.0000004"}], epsilon="0.000001")
    by_tol = trackIncentiveStability([{"a": 1}, {"a": "1.0000004"}], tol=Decimal("0.000001"))
    assert by_epsilon == by_tol
    assert by_epsilon.status == STATUS_STABLE
    assert by_epsilon.tolerance == Decimal("0.000001")


def test_tolerance_negative_or_non_finite_is_rejected():
    with pytest.raises(ValueError, match="tolerance must be non-negative"):
        trackIncentiveStability([{"a": 1}], tolerance=-1)
    for bad in ("NaN", "Infinity", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance must be finite"):
            trackIncentiveStability([{"a": 1}], tolerance=bad)


def test_unexpected_keyword_arguments_are_rejected():
    with pytest.raises(TypeError, match="unexpected keyword"):
        trackIncentiveStability([{"a": 1}], bogus=1)


def test_report_is_immutable_and_its_sequences_are_tuples():
    report = trackIncentiveStability([{"a": 1}, {"a": 2}])
    assert isinstance(report.parameters, tuple)
    assert isinstance(report.transitions, tuple)
    assert isinstance(report.parameter_names, tuple)
    assert isinstance(report.unstable_parameters, tuple)
    with pytest.raises(AttributeError):
        report.status = STATUS_STABLE
    with pytest.raises(AttributeError):
        report.parameters[0].change_count = 0
    with pytest.raises(AttributeError):
        report.transitions[0].index = 0


def test_result_is_deterministic_across_repeated_runs_and_input_forms():
    snapshots = [{"b": 2, "a": 1}, {"a": 2, "b": 2}, {"a": 2, "b": "3"}]
    first = trackIncentiveStability(snapshots)
    second = trackIncentiveStability(snapshots)
    assert first == second
    assert first.report_digest == second.report_digest
    # Snapshot-internal key order does not matter.
    reordered = trackIncentiveStability([{"a": 1, "b": 2}, {"b": 2, "a": 2}, {"b": 3, "a": 2}])
    assert reordered == first


def test_different_content_produces_a_different_digest():
    first = trackIncentiveStability([{"a": 1}, {"a": 2}])
    second = trackIncentiveStability([{"a": 1}, {"a": 3}])
    assert first.report_digest != second.report_digest


def test_digest_matches_the_canonical_body_without_the_digest_field():
    import hashlib

    report = trackIncentiveStability([{"a": 1}, {"a": 2, "b": 3}])
    body = report.to_dict()
    digest = body.pop("report_digest")
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    expected = hashlib.blake2b(canonical.encode("utf-8"), digest_size=32).hexdigest()
    assert digest == expected == report.report_digest


def test_to_dict_is_json_serializable_and_totals_match():
    report = trackIncentiveStability([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    data = report.to_dict()
    assert data["snapshot_count"] == 2
    assert data["transition_count"] == 1
    assert data["parameter_count"] == 2
    assert data["tolerance"] == "0.000000"
    assert data["status"] == STATUS_UNSTABLE
    assert data["unstable_parameters"] == ["a"]
    assert data["parameter_names"] == ["a", "b"]
    assert [p["name"] for p in data["parameters"]] == ["a", "b"]
    assert [t["index"] for t in data["transitions"]] == [1]
    json.dumps(data)  # must not raise

    # to_dict items agree with the dataclass fields.
    first = report.parameters[0]
    assert data["parameters"][0] == first.to_dict()
    assert data["transitions"][0] == report.transitions[0].to_dict()


def test_caller_decimal_context_cannot_change_results():
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_DOWN
        low_precision = trackIncentiveStability(
            [{"a": "1"}, {"a": "2"}, {"a": "4"}], tolerance="0.1"
        )
    with localcontext() as ctx:
        ctx.prec = 60
        high_precision = trackIncentiveStability(
            [{"a": "1"}, {"a": "2"}, {"a": "4"}], tolerance="0.1"
        )
    assert low_precision == high_precision
    assert low_precision.parameters[0].net_drift == Decimal("3")


@pytest.mark.parametrize("bad", [None, 5, 1.5, True, Decimal(1), "abc", b"abc"])
def test_non_iterable_or_string_snapshot_sequence_is_rejected(bad):
    with pytest.raises(TypeError, match="snapshots must be an iterable of snapshots"):
        trackIncentiveStability(bad)


@pytest.mark.parametrize("bad", [None, 5, 1.5, True, "abc", b"abc"])
def test_scalar_snapshot_is_rejected(bad):
    with pytest.raises(TypeError, match="snapshot 0"):
        trackIncentiveStability([bad])


def test_malformed_pair_sequence_is_rejected():
    with pytest.raises(TypeError, match="snapshot 0"):
        trackIncentiveStability([["ab", "cd"]])
    with pytest.raises(TypeError, match="snapshot 0"):
        trackIncentiveStability([[[1, 2, 3]]])


@pytest.mark.parametrize("bad", [True, False])
def test_bool_values_are_rejected(bad):
    with pytest.raises(TypeError, match="must be a number, got bool"):
        trackIncentiveStability([{"a": bad}])


@pytest.mark.parametrize("bad", [object(), [1], {"x": 1}, None])
def test_unsupported_value_types_are_rejected(bad):
    with pytest.raises(TypeError, match="must be an int, Decimal, float or str"):
        trackIncentiveStability([{"a": bad}])


@pytest.mark.parametrize("bad", ["abc", "NaN", "Infinity", "-Infinity", "", " "])
def test_non_numeric_or_non_finite_string_values_are_rejected(bad):
    with pytest.raises(ValueError):
        trackIncentiveStability([{"a": bad}])


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_non_finite_numeric_values_are_rejected(bad):
    with pytest.raises(ValueError, match="must be finite"):
        trackIncentiveStability([{"a": bad}])


@pytest.mark.parametrize("bad", [1, None, b"a"])
def test_non_string_parameter_names_are_rejected(bad):
    with pytest.raises(TypeError, match="parameter names must be strings"):
        trackIncentiveStability([{bad: 1}])


@pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
def test_blank_parameter_names_are_rejected(bad):
    with pytest.raises(ValueError, match="must not be empty"):
        trackIncentiveStability([{bad: 1}])


def test_out_of_range_exponent_is_rejected():
    with pytest.raises(ValueError, match="out of the supported range"):
        trackIncentiveStability([{"a": "1e9999999"}])


def test_extreme_exponents_still_subtract_and_quantize_exactly():
    report = trackIncentiveStability([{"a": -1e300}, {"a": 1e300}])
    entry = report.parameters[0]
    assert entry.change_count == 1
    assert entry.net_drift == Decimal(2) * Decimal(10) ** 300
    assert not entry.net_drift.is_nan()

    wide = trackIncentiveStability([{"a": "1e999999"}, {"a": "1e-999999"}])
    assert wide.parameters[0].change_count == 1
    assert wide.parameters[0].net_drift < 0
    assert not wide.parameters[0].net_drift.is_nan()


def test_snapshot_counts_are_reported_for_the_offending_index():
    with pytest.raises(ValueError, match="snapshot 1 parameter 'a'"):
        trackIncentiveStability([{"a": 1}, {"a": "not-a-number"}])


def test_many_parameters_are_sorted_and_independent():
    snapshots = [
        {"z": 1, "m": 10, "a": 100},
        {"z": 1, "m": 11, "a": 100},
        {"z": 2, "m": 11, "a": 100},
    ]
    report = trackIncentiveStability(snapshots)
    assert report.parameter_names == ("a", "m", "z")
    entries = by_name(report)
    assert entries["a"].change_count == 0
    assert entries["a"].stability_score == Decimal(1)
    assert entries["m"].change_count == 1
    assert entries["m"].stability_score == Decimal("0.800000")
    assert entries["z"].change_count == 1
    assert entries["z"].stability_score == Decimal("0.800000")
    assert report.transitions[0].changed == ("m",)
    assert report.transitions[1].changed == ("z",)


def test_net_drift_is_last_minus_first_not_sum_of_steps():
    report = trackIncentiveStability([{"a": 10}, {"a": 15}, {"a": 12}, {"a": 20}])
    entry = report.parameters[0]
    assert entry.change_count == 3
    assert entry.net_drift == Decimal(10)
    # Every transition changed: 1 - 3 / (3 + 4) = 4/7.
    assert entry.stability_score == Decimal("0.571429")


def test_mixed_presence_and_changes_in_one_report():
    report = trackIncentiveStability(
        [
            {"alpha": 1, "beta": 2},
            {"alpha": 1, "beta": 3, "gamma": 4},
            {"alpha": 1, "beta": 3, "gamma": 4},
        ]
    )
    assert report.unstable_parameters == ("beta", "gamma")
    assert report.stable_parameters == ("alpha",)
    assert report.status == STATUS_UNSTABLE
    gamma = by_name(report)["gamma"]
    assert gamma.change_count == 0
    assert gamma.absent_count == 1
    assert gamma.added_count == 1
    assert gamma.stability_score == Decimal("0.800000")
