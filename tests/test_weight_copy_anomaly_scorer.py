import math

import pytest

from subnet_upgrade_radar.weight_copy_anomaly_scorer import (
    DEFAULT_THRESHOLD,
    WeightCopyAnomaly,
    scoreWeightCopyAnomalies,
    score_weight_copy_anomalies,
)


def _by_validator(results):
    return {anomaly.validator: anomaly for anomaly in results}


def test_exact_proportional_copy_scores_one_and_is_flagged():
    vectors = {
        "honest": {0: 10, 1: 30, 2: 60},
        "copier": {0: 1, 1: 3, 2: 6},
        "independent": {3: 5, 4: 5},
    }
    results = scoreWeightCopyAnomalies(vectors, None)
    assert results == [
        WeightCopyAnomaly("copier", "honest", 1.0, True, 2),
        WeightCopyAnomaly("honest", "copier", 1.0, True, 2),
        WeightCopyAnomaly("independent", "copier", 0.0, False, 2),
    ]


def test_partial_overlap_scores_cosine_similarity():
    results = _by_validator(scoreWeightCopyAnomalies({"a": [1, 0], "b": [1, 1]}, {}))
    expected = round(1 / math.sqrt(2), 6)
    assert results["a"].score == expected
    assert results["a"].closest_source == "b"
    assert results["a"].flagged is False


def test_sequence_and_mapping_vectors_are_equivalent():
    results = scoreWeightCopyAnomalies({"seq": [0, 2, 4], "map": {1: 1, 2: 2}})
    assert [(r.validator, r.closest_source, r.score) for r in results] == [
        ("map", "seq", 1.0),
        ("seq", "map", 1.0),
    ]


def test_threshold_option_controls_flagging():
    vectors = {"a": [3, 4, 0], "b": [4, 3, 0]}
    default = _by_validator(scoreWeightCopyAnomalies(vectors))
    assert default["a"].score == 0.96
    assert default["a"].flagged is (0.96 >= DEFAULT_THRESHOLD)
    strict = _by_validator(scoreWeightCopyAnomalies(vectors, {"threshold": 0.97}))
    assert strict["a"].flagged is False
    loose = _by_validator(scoreWeightCopyAnomalies(vectors, {"threshold": 0.5}))
    assert loose["a"].flagged is True


def test_commit_blocks_restrict_sources_to_earlier_commits():
    vectors = {
        "origin": {0: 1, 1: 1},
        "copier": {0: 1, 1: 1},
        "other": {0: 1, 1: 2},
    }
    options = {"commit_blocks": {"origin": 100, "copier": 105, "other": 102}}
    results = _by_validator(scoreWeightCopyAnomalies(vectors, options))
    assert results["origin"] == WeightCopyAnomaly("origin", None, 0.0, False, 0)
    assert results["copier"].closest_source == "origin"
    assert results["copier"].score == 1.0
    assert results["copier"].flagged is True
    assert results["copier"].candidates == 2
    assert results["other"].closest_source == "origin"
    assert results["other"].candidates == 1


def test_same_block_validators_cannot_copy_each_other():
    vectors = {"a": [1, 1], "b": [1, 1]}
    results = scoreWeightCopyAnomalies(vectors, {"commit_blocks": {"a": 7, "b": 7}})
    assert all(r.closest_source is None and not r.flagged for r in results)


def test_ties_prefer_earliest_block_then_lexical_id():
    vectors = {"z": [1, 0], "y": [1, 0], "x": [1, 0], "copier": [1, 0]}
    lexical = _by_validator(scoreWeightCopyAnomalies(vectors))
    assert lexical["copier"].closest_source == "x"
    blocks = {"z": 1, "y": 2, "x": 3, "copier": 9}
    by_block = _by_validator(scoreWeightCopyAnomalies(vectors, {"commit_blocks": blocks}))
    assert by_block["copier"].closest_source == "z"


def test_result_is_independent_of_input_order():
    vectors = {"b": [1, 2, 3], "a": [3, 2, 1], "c": [1, 2, 4]}
    reordered = {key: vectors[key] for key in ("c", "a", "b")}
    assert scoreWeightCopyAnomalies(vectors) == scoreWeightCopyAnomalies(reordered)


def test_zero_vectors_are_never_scored_or_used_as_sources():
    vectors = {"empty": {}, "zeros": [0, 0], "a": [1, 0], "b": [0, 1]}
    results = _by_validator(scoreWeightCopyAnomalies(vectors, {"threshold": 0.0}))
    assert results["empty"] == WeightCopyAnomaly("empty", None, 0.0, False, 0)
    assert results["zeros"] == WeightCopyAnomaly("zeros", None, 0.0, False, 0)
    assert results["a"].closest_source == "b"
    assert results["a"].candidates == 1
    assert results["a"].flagged is True


def test_empty_and_single_validator_inputs():
    assert scoreWeightCopyAnomalies({}) == []
    assert scoreWeightCopyAnomalies({"solo": [1, 2]}) == [
        WeightCopyAnomaly("solo", None, 0.0, False, 0)
    ]


def test_extreme_weights_do_not_overflow():
    results = scoreWeightCopyAnomalies({"big": [1e300, 1e300], "tiny": [1e-300, 1e-300]})
    assert [r.score for r in results] == [1.0, 1.0]


def test_ids_are_stripped_and_to_dict_round_trips():
    results = scoreWeightCopyAnomalies({" a ": [1], "b": [1]})
    assert results[0].to_dict() == {
        "validator": "a",
        "closest_source": "b",
        "score": 1.0,
        "flagged": True,
        "candidates": 1,
    }


def test_snake_case_alias_is_same_function():
    assert score_weight_copy_anomalies is scoreWeightCopyAnomalies


@pytest.mark.parametrize(
    ("vectors", "options", "error"),
    [
        ([], None, TypeError),
        ({1: [1]}, None, TypeError),
        ({" ": [1]}, None, ValueError),
        ({"a": [1], " a": [1]}, None, ValueError),
        ({"a": "123"}, None, TypeError),
        ({"a": 5}, None, TypeError),
        ({"a": [True]}, None, TypeError),
        ({"a": ["1"]}, None, TypeError),
        ({"a": {1.5: 1}}, None, TypeError),
        ({"a": [-1]}, None, ValueError),
        ({"a": [float("nan")]}, None, ValueError),
        ({"a": [float("inf")]}, None, ValueError),
        ({"a": [1]}, [], TypeError),
        ({"a": [1]}, {"bogus": 1}, ValueError),
        ({"a": [1]}, {"threshold": "high"}, TypeError),
        ({"a": [1]}, {"threshold": 1.5}, ValueError),
        ({"a": [1]}, {"threshold": -0.1}, ValueError),
        ({"a": [1]}, {"commit_blocks": [1]}, TypeError),
        ({"a": [1], "b": [1]}, {"commit_blocks": {"a": 1}}, ValueError),
        ({"a": [1]}, {"commit_blocks": {"a": -1}}, ValueError),
        ({"a": [1]}, {"commit_blocks": {"a": 1.0}}, ValueError),
    ],
)
def test_malformed_input_is_rejected(vectors, options, error):
    with pytest.raises(error):
        scoreWeightCopyAnomalies(vectors, options)
