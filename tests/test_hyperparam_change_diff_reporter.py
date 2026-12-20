import json

import pytest

from subnet_upgrade_radar.hyperparam_change_diff_reporter import (
    HyperparamChange,
    HyperparamChangeReport,
    renderHyperparamValue,
    reportHyperparamChanges,
)


def test_classifies_added_removed_and_modified_in_key_order():
    before = {"tempo": 360, "max_validators": 64, "kappa": 32767, "difficulty": 10_000_000}
    after = {"tempo": 360, "max_validators": 128, "kappa": 32767, "commit_reveal_period": 1}
    report = reportHyperparamChanges(before, after)
    assert report.changes == (
        HyperparamChange(
            key="commit_reveal_period",
            kind="added",
            before=None,
            after="1",
            detail="commit_reveal_period added with 1.",
        ),
        HyperparamChange(
            key="difficulty",
            kind="removed",
            before="10000000",
            after=None,
            detail="difficulty removed (was 10000000).",
        ),
        HyperparamChange(
            key="max_validators",
            kind="modified",
            before="64",
            after="128",
            detail="max_validators changed from 64 to 128.",
        ),
    )
    assert report.summary == {"added": 1, "removed": 1, "modified": 1, "unchanged": 2, "total": 3}


def test_identical_snapshots_report_no_changes():
    snapshot = {"tempo": 360, "weights_rate_limit": 100}
    report = reportHyperparamChanges(snapshot, dict(snapshot))
    assert report.changes == ()
    assert report.summary == {"added": 0, "removed": 0, "modified": 0, "unchanged": 2, "total": 0}


def test_empty_snapshots():
    report = reportHyperparamChanges({}, {})
    assert report.changes == ()
    assert report.summary["total"] == 0


def test_all_added_from_empty_before():
    report = reportHyperparamChanges({}, {"b": True, "a": None})
    assert [(c.key, c.kind, c.after) for c in report.changes] == [
        ("a", "added", "null"),
        ("b", "added", "true"),
    ]


def test_all_removed_to_empty_after():
    report = reportHyperparamChanges({"a": "x"}, {})
    assert report.changes == (
        HyperparamChange("a", "removed", '"x"', None, 'a removed (was "x").'),
    )


def test_type_changes_count_as_modified():
    before = {"flag": 1, "rate": 1, "name": "1"}
    after = {"flag": True, "rate": 1.0, "name": 1}
    report = reportHyperparamChanges(before, after)
    assert [(c.key, c.before, c.after) for c in report.changes] == [
        ("flag", "1", "true"),
        ("name", '"1"', "1"),
        ("rate", "1", "1.0"),
    ]
    assert report.summary["modified"] == 3


def test_mapping_insertion_order_does_not_matter():
    before = {"bonds": {"moving_avg": 900000, "penalty": 0}, "tags": {"b", "a"}}
    after = {"tags": {"a", "b"}, "bonds": {"penalty": 0, "moving_avg": 900000}}
    assert reportHyperparamChanges(before, after).changes == ()


def test_nested_value_change_is_rendered_canonically():
    report = reportHyperparamChanges(
        {"bonds": {"penalty": 0, "moving_avg": 1}}, {"bonds": {"penalty": 5, "moving_avg": 1}}
    )
    (change,) = report.changes
    assert change.before == '{"moving_avg":1,"penalty":0}'
    assert change.after == '{"moving_avg":1,"penalty":5}'


def test_list_order_matters_but_tuple_equals_list():
    report = reportHyperparamChanges({"l": [1, 2], "t": (1, 2)}, {"l": [2, 1], "t": [1, 2]})
    assert [c.key for c in report.changes] == ["l"]


def test_render_values():
    assert renderHyperparamValue(None) == "null"
    assert renderHyperparamValue(False) == "false"
    assert renderHyperparamValue(0.5) == "0.5"
    assert renderHyperparamValue("é") == '"\\u00e9"'
    assert renderHyperparamValue(frozenset({3, 1, 2})) == "[1,2,3]"
    assert renderHyperparamValue({"z": [1, {"b": 2, "a": 1}]}) == '{"z":[1,{"a":1,"b":2}]}'


def test_output_is_deterministic_and_serialisable():
    before = {"x": {3, 1}, "y": 1}
    after = {"y": 2, "z": {"k": [1]}}
    first = reportHyperparamChanges(before, after)
    second = reportHyperparamChanges(dict(reversed(list(before.items()))), after)
    assert first == second
    assert isinstance(first, HyperparamChangeReport)
    payload = json.loads(first.to_json())
    assert payload["summary"]["total"] == 3
    assert [c["kind"] for c in payload["changes"]] == ["removed", "modified", "added"]


def test_rejects_non_mapping_snapshots():
    with pytest.raises(TypeError):
        reportHyperparamChanges([("a", 1)], {})
    with pytest.raises(TypeError):
        reportHyperparamChanges({}, None)


@pytest.mark.parametrize("key", ["", 1, None])
def test_rejects_invalid_names(key):
    with pytest.raises(ValueError):
        reportHyperparamChanges({key: 1}, {})


@pytest.mark.parametrize("value", [object(), b"bytes", {1: "x"}])
def test_rejects_unsupported_values(value):
    with pytest.raises(TypeError):
        reportHyperparamChanges({}, {"a": value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), [float("-inf")]])
def test_rejects_non_finite_floats(value):
    with pytest.raises(ValueError):
        reportHyperparamChanges({"a": value}, {})
