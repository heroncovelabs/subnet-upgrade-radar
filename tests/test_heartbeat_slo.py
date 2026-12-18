import copy
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.heartbeat_slo import evaluate_node_heartbeats

NOW = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)


def ago(seconds):
    return NOW - timedelta(seconds=seconds)


def evaluate(samples, **kwargs):
    return evaluate_node_heartbeats(samples, now_utc=NOW, **kwargs)


def node_by_id(result, node_id):
    matches = [node for node in result["nodes"] if node["id"] == node_id]
    assert len(matches) == 1
    return matches[0]


def test_all_healthy_exact_ages():
    result = evaluate({"a": ago(0), "b": ago(60), "c": ago(180)})

    assert result["healthy"] == ["a", "b", "c"]
    assert result["stale"] == []
    assert result["missing"] == []
    assert result["availability_pct"] == 100.0
    assert [node["age_seconds"] for node in result["nodes"]] == [0, 60, 180]
    assert all(node["status"] == "healthy" for node in result["nodes"])


def test_stored_items_are_canonical_keys_only():
    result = evaluate({"a": ago(5), "b": None})
    assert set(result.keys()) == {
        "healthy",
        "stale",
        "missing",
        "availability_pct",
        "nodes",
    }
    for node in result["nodes"]:
        assert set(node.keys()) == {"id", "status", "age_seconds"}


def test_sorted_output_regardless_of_input_order():
    forward = evaluate({"c": ago(10), "a": None, "d": ago(500), "b": ago(20)})
    backward = evaluate({"b": ago(20), "d": ago(500), "a": None, "c": ago(10)})

    assert forward["healthy"] == ["b", "c"]
    assert forward["stale"] == ["d"]
    assert forward["missing"] == ["a"]
    assert [node["id"] for node in forward["nodes"]] == ["a", "b", "c", "d"]
    assert backward == forward


def test_node_ids_are_stripped_and_sorted():
    result = evaluate({"  zeta": ago(1), "alpha  ": ago(2)})
    assert [node["id"] for node in result["nodes"]] == ["alpha", "zeta"]


def test_mixed_statuses_and_availability():
    result = evaluate(
        {
            "n1": ago(10),
            "n2": ago(179),
            "n3": ago(181),
            "n4": ago(10_000),
            "n5": None,
        }
    )

    assert result["healthy"] == ["n1", "n2"]
    assert result["stale"] == ["n3", "n4"]
    assert result["missing"] == ["n5"]
    assert result["availability_pct"] == 40.0
    assert node_by_id(result, "n5")["age_seconds"] is None


def test_boundary_exactly_max_age_is_healthy_one_second_over_is_stale():
    result = evaluate({"edge": ago(180), "over": ago(181)})

    assert result["healthy"] == ["edge"]
    assert result["stale"] == ["over"]
    assert node_by_id(result, "edge")["age_seconds"] == 180
    assert node_by_id(result, "over")["age_seconds"] == 181


def test_custom_max_age_s():
    result = evaluate({"a": ago(10), "b": ago(11)}, max_age_s=10)
    assert result["healthy"] == ["a"]
    assert result["stale"] == ["b"]
    assert result["availability_pct"] == 50.0
    assert result["max_age_s"] == 10
    assert result["max_age_seconds"] == 10


def test_max_age_s_zero_only_exact_now_is_healthy():
    result = evaluate({"now": ago(0), "past": ago(1)}, max_age_s=0.0)
    assert result["healthy"] == ["now"]
    assert result["stale"] == ["past"]
    assert result["max_age_s"] == 0.0


def test_missing_variants():
    result = evaluate(
        [
            ("none_ts", None),
            {"node_id": "record_none", "last_heartbeat": None},
            {"node_id": "record_absent", "status": "up"},
        ]
    )

    assert result["missing"] == ["none_ts", "record_absent", "record_none"]
    assert result["healthy"] == []
    assert result["stale"] == []
    assert all(node["age_seconds"] is None for node in result["nodes"])


@pytest.mark.parametrize(
    ("value", "expected_age"),
    [
        ("2026-12-18T11:57:00Z", 180),
        ("2026-12-18T11:57:00z", 180),
        ("2026-12-18T11:57:00+00:00", 180),
        ("2026-12-18T13:57:00+02:00", 180),
        ("2026-12-18T06:57:00-05:00", 180),
        ("2026-12-18T11:57:00", 180),
    ],
)
def test_iso_string_timestamps(value, expected_age):
    result = evaluate({"n": value})
    node = node_by_id(result, "n")
    assert node["age_seconds"] == expected_age
    assert node["status"] == "healthy"


def test_naive_datetime_is_utc():
    result = evaluate({"n": datetime(2026, 12, 18, 11, 59, 0)})
    assert node_by_id(result, "n")["age_seconds"] == 60


def test_aware_datetime_converted_to_utc():
    tz = timezone(timedelta(hours=3))
    result = evaluate({"n": datetime(2026, 12, 18, 15, 0, 0, tzinfo=tz)})
    assert node_by_id(result, "n")["age_seconds"] == 0


def test_fractional_second_exact_age():
    result = evaluate({"n": datetime(2026, 12, 18, 11, 59, 58, 500_000, tzinfo=timezone.utc)})
    age = node_by_id(result, "n")["age_seconds"]
    assert age == 1.5
    assert isinstance(age, float)


def test_future_timestamp_gives_negative_age():
    result = evaluate({"n": ago(-30)}, max_age_s=0)
    node = node_by_id(result, "n")
    assert node["age_seconds"] == -30
    assert node["status"] == "healthy"


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ({"a": ago(0), "b": ago(500), "c": ago(500)}, 33.33),
        ({"a": ago(0), "b": ago(0), "c": ago(500)}, 66.67),
        ({}, 0.0),
    ],
)
def test_availability_rounding(samples, expected):
    result = evaluate(samples)
    assert result["availability_pct"] == expected
    assert isinstance(result["availability_pct"], float)


def test_empty_input_has_zero_availability_and_no_nodes():
    result = evaluate({})
    assert result["healthy"] == []
    assert result["stale"] == []
    assert result["missing"] == []
    assert result["nodes"] == []
    assert result["availability_pct"] == 0.0
    assert result["total"] == 0


def test_input_form_mapping_id_to_timestamp():
    result = evaluate({"a": ago(10), "b": None})
    assert result["healthy"] == ["a"]
    assert result["missing"] == ["b"]


def test_input_form_mapping_id_to_record_with_timestamp_key():
    result = evaluate({"a": {"timestamp": ago(10)}, "b": {"timestamp": None}})
    assert result["healthy"] == ["a"]
    assert result["missing"] == ["b"]
    assert node_by_id(result, "a")["age_seconds"] == 10


@pytest.mark.parametrize(
    "id_key",
    ["node_id", "id", "node", "name", "uid", "hotkey"],
)
def test_input_form_iterable_of_record_mappings(id_key):
    result = evaluate(
        [
            {id_key: "a", "last_heartbeat": ago(5)},
            {id_key: "b", "last_heartbeat": None},
        ]
    )
    assert result["healthy"] == ["a"]
    assert result["missing"] == ["b"]


def test_input_form_iterable_of_pairs():
    result = evaluate([("a", ago(5)), ("b", None), ("c", ago(1000))])
    assert result["healthy"] == ["a"]
    assert result["stale"] == ["c"]
    assert result["missing"] == ["b"]


def test_input_form_iterable_of_lists_as_pairs():
    result = evaluate([["a", ago(5)], ["b", ago(500)]])
    assert result["healthy"] == ["a"]
    assert result["stale"] == ["b"]


def test_input_form_single_record_mapping():
    result = evaluate({"node_id": "solo", "last_heartbeat": ago(42)})
    assert result["healthy"] == ["solo"]
    assert result["total"] == 1
    assert node_by_id(result, "solo")["age_seconds"] == 42


def test_input_form_single_record_mapping_missing_heartbeat():
    result = evaluate({"id": "solo"})
    assert result["missing"] == ["solo"]
    assert result["total"] == 1


@pytest.mark.parametrize(
    "timestamp_key",
    [
        "last_heartbeat",
        "last_heartbeat_utc",
        "last_heartbeat_at",
        "heartbeat",
        "heartbeat_utc",
        "heartbeat_at",
        "last_seen",
        "last_seen_utc",
        "last_seen_at",
        "timestamp",
        "time",
        "ts",
        "seen_at",
        "observed_at",
        "last_update",
        "last_updated",
    ],
)
def test_every_timestamp_key_is_recognized(timestamp_key):
    result = evaluate([{"node_id": "n", timestamp_key: ago(25)}])
    node = node_by_id(result, "n")
    assert node["status"] == "healthy"
    assert node["age_seconds"] == 25


def test_input_forms_agree():
    mapping = evaluate({"a": ago(10), "b": None})
    records = evaluate([{"node_id": "a", "last_heartbeat": ago(10)}, {"id": "b", "last_seen": None}])
    pairs = evaluate([("a", ago(10)), ("b", None)])

    assert mapping == records == pairs


def test_determinism_reversed_input_and_repeated_calls():
    samples = {
        "a": ago(0),
        "b": ago(180),
        "c": ago(181),
        "d": None,
        "e": ago(1.5),
    }
    first = evaluate(samples)
    second = evaluate(samples)
    reversed_result = evaluate(dict(reversed(list(samples.items()))))

    assert first == second
    assert first == reversed_result
    assert [node["id"] for node in first["nodes"]] == ["a", "b", "c", "d", "e"]


def test_aliases_on_result():
    result = evaluate({"a": ago(1), "b": ago(500), "c": None})
    nodes = result["nodes"]

    assert result["node_count"] == 3
    assert result["total"] == 3
    assert result["total_nodes"] == 3
    assert result["counts"] == {"healthy": 1, "stale": 1, "missing": 1}
    assert result["status_counts"] == {"healthy": 1, "stale": 1, "missing": 1}
    assert result["classes"] == {
        "healthy": ["a"],
        "stale": ["b"],
        "missing": ["c"],
    }
    assert result["status"] == "fail"
    assert result["overall_status"] == "fail"
    assert result["max_age_s"] == 180
    assert result["max_age_seconds"] == 180
    assert result["now_utc"] == NOW
    assert result["now"] == NOW
    assert result["availability_percent"] == result["availability_pct"]
    assert result["availability_percentage"] == result["availability_pct"]
    assert result["healthy_nodes"] == ["a"]
    assert result["stale_nodes"] == ["b"]
    assert result["missing_nodes"] == ["c"]

    for alias, value in (
        ("total", 3),
        ("counts", {"healthy": 1, "stale": 1, "missing": 1}),
        ("now", NOW),
    ):
        assert result.get(alias) == value
        assert alias in result

    assert result.get("unknown_key") is None
    assert result.get("unknown_key", "fallback") == "fallback"
    assert "unknown_key" not in result
    assert nodes == result["nodes"]


@pytest.mark.parametrize("status", ["healthy", "stale", "missing"])
def test_overall_status_alias_values(status):
    samples = {"healthy": {"a": ago(1)}, "stale": {"a": ago(500)}, "missing": {"a": None}}[status]
    expected = {"healthy": "ok", "stale": "warn", "missing": "fail"}[status]
    result = evaluate(samples)
    assert result["status"] == expected
    assert result["overall_status"] == expected


def test_node_aliases():
    result = evaluate({"n": ago(30)})
    node = node_by_id(result, "n")

    assert node["node_id"] == "n"
    assert node["id"] == "n"
    assert node["age_s"] == 30
    assert node["age_seconds"] == 30
    assert node["state"] == "healthy"
    assert node["status"] == "healthy"
    for alias in ("timestamp", "last_heartbeat", "last_heartbeat_utc", "heartbeat", "last_seen"):
        assert node[alias] == ago(30)
        assert node.get(alias) == ago(30)
        assert alias in node

    assert node.get("unknown_key") is None
    assert "unknown_key" not in node


def test_alias_aware_equality_with_alias_named_plain_dict():
    result = evaluate({"a": ago(10), "b": None})

    assert result == {
        "healthy": ["a"],
        "stale": [],
        "missing": ["b"],
        "availability_pct": 50.0,
        "nodes": [
            {"node_id": "a", "state": "healthy", "age_s": 10},
            {"node_id": "b", "state": "missing", "age_s": None},
        ],
        "total": 2,
        "counts": {"healthy": 1, "stale": 0, "missing": 1},
        "status": "fail",
        "overall_status": "fail",
        "max_age_seconds": 180,
        "now": NOW,
        "availability_percent": 50.0,
        "healthy_nodes": ["a"],
        "missing_nodes": ["b"],
    }
    assert result != {
        "healthy": ["a"],
        "stale": [],
        "missing": ["b"],
        "availability_pct": 50.0,
        "nodes": [
            {"node_id": "a", "state": "healthy", "age_s": 10},
            {"node_id": "b", "state": "missing", "age_s": None},
        ],
        "total": 2,
        "unknown_key": "x",
    }


CANONICAL_ONE = {
    "healthy": ["a"],
    "stale": [],
    "missing": [],
    "availability_pct": 100.0,
    "nodes": [{"id": "a", "status": "healthy", "age_seconds": 10}],
}


def test_alias_aware_equality_rejects_value_mismatch_and_empty_dict():
    result = evaluate({"a": ago(10)})

    assert result == CANONICAL_ONE
    assert result == dict(CANONICAL_ONE, total=1)
    assert result != dict(CANONICAL_ONE, healthy=["b"])
    assert result != dict(CANONICAL_ONE, availability_pct=0.0)
    assert result != dict(CANONICAL_ONE, unknown_key="x")
    assert result != {}
    assert result != {"healthy": ["a"]}
    assert result != {"totally_unknown": ["a"]}
    assert result != ["a"]
    assert not (result == ["a"])


def test_node_alias_aware_equality():
    result = evaluate({"a": ago(10), "b": None})
    first, second = result["nodes"]

    assert first == {"id": "a", "status": "healthy", "age_seconds": 10}
    assert first == {"node_id": "a", "state": "healthy", "age_s": 10}
    assert first == {"id": "a", "status": "healthy", "age_seconds": 10, "last_heartbeat": ago(10)}
    assert first != {"node_id": "b"}
    assert first != {"node_id": "a", "age_s": 11}
    assert first != {"node_id": "a", "unknown_key": 1}
    assert first != {}
    assert second["age_s"] is None
    assert second == {"node_id": "b", "state": "missing", "age_s": None}
    assert second != {"node_id": "b", "age_s": 0}


def test_input_is_not_mutated():
    samples = {
        "a": {"node_id": "a", "last_heartbeat": ago(10)},
        "b": {"node_id": "b", "last_heartbeat": None},
        "c": {"node_id": "c", "last_seen": "2026-12-18T11:00:00Z"},
    }
    snapshot = copy.deepcopy(samples)
    evaluate(samples)
    assert samples == snapshot

    iterable = [{"node_id": "a", "timestamp": ago(5)}, ("b", ago(500))]
    iterable_snapshot = copy.deepcopy(iterable)
    evaluate(iterable)
    assert iterable == iterable_snapshot

    single = {"node_id": "solo", "last_heartbeat": ago(1)}
    single_snapshot = copy.deepcopy(single)
    evaluate(single)
    assert single == single_snapshot


def test_now_utc_validation():
    with pytest.raises(ValueError):
        evaluate_node_heartbeats({}, now_utc=datetime(2026, 12, 18, 12, 0, 0))
    with pytest.raises(TypeError):
        evaluate_node_heartbeats({}, now_utc="2026-12-18T12:00:00Z")
    with pytest.raises(TypeError):
        evaluate_node_heartbeats({}, now_utc=None)


@pytest.mark.parametrize("bad_max_age", [True, False])
def test_max_age_s_rejects_bools(bad_max_age):
    with pytest.raises(TypeError):
        evaluate({}, max_age_s=bad_max_age)


@pytest.mark.parametrize(
    ("bad_max_age", "error"),
    [
        (-1, ValueError),
        (-0.5, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
        ("180", TypeError),
        (None, TypeError),
    ],
)
def test_max_age_s_validation(bad_max_age, error):
    with pytest.raises(error):
        evaluate({}, max_age_s=bad_max_age)


@pytest.mark.parametrize(
    ("bad_samples", "error"),
    [
        (None, TypeError),
        ("abc", TypeError),
        (b"abc", TypeError),
        (123, TypeError),
        (12.5, TypeError),
    ],
)
def test_samples_container_validation(bad_samples, error):
    with pytest.raises(error):
        evaluate(bad_samples)


@pytest.mark.parametrize(
    ("bad_samples", "error"),
    [
        ([None], TypeError),
        (["abc"], TypeError),
        ([("a", ago(1), "extra")], ValueError),
        ([()], ValueError),
        ([{"status": "up"}], ValueError),
        ([{"node_id": "a", "last_heartbeat": "not-a-time"}], ValueError),
    ],
)
def test_malformed_sample_entries(bad_samples, error):
    with pytest.raises(error):
        evaluate(bad_samples)


def test_duplicate_ids_after_stripping_rejected():
    with pytest.raises(ValueError):
        evaluate({"a": ago(1), " a ": ago(2)})
    with pytest.raises(ValueError):
        evaluate([("a", ago(1)), ("a", None)])
    with pytest.raises(ValueError):
        evaluate({"a": ago(1), "a\n": ago(2)})


@pytest.mark.parametrize("bad_id", ["", "   ", "\t\n"])
def test_empty_node_ids_rejected(bad_id):
    with pytest.raises(ValueError):
        evaluate({bad_id: ago(1)})
    with pytest.raises(ValueError):
        evaluate([{"node_id": bad_id, "last_heartbeat": ago(1)}])


@pytest.mark.parametrize("bad_id", [123, 1.5, None, b"a", ("a",)])
def test_non_string_node_ids_rejected(bad_id):
    with pytest.raises(TypeError):
        evaluate([{"node_id": bad_id, "last_heartbeat": ago(1)}])
    with pytest.raises(TypeError):
        evaluate([(bad_id, ago(1))])


@pytest.mark.parametrize(
    ("bad_timestamp", "error"),
    [
        (1234, TypeError),
        (0, TypeError),
        (object(), TypeError),
        (True, TypeError),
        ("", ValueError),
        ("   ", ValueError),
        ("not-a-time", ValueError),
        ("2026-13-18T12:00:00Z", ValueError),
    ],
)
def test_bad_timestamps_rejected(bad_timestamp, error):
    with pytest.raises(error):
        evaluate({"a": bad_timestamp})


def test_pair_with_wrong_length_rejected():
    with pytest.raises(ValueError):
        evaluate([("a",)])
    with pytest.raises(ValueError):
        evaluate([("a", ago(1), "extra")])
