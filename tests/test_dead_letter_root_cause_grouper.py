import pytest

from subnet_upgrade_radar.dead_letter_root_cause_grouper import (
    PERMANENT,
    TRANSIENT,
    UNKNOWN,
    classify_error,
    group_dead_letters,
)


def test_503_transient():
    assert classify_error({"status": 503}) == (TRANSIENT, "http_503")


def test_string_status():
    assert classify_error({"status": "503"}) == (TRANSIENT, "http_503")


def test_504_is_timeout():
    assert classify_error({"status": 504}) == (TRANSIENT, "timeout")


def test_timeout_message():
    assert classify_error({"error": "Request timed out"}) == (TRANSIENT, "timeout")


def test_schema_permanent():
    assert classify_error({"error": "Schema validation failed"}) == (PERMANENT, "schema_validation")


def test_contract_permanent():
    assert classify_error({"error": "contract mismatch"}) == (PERMANENT, "contract_violation")


def test_permanent_beats_transient():
    e = {"status": 503, "error": "schema validation failed after timeout"}
    assert classify_error(e)[0] == PERMANENT


def test_permanent_status():
    assert classify_error({"status": 422}) == (PERMANENT, "http_422")


def test_unknown():
    assert classify_error({"error": "weird"}) == (UNKNOWN, "unclassified")
    assert classify_error({"status": True}) == (UNKNOWN, "unclassified")


def test_bad_entry():
    with pytest.raises(TypeError):
        classify_error("x")


def test_grouping_deterministic():
    entries = [
        {"id": "b", "status": 503},
        {"id": "a", "status": 503},
        {"id": "c", "error": "schema invalid"},
        {"id": "d", "error": "timeout"},
        {"id": "e", "error": "???"},
    ]
    r = group_dead_letters(entries)
    assert r == group_dead_letters(list(reversed(entries)))
    assert r["total"] == 5
    assert r["counts"] == {"transient": 3, "permanent": 1, "unknown": 1}
    assert r["retryable"] == 3
    assert [(g["cause"], g["count"]) for g in r["groups"]] == [
        ("http_503", 2),
        ("timeout", 1),
        ("schema_validation", 1),
        ("unclassified", 1),
    ]
    assert r["groups"][0]["ids"] == ["a", "b"]


def test_empty():
    r = group_dead_letters([])
    assert r["total"] == 0 and r["groups"] == []
