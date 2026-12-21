import copy

import pytest

from subnet_upgrade_radar.postgres_cutover_readiness_audit import (
    evaluate_cutover_readiness,
    render_markdown,
)

GOOD = {
    "snapshot": {
        "tables": {
            "a": {"public_rows": 5, "private_rows": 5, "public_checksum": "x", "private_checksum": "x"}
        }
    },
    "write_probe": {"latencies_ms": [10, 20, 30], "max_p95_ms": 100},
    "rollback": {"tags": ["pre-cutover", "rollback-ready", "extra"]},
    "writer_fence": {"writers": {"w1": True, "w2": True}},
}


def _status(res, name):
    return next(c["status"] for c in res["checks"] if c["name"] == name)


def test_ready():
    res = evaluate_cutover_readiness(GOOD)
    assert res["ready"] is True
    assert res["verdict"] == "Graded: ready"
    assert evaluate_cutover_readiness(GOOD) == res


def test_snapshot_mismatch():
    d = copy.deepcopy(GOOD)
    d["snapshot"]["tables"]["a"]["private_checksum"] = "y"
    res = evaluate_cutover_readiness(d)
    assert not res["ready"] and _status(res, "snapshot_parity") == "fail"
    d["snapshot"]["tables"]["a"]["private_checksum"] = "x"
    d["snapshot"]["tables"]["a"]["private_rows"] = 4
    assert _status(evaluate_cutover_readiness(d), "snapshot_parity") == "fail"


def test_latency_fail():
    d = copy.deepcopy(GOOD)
    d["write_probe"]["latencies_ms"] = [10, 500]
    assert _status(evaluate_cutover_readiness(d), "write_probe_latency") == "fail"


def test_rollback_missing():
    d = copy.deepcopy(GOOD)
    d["rollback"]["tags"] = ["pre-cutover"]
    res = evaluate_cutover_readiness(d)
    assert _status(res, "rollback_tags") == "fail"
    assert "rollback-ready" in res["checks"][2]["detail"]


def test_fence_unfenced():
    d = copy.deepcopy(GOOD)
    d["writer_fence"]["writers"]["w2"] = False
    res = evaluate_cutover_readiness(d)
    assert _status(res, "writer_fence") == "fail"
    assert res["verdict"] == "Graded: blocked"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("snapshot"),
        lambda d: d["snapshot"].update(tables={}),
        lambda d: d["write_probe"].update(latencies_ms=[]),
        lambda d: d["write_probe"].update(latencies_ms=[-1]),
        lambda d: d["write_probe"].update(latencies_ms=[True]),
        lambda d: d["write_probe"].update(latencies_ms=[float("nan")]),
        lambda d: d["rollback"].update(tags="x"),
        lambda d: d["writer_fence"].update(writers={"w": "yes"}),
        lambda d: d["writer_fence"].update(writers={}),
    ],
)
def test_invalid(mutate):
    d = copy.deepcopy(GOOD)
    mutate(d)
    with pytest.raises(ValueError):
        evaluate_cutover_readiness(d)


def test_not_mapping():
    with pytest.raises(ValueError):
        evaluate_cutover_readiness([])  # type: ignore[arg-type]


def test_markdown():
    md = render_markdown(evaluate_cutover_readiness(GOOD))
    assert "[x] snapshot_parity" in md
    assert md.rstrip().endswith("The Ormas team")
