import json
import math
import socket

import pytest

from subnet_upgrade_radar.trace_replay import (
    REDACTED,
    OfflineReplayer,
    ReplayMissError,
    TraceStep,
    WorkflowTrace,
    record_step,
    redact_trace,
    summarize_trace,
)

HOTKEY = "5" + "Abc1" * 11 + "xyz"
BEARER = "tok" + "XYZ123" * 4
SK_KEY = "sk-" + "a1B2" * 6
MNEMONIC = " ".join(["alpha", "bravo", "charlie", "delta"] * 3)


@pytest.fixture
def no_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def _sample_trace() -> WorkflowTrace:
    trace = WorkflowTrace(trace_id="run-1")
    record_step(trace, subnet=1, request={"q": "a"}, response={"r": 1}, latency_ms=10.5, cost_usd=0.001)
    record_step(trace, subnet=3, request={"q": "b"}, latency_ms=20, cost_usd=0.002, error="timeout")
    record_step(trace, subnet=1, request={"q": "c"}, response=[1, 2], latency_ms=5.25, cost_usd=0.0005)
    record_step(trace, subnet=3, request={"q": "d"}, latency_ms=1, error="later failure")
    return trace


def test_record_step_appends_indexed_copies():
    trace = WorkflowTrace(trace_id="t")
    request = {"prompt": "hi", "nested": {"n": 1}}
    step = record_step(trace, subnet=7, request=request, response={"ok": True}, latency_ms=3, cost_usd=0)
    request["nested"]["n"] = 99
    assert trace.steps == [step]
    assert step.index == 0 and step.ok
    assert step.request == {"prompt": "hi", "nested": {"n": 1}}
    assert isinstance(step.latency_ms, float)
    assert record_step(trace, subnet=7, request={}).index == 1


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"subnet": -1}, ValueError),
        ({"subnet": True}, TypeError),
        ({"subnet": "1"}, TypeError),
        ({"request": ["not", "mapping"]}, TypeError),
        ({"request": {"obj": object()}}, TypeError),
        ({"response": {"x": float("nan")}}, TypeError),
        ({"latency_ms": -1}, ValueError),
        ({"latency_ms": math.inf}, ValueError),
        ({"cost_usd": "1"}, TypeError),
        ({"cost_usd": False}, TypeError),
        ({"error": 42}, TypeError),
    ],
)
def test_record_step_rejects_malformed_input_without_mutating(kwargs, exc):
    trace = WorkflowTrace(trace_id="t")
    args = {"subnet": 1, "request": {"q": 1}, **kwargs}
    with pytest.raises(exc):
        record_step(trace, **args)
    assert trace.steps == []


def test_record_step_requires_trace():
    with pytest.raises(TypeError):
        record_step({"steps": []}, subnet=1, request={})


def test_workflow_trace_validation():
    with pytest.raises(ValueError):
        WorkflowTrace(trace_id="")
    with pytest.raises(TypeError):
        WorkflowTrace(trace_id="t", steps=[{"index": 0}])
    with pytest.raises(ValueError):
        WorkflowTrace(trace_id="t", steps=[TraceStep(index=1, subnet=0, request={})])


def test_redact_scrubs_secrets_and_shortens_hotkeys():
    trace = WorkflowTrace(trace_id="t")
    record_step(
        trace,
        subnet=1,
        request={
            "headers": {"Authorization": f"Bearer {BEARER}", "X-Api-Key": "hunter2"},
            "body": f"use key {SK_KEY} and api_key=hunter2 for {HOTKEY}",
            "wallet": {"mnemonic": MNEMONIC, "hotkey": HOTKEY},
            "note": f"seed is {MNEMONIC}",
            HOTKEY: [f"Bearer {BEARER}"],
        },
        response={"echo": f"auth Bearer {BEARER}"},
        error=f"failed for {HOTKEY} with token: hunter2",
    )
    redacted = redact_trace(trace)
    dumped = json.dumps([s.request for s in redacted.steps] + [redacted.steps[0].response, redacted.steps[0].error])
    for secret in (BEARER, SK_KEY, "hunter2", MNEMONIC, HOTKEY, "alpha bravo"):
        assert secret not in dumped
    short = f"{HOTKEY[:6]}...{HOTKEY[-4:]}"
    step = redacted.steps[0]
    assert step.request["headers"] == {"Authorization": REDACTED, "X-Api-Key": REDACTED}
    assert step.request["wallet"] == {"mnemonic": REDACTED, "hotkey": short}
    assert step.request[short] == [f"Bearer {REDACTED}"]
    assert step.response == {"echo": f"auth Bearer {REDACTED}"}
    assert short in step.error and REDACTED in step.error
    # The original trace is untouched.
    assert trace.steps[0].request["wallet"]["hotkey"] == HOTKEY


def test_redact_leaves_benign_data_and_is_idempotent():
    trace = WorkflowTrace(trace_id="t")
    record_step(trace, subnet=2, request={"text": "short benign sentence", "n": 3, "flag": None, "xs": (1, 2)})
    once = redact_trace(trace)
    assert once.steps[0].request == {"text": "short benign sentence", "n": 3, "flag": None, "xs": [1, 2]}
    assert redact_trace(once) == once


def test_redact_empty_trace_and_bad_input():
    assert redact_trace(WorkflowTrace(trace_id="t")).steps == []
    with pytest.raises(TypeError):
        redact_trace(None)


def test_summarize_trace_totals_breakdown_and_first_failure():
    summary = summarize_trace(_sample_trace())
    assert summary == {
        "trace_id": "run-1",
        "step_count": 4,
        "total_latency_ms": 36.75,
        "total_cost_usd": 0.0035,
        "per_subnet": {
            1: {"steps": 2, "failures": 0, "latency_ms": 15.75, "cost_usd": 0.0015},
            3: {"steps": 2, "failures": 2, "latency_ms": 21.0, "cost_usd": 0.002},
        },
        "first_failure": {"index": 1, "subnet": 3, "error": "timeout"},
    }
    assert list(summary["per_subnet"]) == [1, 3]


def test_summarize_is_deterministic_and_redacts_errors():
    trace = WorkflowTrace(trace_id="t")
    record_step(trace, subnet=0, request={}, error=f"rejected Bearer {BEARER}")
    first = summarize_trace(trace)
    assert first == summarize_trace(trace)
    assert BEARER not in json.dumps(first)
    assert first["first_failure"]["error"] == f"rejected Bearer {REDACTED}"


def test_summarize_empty_trace_and_bad_input():
    assert summarize_trace(WorkflowTrace(trace_id="empty")) == {
        "trace_id": "empty",
        "step_count": 0,
        "total_latency_ms": 0.0,
        "total_cost_usd": 0.0,
        "per_subnet": {},
        "first_failure": None,
    }
    with pytest.raises(TypeError):
        summarize_trace([])


def test_replayer_matches_requests_regardless_of_key_order(no_network):
    trace = WorkflowTrace(trace_id="t")
    record_step(trace, subnet=1, request={"a": 1, "b": {"x": 1, "y": 2}}, response="first")
    replayer = OfflineReplayer(trace)
    step = replayer.replay(1, {"b": {"y": 2, "x": 1}, "a": 1})
    assert step.response == "first"
    assert replayer.remaining == 0


def test_replayer_serves_duplicates_in_order_then_misses(no_network):
    trace = WorkflowTrace(trace_id="t")
    for response in ("one", "two"):
        record_step(trace, subnet=1, request={"q": "same"}, response=response)
    replayer = OfflineReplayer(trace)
    assert [replayer.replay(1, {"q": "same"}).response for _ in range(2)] == ["one", "two"]
    with pytest.raises(ReplayMissError):
        replayer.replay(1, {"q": "same"})
    replayer.reset()
    assert replayer.remaining == 2
    assert replayer.replay(1, {"q": "same"}).response == "one"


def test_replayer_misses_on_unknown_request_or_subnet(no_network):
    replayer = OfflineReplayer(_sample_trace())
    with pytest.raises(ReplayMissError):
        replayer.replay(2, {"q": "a"})
    with pytest.raises(ReplayMissError):
        replayer.replay(1, {"q": "zzz"})
    assert replayer.remaining == 4


def test_replayer_returns_failed_steps_and_rejects_bad_input(no_network):
    replayer = OfflineReplayer(_sample_trace())
    failed = replayer.replay(3, {"q": "b"})
    assert not failed.ok and failed.error == "timeout"
    with pytest.raises(TypeError):
        replayer.replay(1, "q=a")
    with pytest.raises(TypeError):
        replayer.replay(1, {"bad": object()})
    with pytest.raises(TypeError):
        OfflineReplayer(None)
    with pytest.raises(ReplayMissError):
        OfflineReplayer(WorkflowTrace(trace_id="empty")).replay(0, {})


def test_replay_is_deterministic_across_instances(no_network):
    trace = _sample_trace()
    requests = [(step.subnet, dict(step.request)) for step in trace.steps]
    runs = []
    for _ in range(2):
        replayer = OfflineReplayer(trace)
        runs.append([replayer.replay(subnet, request) for subnet, request in requests])
    assert runs[0] == runs[1] == trace.steps
