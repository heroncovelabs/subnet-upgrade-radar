import json
import math

import pytest

from subnet_upgrade_radar.otel_export import (
    DEFAULT_SERVICE_NAME,
    SCOPE_NAME,
    STATUS_CODE_ERROR,
    STATUS_CODE_OK,
    STATUS_CODE_UNSET,
    build_otlp_spans,
)


def _spans(document):
    (resource_spans,) = document["resourceSpans"]
    (scope_spans,) = resource_spans["scopeSpans"]
    return scope_spans["spans"]


def _attrs(span):
    return {attr["key"]: next(iter(attr["value"].values())) for attr in span["attributes"]}


TRACE = {
    "name": "inference-pipeline",
    "service_name": "router",
    "start_time_unix_nano": 1_000,
    "steps": [
        {"subnet_uid": 1, "latency_ms": 12.5, "cost_usd": 0.002, "status": "ok", "error_class": None},
        {"subnet_uid": 19, "latency_ms": 40, "cost_usd": 0.01, "status": "error", "error_class": "TimeoutError"},
    ],
}


def test_builds_resource_spans_for_multi_subnet_workflow():
    document = build_otlp_spans(TRACE)
    (resource_spans,) = document["resourceSpans"]
    assert resource_spans["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "router"}}
    ]
    assert resource_spans["scopeSpans"][0]["scope"]["name"] == SCOPE_NAME

    root, first, second = _spans(document)
    assert root["name"] == "inference-pipeline"
    assert root["parentSpanId"] == ""
    assert first["parentSpanId"] == second["parentSpanId"] == root["spanId"]
    assert {span["traceId"] for span in (root, first, second)} == {root["traceId"]}
    assert len(root["traceId"]) == 32 and len(root["spanId"]) == 16
    assert len({root["spanId"], first["spanId"], second["spanId"]}) == 3

    assert first["name"] == "subnet/1"
    assert first["startTimeUnixNano"] == "1000"
    assert first["endTimeUnixNano"] == "12501000"
    assert second["startTimeUnixNano"] == "12501000"
    assert second["endTimeUnixNano"] == "52501000"
    assert root["startTimeUnixNano"] == "1000"
    assert root["endTimeUnixNano"] == "52501000"

    assert _attrs(first) == {
        "workflow.step.index": "0",
        "subnet.uid": "1",
        "subnet.latency_ms": 12.5,
        "subnet.cost_usd": 0.002,
        "subnet.status": "ok",
    }
    assert first["status"] == {"code": STATUS_CODE_OK}
    assert _attrs(second)["error.type"] == "TimeoutError"
    assert second["status"] == {"code": STATUS_CODE_ERROR, "message": "TimeoutError"}

    root_attrs = _attrs(root)
    assert root_attrs["workflow.step_count"] == "2"
    assert root_attrs["workflow.error_count"] == "1"
    assert root_attrs["workflow.latency_ms"] == 52.5
    assert math.isclose(root_attrs["workflow.cost_usd"], 0.012)
    assert root["status"] == {"code": STATUS_CODE_ERROR}


def test_output_is_deterministic_and_json_serializable():
    first = build_otlp_spans(TRACE)
    second = build_otlp_spans(json.loads(json.dumps(TRACE)))
    assert first == second
    assert json.loads(json.dumps(first)) == first


def test_trace_id_changes_with_content_and_honours_valid_explicit_id():
    changed = dict(TRACE, steps=[dict(TRACE["steps"][0], latency_ms=13)])
    assert _spans(build_otlp_spans(changed))[0]["traceId"] != _spans(build_otlp_spans(TRACE))[0]["traceId"]

    explicit = "0af7651916cd43dd8448eb211c80319c"
    spans = _spans(build_otlp_spans(dict(TRACE, trace_id=explicit)))
    assert {span["traceId"] for span in spans} == {explicit}


@pytest.mark.parametrize("bad_id", ["0" * 32, "XYZ", "0AF7651916CD43DD8448EB211C80319C", 123, None])
def test_invalid_trace_id_falls_back_to_derived_id(bad_id):
    derived = _spans(build_otlp_spans(TRACE))[0]["traceId"]
    assert _spans(build_otlp_spans(dict(TRACE, trace_id=bad_id)))[0]["traceId"] == derived


@pytest.mark.parametrize("trace", [None, {}, [], {"steps": None}, {"steps": []}])
def test_empty_trace_yields_only_root_span(trace):
    (root,) = _spans(build_otlp_spans(trace))
    assert root["name"] == "workflow"
    assert root["startTimeUnixNano"] == root["endTimeUnixNano"] == "0"
    assert _attrs(root) == {
        "workflow.step_count": "0",
        "workflow.error_count": "0",
        "workflow.latency_ms": 0.0,
    }
    assert root["status"] == {"code": STATUS_CODE_OK}
    resource = build_otlp_spans(trace)["resourceSpans"][0]["resource"]
    assert resource["attributes"][0]["value"]["stringValue"] == DEFAULT_SERVICE_NAME


def test_bare_step_sequence_is_accepted():
    document = build_otlp_spans(TRACE["steps"])
    assert [span["name"] for span in _spans(document)] == ["workflow", "subnet/1", "subnet/19"]


@pytest.mark.parametrize("trace", ["steps", b"steps", 42, 1.5, {"steps": "abc"}, {"steps": 7}])
def test_unsupported_input_types_raise_type_error(trace):
    with pytest.raises(TypeError):
        build_otlp_spans(trace)


def test_malformed_steps_are_skipped_or_sanitized():
    trace = {
        "start_time_unix_nano": -5,
        "steps": [
            "not-a-step",
            None,
            {
                "subnet_uid": True,
                "latency_ms": float("nan"),
                "cost_usd": -1,
                "status": 3,
                "error_class": "",
            },
            {"subnet_uid": 70000, "latency_ms": float("inf"), "cost_usd": float("inf")},
            {"subnet_uid": -1, "latency_ms": "12", "cost_usd": "0.5", "status": "  "},
        ],
    }
    spans = _spans(build_otlp_spans(trace))
    root, *steps = spans
    assert len(steps) == 3
    for index, span in enumerate(steps):
        assert span["name"] == "subnet/unknown"
        assert span["startTimeUnixNano"] == span["endTimeUnixNano"] == "0"
        assert _attrs(span) == {"workflow.step.index": str(index), "subnet.latency_ms": 0.0}
        assert span["status"] == {"code": STATUS_CODE_UNSET}
    assert "workflow.cost_usd" not in _attrs(root)


@pytest.mark.parametrize("uid", [0, 65535])
def test_subnet_uid_boundaries_are_accepted(uid):
    span = _spans(build_otlp_spans([{"subnet_uid": uid}]))[1]
    assert span["name"] == f"subnet/{uid}"
    assert _attrs(span)["subnet.uid"] == str(uid)


@pytest.mark.parametrize(
    ("step", "code"),
    [
        ({"status": "OK"}, STATUS_CODE_OK),
        ({"status": "success"}, STATUS_CODE_OK),
        ({"status": "failed"}, STATUS_CODE_ERROR),
        ({"status": "Timeout"}, STATUS_CODE_ERROR),
        ({"status": "ok", "error_class": "ValueError"}, STATUS_CODE_ERROR),
        ({"status": "pending"}, STATUS_CODE_UNSET),
        ({}, STATUS_CODE_UNSET),
    ],
)
def test_status_mapping(step, code):
    span = _spans(build_otlp_spans([step]))[1]
    assert span["status"]["code"] == code


def test_unknown_fields_and_secret_like_strings_never_leak():
    secret = "sk-live-SECRETTOKEN"
    trace = {
        "api_key": secret,
        "name": "pipe line",
        "steps": [
            {
                "subnet_uid": 3,
                "latency_ms": 1,
                "authorization": f"Bearer {secret}",
                "prompt": secret,
                "error_class": "HTTPError: token=abc def<script>" + "x" * 500,
            }
        ],
    }
    document = build_otlp_spans(trace)
    serialized = json.dumps(document)
    assert secret not in serialized
    assert "api_key" not in serialized and "authorization" not in serialized
    assert "Bearer" not in serialized and "<script>" not in serialized
    assert " " not in _spans(document)[1]["status"]["message"]
    assert len(_attrs(_spans(document)[1])["error.type"]) == 128
    assert _spans(document)[0]["name"] == "pipe_line"


def test_input_is_not_mutated():
    trace = json.loads(json.dumps(TRACE))
    build_otlp_spans(trace)
    assert trace == TRACE
