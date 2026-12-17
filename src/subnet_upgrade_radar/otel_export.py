"""Deterministic OTLP/JSON span export for multi-subnet workflow traces (stdlib only).

A workflow trace is a mapping with a ``steps`` sequence (or the bare sequence of
steps). Each step may carry ``subnet_uid``, ``latency_ms``, ``cost_usd``,
``status`` and ``error_class``. :func:`build_otlp_spans` turns it into the
OTLP/JSON ``resourceSpans`` document: one root span for the workflow plus one
child span per step, laid out back to back on the timeline.

Only those whitelisted fields are exported, and free-form strings are reduced to
a short identifier-safe form, so arbitrary payloads (tokens, prompts, keys) that
happen to sit in a step never reach the output. Identifiers and timestamps are
derived from the exported content alone, so equal input yields equal output.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence

SCOPE_NAME = "subnet_upgrade_radar.otel_export"
SCOPE_VERSION = "0.1.0"
DEFAULT_SERVICE_NAME = "subnet-upgrade-radar"
DEFAULT_WORKFLOW_NAME = "workflow"

SPAN_KIND_INTERNAL = 1
STATUS_CODE_UNSET = 0
STATUS_CODE_OK = 1
STATUS_CODE_ERROR = 2

_MAX_LABEL_LENGTH = 128
_MAX_SUBNET_UID = 65535
_NANOS_PER_MS = 1_000_000
_UNSAFE_LABEL_CHARS = re.compile(r"[^A-Za-z0-9_.:\-]+")
_HEX_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_OK_STATUSES = frozenset({"ok", "success", "succeeded", "completed"})
_ERROR_STATUSES = frozenset({"error", "failed", "failure", "timeout", "cancelled"})


def _label(value: Any) -> str | None:
    """Return ``value`` as a short identifier-safe string, or ``None`` if unusable."""
    if not isinstance(value, str):
        return None
    cleaned = _UNSAFE_LABEL_CHARS.sub("_", value.strip()).strip("_")
    return cleaned[:_MAX_LABEL_LENGTH] or None


def _non_negative_number(value: Any) -> float | None:
    """Return ``value`` as a finite non-negative float, or ``None`` if invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _subnet_uid(value: Any) -> int | None:
    """Return ``value`` if it is a valid subnet netuid (0..65535), else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= _MAX_SUBNET_UID else None


def _normalize_step(step: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the whitelisted, validated fields of one workflow step."""
    latency_ms = _non_negative_number(step.get("latency_ms"))
    status = _label(step.get("status"))
    return {
        "subnet_uid": _subnet_uid(step.get("subnet_uid")),
        "latency_ms": 0.0 if latency_ms is None else latency_ms,
        "cost_usd": _non_negative_number(step.get("cost_usd")),
        "status": None if status is None else status.lower(),
        "error_class": _label(step.get("error_class")),
    }


def _status_code(step: Mapping[str, Any]) -> int:
    """Map a normalized step to an OTLP status code."""
    if step["error_class"] is not None or step["status"] in _ERROR_STATUSES:
        return STATUS_CODE_ERROR
    if step["status"] in _OK_STATUSES:
        return STATUS_CODE_OK
    return STATUS_CODE_UNSET


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _string_attr(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "value": {"stringValue": value}}


def _int_attr(key: str, value: int) -> dict[str, Any]:
    # OTLP/JSON encodes 64-bit integers as decimal strings.
    return {"key": key, "value": {"intValue": str(value)}}


def _double_attr(key: str, value: float) -> dict[str, Any]:
    return {"key": key, "value": {"doubleValue": value}}


def _status(code: int, message: str | None) -> dict[str, Any]:
    status: dict[str, Any] = {"code": code}
    if message is not None:
        status["message"] = message
    return status


def _step_span(
    step: Mapping[str, Any], index: int, trace_id: str, parent_span_id: str, start_ns: int
) -> dict[str, Any]:
    """Build the OTLP span for one normalized step starting at ``start_ns``."""
    uid = step["subnet_uid"]
    attributes = [_int_attr("workflow.step.index", index)]
    if uid is not None:
        attributes.append(_int_attr("subnet.uid", uid))
    attributes.append(_double_attr("subnet.latency_ms", step["latency_ms"]))
    if step["cost_usd"] is not None:
        attributes.append(_double_attr("subnet.cost_usd", step["cost_usd"]))
    if step["status"] is not None:
        attributes.append(_string_attr("subnet.status", step["status"]))
    if step["error_class"] is not None:
        attributes.append(_string_attr("error.type", step["error_class"]))
    code = _status_code(step)
    return {
        "traceId": trace_id,
        "spanId": _digest(trace_id, "step", str(index))[:16],
        "parentSpanId": parent_span_id,
        "name": f"subnet/{uid}" if uid is not None else "subnet/unknown",
        "kind": SPAN_KIND_INTERNAL,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(start_ns + round(step["latency_ms"] * _NANOS_PER_MS)),
        "attributes": attributes,
        "status": _status(code, step["error_class"] if code == STATUS_CODE_ERROR else None),
    }


def _split_trace(workflow_trace: Any) -> tuple[Mapping[str, Any], Sequence[Any]]:
    """Return ``(trace_metadata, raw_steps)`` for a mapping or bare step sequence."""
    if workflow_trace is None:
        return {}, ()
    if isinstance(workflow_trace, Mapping):
        steps = workflow_trace.get("steps")
        if steps is None:
            steps = ()
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            raise TypeError("workflow_trace['steps'] must be a sequence of step mappings")
        return workflow_trace, steps
    if isinstance(workflow_trace, Sequence) and not isinstance(workflow_trace, (str, bytes)):
        return {}, workflow_trace
    raise TypeError("workflow_trace must be a mapping with 'steps' or a sequence of steps")


def build_otlp_spans(workflow_trace: Mapping[str, Any] | Sequence[Any] | None) -> dict[str, Any]:
    """Convert a multi-subnet workflow trace into an OTLP/JSON ``resourceSpans`` document.

    ``workflow_trace`` is a mapping with a ``steps`` sequence (optionally also
    ``name``, ``service_name``, ``trace_id`` as 32 lowercase hex chars and
    ``start_time_unix_nano``), a bare sequence of steps, or ``None`` for an
    empty trace. Steps that are not mappings are skipped; invalid field values
    are dropped (``latency_ms`` falls back to ``0``). Non-whitelisted fields are
    never exported.

    The result holds one resource with a single scope whose spans are a root
    ``workflow`` span followed by one child span per step, in input order. A
    step is ``ERROR`` when it has an ``error_class`` or a failing ``status``,
    ``OK`` for a successful ``status`` and ``UNSET`` otherwise; the root span
    is ``ERROR`` if any step is, else ``OK``. The output is JSON-serializable
    and fully determined by the input.

    Raises:
        TypeError: if ``workflow_trace`` (or its ``steps``) has an unsupported type.
    """
    metadata, raw_steps = _split_trace(workflow_trace)
    steps = [_normalize_step(step) for step in raw_steps if isinstance(step, Mapping)]
    workflow_name = _label(metadata.get("name")) or DEFAULT_WORKFLOW_NAME
    service_name = _label(metadata.get("service_name")) or DEFAULT_SERVICE_NAME
    start = metadata.get("start_time_unix_nano")
    start_ns = start if isinstance(start, int) and not isinstance(start, bool) and start >= 0 else 0

    trace_id = metadata.get("trace_id")
    if not (isinstance(trace_id, str) and _HEX_TRACE_ID.fullmatch(trace_id) and trace_id.strip("0")):
        canonical = json.dumps([service_name, workflow_name, start_ns, steps], sort_keys=True)
        trace_id = _digest("trace", canonical)[:32]
    root_span_id = _digest(trace_id, "root")[:16]

    spans: list[dict[str, Any]] = []
    cursor_ns = start_ns
    for index, step in enumerate(steps):
        span = _step_span(step, index, trace_id, root_span_id, cursor_ns)
        cursor_ns = int(span["endTimeUnixNano"])
        spans.append(span)

    error_count = sum(1 for span in spans if span["status"]["code"] == STATUS_CODE_ERROR)
    costs = [step["cost_usd"] for step in steps if step["cost_usd"] is not None]
    root_attributes = [
        _int_attr("workflow.step_count", len(steps)),
        _int_attr("workflow.error_count", error_count),
        _double_attr("workflow.latency_ms", sum(step["latency_ms"] for step in steps)),
    ]
    if costs:
        root_attributes.append(_double_attr("workflow.cost_usd", math.fsum(costs)))
    root_span = {
        "traceId": trace_id,
        "spanId": root_span_id,
        "parentSpanId": "",
        "name": workflow_name,
        "kind": SPAN_KIND_INTERNAL,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(cursor_ns),
        "attributes": root_attributes,
        "status": _status(STATUS_CODE_ERROR if error_count else STATUS_CODE_OK, None),
    }

    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [_string_attr("service.name", service_name)]},
                "scopeSpans": [
                    {
                        "scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION},
                        "spans": [root_span, *spans],
                    }
                ],
            }
        ]
    }
