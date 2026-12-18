"""Record, redact, summarize and offline-replay subnet workflow traces (stdlib only).

A :class:`WorkflowTrace` is an ordered list of :class:`TraceStep` records, each
capturing one request sent to a subnet together with its recorded response,
latency, cost and optional error.  Traces can be scrubbed of secrets with
:func:`redact_trace`, aggregated with :func:`summarize_trace`, and replayed
deterministically without any network access through :class:`OfflineReplayer`.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

__all__ = [
    "OfflineReplayer",
    "ReplayMissError",
    "TraceStep",
    "WorkflowTrace",
    "record_step",
    "redact_trace",
    "summarize_trace",
]

REDACTED = "[REDACTED]"

_SENSITIVE_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorization",
        "mnemonic",
        "password",
        "privatekey",
        "secret",
        "seed",
        "seedphrase",
        "token",
        "xapikey",
    }
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_API_KEY_RES = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"\b((?:api[_-]?key|x-api-key|token|secret)\s*[=:]\s*)[\"']?[^\s\"'&,;]+",
        re.IGNORECASE,
    ),
)
_MNEMONIC_RE = re.compile(r"\b(?:[a-z]{3,8}\s+){11,23}[a-z]{3,8}\b")
_SS58_RE = re.compile(r"\b5[1-9A-HJ-NP-Za-km-z]{47}\b")


def _require_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return float(value)


def _canonical(value: Any) -> str:
    """Return a stable JSON encoding of ``value`` or raise ``TypeError``."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"value is not JSON-serializable: {exc}") from None


@dataclass(frozen=True)
class TraceStep:
    """One recorded request/response exchange with a subnet.

    Attributes:
        index: Zero-based position of the step within its trace.
        subnet: Non-negative subnet ``netuid`` the request was sent to.
        request: JSON-like mapping describing the outgoing request.
        response: JSON-like recorded response (``None`` when the step failed).
        latency_ms: Observed latency in milliseconds.
        cost_usd: Cost attributed to the step in US dollars.
        error: Error message when the step failed, otherwise ``None``.
    """

    index: int
    subnet: int
    request: Mapping[str, Any]
    response: Any = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        for name in ("index", "subnet"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if not isinstance(self.request, Mapping):
            raise TypeError("request must be a mapping")
        _canonical(self.request)
        _canonical(self.response)
        object.__setattr__(self, "latency_ms", _require_number("latency_ms", self.latency_ms))
        object.__setattr__(self, "cost_usd", _require_number("cost_usd", self.cost_usd))
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error must be a string or None")

    @property
    def ok(self) -> bool:
        """``True`` when the step completed without an error."""
        return self.error is None


@dataclass
class WorkflowTrace:
    """An ordered, append-only collection of :class:`TraceStep` records."""

    trace_id: str
    steps: list[TraceStep] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id:
            raise ValueError("trace_id must be a non-empty string")
        self.steps = list(self.steps)
        for position, step in enumerate(self.steps):
            if not isinstance(step, TraceStep):
                raise TypeError("steps must contain only TraceStep instances")
            if step.index != position:
                raise ValueError(f"step at position {position} has index {step.index}")


def record_step(
    trace: WorkflowTrace,
    *,
    subnet: int,
    request: Mapping[str, Any],
    response: Any = None,
    latency_ms: float = 0.0,
    cost_usd: float = 0.0,
    error: str | None = None,
) -> TraceStep:
    """Validate and append a new step to ``trace`` and return it.

    ``request`` and ``response`` are deep-copied so later mutation by the
    caller cannot alter the recording.  Invalid values raise ``TypeError`` or
    ``ValueError`` and leave the trace unchanged.
    """
    if not isinstance(trace, WorkflowTrace):
        raise TypeError("trace must be a WorkflowTrace")
    step = TraceStep(
        index=len(trace.steps),
        subnet=subnet,
        request=copy.deepcopy(request),
        response=copy.deepcopy(response),
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        error=error,
    )
    trace.steps.append(step)
    return step


def _redact_text(text: str) -> str:
    text = _BEARER_RE.sub(f"Bearer {REDACTED}", text)
    for pattern in _API_KEY_RES:
        text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + REDACTED, text)
    text = _MNEMONIC_RE.sub(REDACTED, text)
    return _SS58_RE.sub(lambda m: f"{m.group()[:6]}...{m.group()[-4:]}", text)


def _is_sensitive_key(key: Any) -> bool:
    return isinstance(key, str) and re.sub(r"[^a-z]", "", key.lower()) in _SENSITIVE_KEYS


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, Mapping):
        return {
            (_redact_text(key) if isinstance(key, str) else key): (
                REDACTED if _is_sensitive_key(key) else _redact_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    return value


def redact_trace(trace: WorkflowTrace) -> WorkflowTrace:
    """Return a copy of ``trace`` with secrets scrubbed; the input is untouched.

    Values under credential-like keys (``authorization``, ``api_key``,
    ``mnemonic``, ...) are replaced wholesale.  In every string, Bearer tokens,
    API keys and 12-24 word mnemonics become ``[REDACTED]`` and full SS58
    hotkeys are shortened to ``first6...last4``.
    """
    if not isinstance(trace, WorkflowTrace):
        raise TypeError("trace must be a WorkflowTrace")
    steps = [
        replace(
            step,
            request=_redact_value(step.request),
            response=_redact_value(step.response),
            error=None if step.error is None else _redact_text(step.error),
        )
        for step in trace.steps
    ]
    return WorkflowTrace(trace_id=_redact_text(trace.trace_id), steps=steps)


def summarize_trace(trace: WorkflowTrace) -> dict[str, Any]:
    """Aggregate latency, cost and failures for ``trace``.

    Returns a JSON-friendly dict with ``step_count``, ``total_latency_ms``,
    ``total_cost_usd``, a ``per_subnet`` breakdown keyed by netuid in ascending
    order, and ``first_failure`` (``None`` when every step succeeded).  Totals
    are rounded (3 decimals for ms, 6 for USD) so output is deterministic.
    Error messages are redacted before being reported.
    """
    if not isinstance(trace, WorkflowTrace):
        raise TypeError("trace must be a WorkflowTrace")
    per_subnet: dict[int, dict[str, Any]] = {}
    first_failure: dict[str, Any] | None = None
    for step in trace.steps:
        bucket = per_subnet.setdefault(
            step.subnet, {"steps": 0, "failures": 0, "latency_ms": 0.0, "cost_usd": 0.0}
        )
        bucket["steps"] += 1
        bucket["latency_ms"] += step.latency_ms
        bucket["cost_usd"] += step.cost_usd
        if not step.ok:
            bucket["failures"] += 1
            if first_failure is None:
                first_failure = {
                    "index": step.index,
                    "subnet": step.subnet,
                    "error": _redact_text(step.error or ""),
                }
    for bucket in per_subnet.values():
        bucket["latency_ms"] = round(bucket["latency_ms"], 3)
        bucket["cost_usd"] = round(bucket["cost_usd"], 6)
    return {
        "trace_id": _redact_text(trace.trace_id),
        "step_count": len(trace.steps),
        "total_latency_ms": round(math.fsum(s.latency_ms for s in trace.steps), 3),
        "total_cost_usd": round(math.fsum(s.cost_usd for s in trace.steps), 6),
        "per_subnet": {netuid: per_subnet[netuid] for netuid in sorted(per_subnet)},
        "first_failure": first_failure,
    }


class ReplayMissError(LookupError):
    """Raised when no unconsumed recorded step matches a replayed request."""


class OfflineReplayer:
    """Serve recorded responses for incoming requests without any network I/O.

    Requests are matched on ``(subnet, canonical JSON of request)``, so key
    order inside mappings does not matter.  Identical requests recorded more
    than once are served in their original order; once exhausted, further
    matches raise :class:`ReplayMissError`.
    """

    def __init__(self, trace: WorkflowTrace) -> None:
        if not isinstance(trace, WorkflowTrace):
            raise TypeError("trace must be a WorkflowTrace")
        self._steps = tuple(trace.steps)
        self._queues: dict[tuple[int, str], deque[TraceStep]] = {}
        self.reset()

    def reset(self) -> None:
        """Restore every recorded step so replay starts from the beginning."""
        self._queues = {}
        for step in self._steps:
            self._queues.setdefault((step.subnet, _canonical(step.request)), deque()).append(step)

    @property
    def remaining(self) -> int:
        """Number of recorded steps not yet served."""
        return sum(len(queue) for queue in self._queues.values())

    def replay(self, subnet: int, request: Mapping[str, Any]) -> TraceStep:
        """Return the next recorded step matching ``subnet`` and ``request``.

        Raises ``TypeError`` for a non-mapping or non-JSON request and
        :class:`ReplayMissError` when nothing (more) matches.
        """
        if not isinstance(request, Mapping):
            raise TypeError("request must be a mapping")
        queue = self._queues.get((subnet, _canonical(request)))
        if not queue:
            raise ReplayMissError(f"no recorded step left for subnet {subnet!r} and this request")
        return queue.popleft()
