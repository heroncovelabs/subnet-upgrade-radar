"""Deterministic Finney RPC endpoint scoring and failover selection (stdlib only, offline).

Endpoints are ranked from pre-collected observations by finality freshness (blocks behind the
freshest finalized head seen across all endpoints), error rate and p95 latency. No network calls
are made. Endpoint URLs often embed API keys, so scores only ever expose a redacted
``scheme://host[:port]`` form, and observation reprs omit the raw URL.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence
from urllib.parse import urlsplit

ENDPOINT_KINDS = ("archive", "lite")

_UNKNOWN_ENDPOINT = "<invalid-url>"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (_is_int(value) or isinstance(value, float)) and math.isfinite(value)


@dataclass(frozen=True)
class EndpointObservation:
    """Health observations collected for one RPC endpoint over a sampling window.

    ``finalized_block`` is the latest finalized block number reported by the endpoint, or
    ``None`` if no finalized head could be read. ``latencies_ms`` holds per-request round-trip
    samples; ``errors`` counts failed requests out of ``requests``. Invalid values raise
    ``ValueError``/``TypeError`` at construction; messages never include the raw URL.
    """

    name: str
    url: str = field(repr=False)
    kind: str
    finalized_block: int | None
    latencies_ms: Sequence[float] = ()
    requests: int = 0
    errors: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("endpoint name must be a non-empty string")
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError(f"endpoint {self.name!r}: url must be a non-empty string")
        if self.kind not in ENDPOINT_KINDS:
            raise ValueError(f"endpoint {self.name!r}: kind must be one of {ENDPOINT_KINDS}")
        if self.finalized_block is not None and not (
            _is_int(self.finalized_block) and self.finalized_block >= 0
        ):
            raise ValueError(f"endpoint {self.name!r}: finalized_block must be a non-negative int or None")
        if isinstance(self.latencies_ms, (str, bytes)) or not isinstance(self.latencies_ms, Iterable):
            raise TypeError(f"endpoint {self.name!r}: latencies_ms must be a sequence of numbers")
        latencies = tuple(self.latencies_ms)
        if not all(_is_finite_number(sample) and sample >= 0 for sample in latencies):
            raise ValueError(f"endpoint {self.name!r}: latencies_ms must be finite, non-negative numbers")
        object.__setattr__(self, "latencies_ms", tuple(float(sample) for sample in latencies))
        if not (_is_int(self.requests) and self.requests >= 0):
            raise ValueError(f"endpoint {self.name!r}: requests must be a non-negative int")
        if not (_is_int(self.errors) and 0 <= self.errors <= self.requests):
            raise ValueError(f"endpoint {self.name!r}: errors must be an int between 0 and requests")


@dataclass(frozen=True)
class EndpointScore:
    """Scored endpoint. ``reasons`` lists why it is unhealthy; empty means healthy.

    ``lag_blocks``, ``error_rate`` and ``p95_latency_ms`` are ``None`` when the underlying
    observation had no data to derive them from.
    """

    name: str
    endpoint: str  # redacted scheme://host[:port]; never contains credentials, path or query
    kind: str
    lag_blocks: int | None
    error_rate: float | None
    p95_latency_ms: float | None
    reasons: tuple[str, ...]

    @property
    def healthy(self) -> bool:
        return not self.reasons


def redact_url(url: str) -> str:
    """Reduce ``url`` to ``scheme://host[:port]``, dropping userinfo, path, query and fragment."""
    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return _UNKNOWN_ENDPOINT
    if not parts.scheme or not host:
        return _UNKNOWN_ENDPOINT
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme.lower()}://{host}" + (f":{port}" if port is not None else "")


def _p95(samples: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not samples:
        return None
    ordered = sorted(samples)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _rank_key(score: EndpointScore) -> tuple[object, ...]:
    def worst_if_none(value: float | None) -> float:
        return math.inf if value is None else value

    return (
        not score.healthy,
        worst_if_none(score.lag_blocks),
        worst_if_none(score.error_rate),
        worst_if_none(score.p95_latency_ms),
        ENDPOINT_KINDS.index(score.kind),
        score.name,
    )


def score_endpoints(
    observations: Iterable[EndpointObservation],
    *,
    max_lag_blocks: int = 5,
    max_latency_ms: float = 1500,
) -> list[EndpointScore]:
    """Score and rank endpoints best-first.

    Lag is measured against the highest ``finalized_block`` among all observations. An endpoint
    is healthy when it reported a finalized head within ``max_lag_blocks``, has latency samples
    with p95 at most ``max_latency_ms``, and at least one successful request. Healthy endpoints
    rank first; ties break on lag, error rate, p95 latency, kind (archive first), then name, so
    the result is independent of input order. Raises ``TypeError``/``ValueError`` for
    non-observation items, duplicate names or invalid thresholds.
    """
    if not _is_int(max_lag_blocks) or max_lag_blocks < 0:
        raise ValueError("max_lag_blocks must be a non-negative int")
    if not _is_finite_number(max_latency_ms) or max_latency_ms <= 0:
        raise ValueError("max_latency_ms must be a positive finite number")

    observations = list(observations)
    if not all(isinstance(obs, EndpointObservation) for obs in observations):
        raise TypeError("observations must be EndpointObservation instances")
    names = [obs.name for obs in observations]
    if len(set(names)) != len(names):
        raise ValueError("endpoint names must be unique")

    heads = [obs.finalized_block for obs in observations if obs.finalized_block is not None]
    best_head = max(heads, default=None)

    scores = []
    for obs in observations:
        reasons = []
        lag = None if obs.finalized_block is None else best_head - obs.finalized_block
        if lag is None:
            reasons.append("no_finalized_head")
        elif lag > max_lag_blocks:
            reasons.append("lag_exceeded")
        error_rate = obs.errors / obs.requests if obs.requests else None
        if error_rate is None:
            reasons.append("no_requests")
        elif error_rate >= 1.0:
            reasons.append("all_requests_failed")
        p95 = _p95(obs.latencies_ms)
        if p95 is None:
            reasons.append("no_latency_samples")
        elif p95 > max_latency_ms:
            reasons.append("latency_exceeded")
        scores.append(EndpointScore(
            name=obs.name,
            endpoint=redact_url(obs.url),
            kind=obs.kind,
            lag_blocks=lag,
            error_rate=error_rate,
            p95_latency_ms=p95,
            reasons=tuple(reasons),
        ))
    return sorted(scores, key=_rank_key)


def select_primary_and_fallbacks(
    observations: Iterable[EndpointObservation],
    *,
    require_archive: bool = False,
    max_fallbacks: int = 2,
    max_lag_blocks: int = 5,
    max_latency_ms: float = 1500,
) -> tuple[EndpointScore | None, list[EndpointScore]]:
    """Pick the best healthy endpoint as primary plus up to ``max_fallbacks`` healthy fallbacks.

    With ``require_archive`` only archive endpoints are eligible (e.g. for historical state
    queries). Returns ``(None, [])`` when no eligible endpoint is healthy. Thresholds are passed
    through to :func:`score_endpoints`.
    """
    if not _is_int(max_fallbacks) or max_fallbacks < 0:
        raise ValueError("max_fallbacks must be a non-negative int")
    ranked = score_endpoints(observations, max_lag_blocks=max_lag_blocks, max_latency_ms=max_latency_ms)
    eligible = [
        score for score in ranked
        if score.healthy and (not require_archive or score.kind == "archive")
    ]
    if not eligible:
        return None, []
    return eligible[0], eligible[1:1 + max_fallbacks]
