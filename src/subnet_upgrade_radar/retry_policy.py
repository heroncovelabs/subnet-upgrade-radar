"""Deterministic HTTP retry policy: backoff computation and status classification.

Stdlib only and side-effect free: nothing here sleeps or performs network I/O.
Callers decide *whether* to retry with :func:`should_retry_status` and *how long*
to wait with :func:`compute_backoff_seconds` (or the server's ``Retry-After``).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

#: Methods that are idempotent per RFC 9110 and therefore safe to replay.
IDEMPOTENT_METHODS: frozenset[str] = frozenset(
    {"GET", "HEAD", "OPTIONS", "TRACE", "PUT", "DELETE"}
)

#: Gateway/availability failures that are worth retrying for replay-safe requests.
TRANSIENT_SERVER_STATUSES: frozenset[int] = frozenset({502, 503, 504})

TOO_MANY_REQUESTS = 429


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff parameters.

    The delay before retry ``n`` (1-based) is
    ``min(max_delay_seconds, base_delay_seconds * multiplier ** (n - 1))``,
    optionally scaled by a seeded jitter factor in ``[1 - jitter, 1 + jitter]``.
    """

    max_attempts: int = 5
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError("max_attempts must be an int")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        for name in ("base_delay_seconds", "max_delay_seconds", "multiplier", "jitter"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")
        if self.base_delay_seconds > self.max_delay_seconds:
            raise ValueError("base_delay_seconds must not exceed max_delay_seconds")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if self.jitter > 1:
            raise ValueError("jitter must be within [0, 1]")


@dataclass(frozen=True)
class RetryDecision:
    """Outcome of classifying a response.

    ``delay_seconds`` is set only when the server supplied a usable
    ``Retry-After`` value; otherwise callers should use
    :func:`compute_backoff_seconds`.
    """

    retry: bool
    reason: str
    delay_seconds: float | None = None


def compute_backoff_seconds(
    attempt: int,
    policy: RetryPolicy,
    *,
    seed: int | None = None,
) -> float:
    """Return the delay in seconds before retry number ``attempt`` (1-based).

    Without ``seed`` no jitter is applied, so the result is a pure function of
    ``attempt`` and ``policy``. With ``seed`` the jitter is drawn from a private
    ``random.Random(seed)``, so identical inputs always give identical output.
    The result is always within ``[0, policy.max_delay_seconds]``.
    """
    if isinstance(attempt, bool) or not isinstance(attempt, int):
        raise TypeError("attempt must be an int")
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an int or None")

    try:
        delay = policy.base_delay_seconds * policy.multiplier ** (attempt - 1)
    except OverflowError:
        delay = math.inf
    delay = min(delay, policy.max_delay_seconds)

    if seed is not None and policy.jitter > 0:
        factor = random.Random(seed).uniform(1 - policy.jitter, 1 + policy.jitter)
        delay *= factor
    return float(min(max(delay, 0.0), policy.max_delay_seconds))


def parse_retry_after(
    value: str | int | float | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse a ``Retry-After`` header into non-negative seconds.

    Accepts delta-seconds (``"120"``) or an HTTP-date. HTTP-dates are measured
    against ``now`` (default: current UTC time); pass ``now`` for determinism.
    Returns ``None`` for missing, empty, negative, or malformed values.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.isascii() and text.isdigit():
        try:
            return float(int(text))
        except OverflowError:
            return None
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    reference = now if now is not None else datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    return max((when - reference).total_seconds(), 0.0)


def should_retry_status(
    status_code: int,
    method: str,
    has_idempotency_key: bool,
    *,
    retry_after: str | int | float | None = None,
    now: datetime | None = None,
) -> RetryDecision:
    """Decide whether a response with ``status_code`` should be retried.

    * ``429``: always retryable (the request was rejected before processing);
      a valid ``retry_after`` is surfaced as ``delay_seconds``.
    * ``502``/``503``/``504``: retryable only when replay is safe, i.e. the
      method is idempotent or the request carries an idempotency key. ``503``
      also honours ``retry_after``.
    * Other ``4xx``/``5xx``, non-error statuses, and malformed status codes are
      not retried.

    Reasons are fixed strings and never echo caller-supplied values.
    """
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        return RetryDecision(retry=False, reason="invalid_status")
    if not 100 <= status_code <= 599:
        return RetryDecision(retry=False, reason="invalid_status")
    if status_code < 400:
        return RetryDecision(retry=False, reason="not_an_error")

    if status_code == TOO_MANY_REQUESTS:
        return RetryDecision(
            retry=True,
            reason="rate_limited",
            delay_seconds=parse_retry_after(retry_after, now=now),
        )

    if status_code in TRANSIENT_SERVER_STATUSES:
        normalized = method.strip().upper() if isinstance(method, str) else ""
        if normalized not in IDEMPOTENT_METHODS and has_idempotency_key is not True:
            return RetryDecision(retry=False, reason="unsafe_to_replay")
        delay = parse_retry_after(retry_after, now=now) if status_code == 503 else None
        return RetryDecision(retry=True, reason="transient_server_error", delay_seconds=delay)

    if status_code < 500:
        return RetryDecision(retry=False, reason="non_retryable_client_error")
    return RetryDecision(retry=False, reason="non_retryable_server_error")
