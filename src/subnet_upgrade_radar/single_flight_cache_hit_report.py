"""Quantify DB read savings of a single-flight TTL cache under request bursts.

Strictly read-only, deterministic analytics (stdlib only): a recorded request
trace is replayed against a modelled cache, nothing is fetched or mutated.

Each request is a mapping ``{"key": "subnet:7", "at_ms": 1200}``.  For every
key the model keeps one cache entry and at most one in-flight DB read:

* a request arriving while a fresh value is cached is a **hit**;
* a request arriving while a DB read for its key is in flight is
  **coalesced** onto that read (single-flight) instead of issuing its own;
* any other request is a **miss** that leads a new DB read.  The read starts
  at ``at_ms``, completes at ``at_ms + fetch_latency_ms`` and the value then
  stays fresh for ``ttl_ms`` (a request at exactly the expiry instant misses).

Reported ratios:

* ``hit_rate = hits / requests``;
* ``coalescing_efficiency = coalesced / (requests - hits)``, the share of
  cache misses absorbed by an in-flight read;
* ``db_read_savings_ratio = 1 - db_reads / requests``, versus no cache at all.

``db_reads_cache_only`` is the number of reads the same cache would issue
without single-flight, when every coalesced waiter stampedes the DB itself.
Requests are replayed in ``(at_ms, input order)`` order and ratios use exact
:class:`fractions.Fraction` arithmetic, so equal inputs give identical output.
Reports hold aggregate counts only and are safe to publish in a public repo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

__all__ = [
    "SIGNATURE",
    "analyze_single_flight_cache",
    "render_markdown",
]

SIGNATURE = "The Ormas team"

RATIO_DECIMALS = 6
"""Decimal places kept on reported ratios."""


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


def _ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(float(Fraction(numerator, denominator)), RATIO_DECIMALS)


def _requests(requests: Any) -> list[tuple[int, int, str]]:
    """Return validated ``(at_ms, input_index, key)`` tuples in replay order."""
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a list of request mappings")
    parsed = []
    for index, request in enumerate(requests):
        if not isinstance(request, Mapping):
            raise TypeError(f"request {index} must be a mapping, got {type(request).__name__}")
        for field in ("key", "at_ms"):
            if field not in request:
                raise ValueError(f"request {index} is missing {field!r}")
        key = request["key"]
        if not isinstance(key, str) or not key:
            raise ValueError(f"key of request {index} must be a non-empty string, got {key!r}")
        parsed.append((_non_negative_int(request["at_ms"], f"at_ms of request {index}"), index, key))
    parsed.sort()
    return parsed


def _new_key_stats() -> dict[str, int]:
    return {"requests": 0, "hits": 0, "coalesced": 0, "db_reads": 0, "max_coalesced_per_read": 0}


def analyze_single_flight_cache(
    requests: Sequence[Mapping[str, Any]], *, ttl_ms: int, fetch_latency_ms: int
) -> dict[str, Any]:
    """Replay ``requests`` through a single-flight TTL cache and report savings.

    ``ttl_ms`` must be a positive integer and ``fetch_latency_ms`` a
    non-negative integer.  Raises ``TypeError`` or ``ValueError`` for a
    malformed trace or parameters.
    """
    if isinstance(ttl_ms, bool) or not isinstance(ttl_ms, int) or ttl_ms <= 0:
        raise ValueError(f"ttl_ms must be a positive integer, got {ttl_ms!r}")
    _non_negative_int(fetch_latency_ms, "fetch_latency_ms")
    trace = _requests(requests)

    stats: dict[str, dict[str, int]] = {}
    # Per key: (read completion, value expiry) of the latest DB read.
    flights: dict[str, tuple[int, int]] = {}
    waiters: dict[str, int] = {}
    for at_ms, _, key in trace:
        key_stats = stats.setdefault(key, _new_key_stats())
        key_stats["requests"] += 1
        flight = flights.get(key)
        if flight is not None and flight[0] <= at_ms < flight[1]:
            key_stats["hits"] += 1
        elif flight is not None and at_ms < flight[0]:
            key_stats["coalesced"] += 1
            waiters[key] += 1
            key_stats["max_coalesced_per_read"] = max(key_stats["max_coalesced_per_read"], waiters[key])
        else:
            key_stats["db_reads"] += 1
            completes = at_ms + fetch_latency_ms
            flights[key] = (completes, completes + ttl_ms)
            waiters[key] = 0

    totals = _new_key_stats()
    for key_stats in stats.values():
        for field in ("requests", "hits", "coalesced", "db_reads"):
            totals[field] += key_stats[field]
        totals["max_coalesced_per_read"] = max(totals["max_coalesced_per_read"], key_stats["max_coalesced_per_read"])

    def summarize(counts: Mapping[str, int]) -> dict[str, Any]:
        total, hits, coalesced, db_reads = counts["requests"], counts["hits"], counts["coalesced"], counts["db_reads"]
        return {
            "requests": total,
            "hits": hits,
            "coalesced": coalesced,
            "db_reads": db_reads,
            "max_coalesced_per_read": counts["max_coalesced_per_read"],
            "db_reads_without_cache": total,
            "db_reads_cache_only": db_reads + coalesced,
            "db_reads_saved": total - db_reads,
            "hit_rate": _ratio(hits, total),
            "coalescing_efficiency": _ratio(coalesced, total - hits),
            "db_read_savings_ratio": _ratio(total - db_reads, total),
        }

    return {
        "ttl_ms": ttl_ms,
        "fetch_latency_ms": fetch_latency_ms,
        "key_count": len(stats),
        "totals": summarize(totals),
        "keys": [{"key": key, **summarize(stats[key])} for key in sorted(stats)],
    }


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render an :func:`analyze_single_flight_cache` report as Markdown."""
    totals = report["totals"]
    lines = [
        "# Single-flight cache hit report",
        "",
        f"- TTL: {report['ttl_ms']} ms, DB read latency: {report['fetch_latency_ms']} ms",
        f"- Requests: {totals['requests']} across {report['key_count']} keys",
        f"- Cache hits: {totals['hits']} (hit rate {totals['hit_rate']})",
        f"- Coalesced: {totals['coalesced']} (coalescing efficiency {totals['coalescing_efficiency']})",
        f"- DB reads: {totals['db_reads']} (cache only: {totals['db_reads_cache_only']}, "
        f"no cache: {totals['db_reads_without_cache']})",
        f"- DB reads saved: {totals['db_reads_saved']} (savings ratio {totals['db_read_savings_ratio']})",
        "",
    ]
    if report["keys"]:
        lines += [
            "| Key | Requests | Hits | Coalesced | DB reads | Hit rate | Coalescing efficiency | Savings ratio |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in report["keys"]:
            cells = (
                row["key"],
                row["requests"],
                row["hits"],
                row["coalesced"],
                row["db_reads"],
                row["hit_rate"],
                row["coalescing_efficiency"],
                row["db_read_savings_ratio"],
            )
            lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    else:
        lines.append("_No requests in trace._")
    lines += ["", f"-- {SIGNATURE}", ""]
    return "\n".join(lines)
