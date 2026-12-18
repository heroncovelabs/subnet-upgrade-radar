"""Deterministic risk scoring for subnet runtime upgrades (stdlib only).

The score is the sum of four capped factor contributions, bounded to 0-100:

* breaking_calls_count   -> up to 40 points (8 per breaking call)
* storage_migrations     -> up to 25 points (6 per storage migration)
* lead_time_hours        -> up to 20 points (less notice means more risk)
* active_subnet_count    -> up to 15 points (1 per 4 active subnets)

Severity tiers: low (0-24), medium (25-49), high (50-74), critical (75-100).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

MAX_SCORE = 100

_BREAKING_PER_CALL = 8
_BREAKING_MAX = 40
_MIGRATION_PER_ITEM = 6
_MIGRATION_MAX = 25
_SUBNETS_PER_POINT = 4
_SUBNETS_MAX = 15
_LEAD_MAX = 20

_REQUIRED_FIELDS = (
    "breaking_calls_count",
    "storage_migrations",
    "lead_time_hours",
    "active_subnet_count",
)


def _require_number(event: Mapping[str, Any], field: str) -> float:
    if field not in event:
        raise ValueError(f"change_event missing required field: {field}")
    value = event[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _lead_time_points(hours: float) -> int:
    """Shorter notice periods carry more risk."""
    if hours < 24:
        return 20
    if hours < 72:
        return 12
    if hours < 168:
        return 6
    return 0


def severity_for_score(score: int) -> str:
    """Map a 0-100 score to a severity tier."""
    if score >= 75:
        return "critical"
    if score >= 50:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


def score_upgrade_risk(change_event: Mapping[str, Any]) -> dict:
    """Score an upgrade change event.

    Returns a dict with keys ``score`` (int 0-100), ``severity`` (str),
    and ``factors`` (list of dicts, in fixed order, each with ``name``,
    ``value``, ``points``, ``max_points``).

    Raises ValueError for missing, non-numeric, negative or non-finite inputs.
    """
    if not isinstance(change_event, Mapping):
        raise ValueError("change_event must be a mapping")

    values = {field: _require_number(change_event, field) for field in _REQUIRED_FIELDS}

    breaking = int(values["breaking_calls_count"])
    migrations = int(values["storage_migrations"])
    lead_hours = values["lead_time_hours"]
    subnets = int(values["active_subnet_count"])

    factors = [
        {
            "name": "breaking_calls",
            "value": breaking,
            "points": min(breaking * _BREAKING_PER_CALL, _BREAKING_MAX),
            "max_points": _BREAKING_MAX,
        },
        {
            "name": "storage_migrations",
            "value": migrations,
            "points": min(migrations * _MIGRATION_PER_ITEM, _MIGRATION_MAX),
            "max_points": _MIGRATION_MAX,
        },
        {
            "name": "lead_time",
            "value": lead_hours,
            "points": _lead_time_points(lead_hours),
            "max_points": _LEAD_MAX,
        },
        {
            "name": "active_subnets",
            "value": subnets,
            "points": min(subnets // _SUBNETS_PER_POINT, _SUBNETS_MAX),
            "max_points": _SUBNETS_MAX,
        },
    ]

    total = sum(f["points"] for f in factors)
    score = max(0, min(MAX_SCORE, int(total)))
    return {
        "score": score,
        "severity": severity_for_score(score),
        "factors": factors,
    }
