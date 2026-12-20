"""Multi-subnet upgrade risk matrix for maintainer outreach (pure Python stdlib).

Each input row describes how many breaking and additive runtime changes touch
one subnet::

    {"subnet_id": "sn1", "breaking_changes": 2, "additive_changes": 3}

:func:`build_risk_matrix` scores every subnet as
``breaking_changes * 3 + additive_changes`` (rounded to 2 decimals) and
assigns a tier: ``high`` at a score of 9 or more, ``medium`` at 4 or more and
``low`` otherwise.  Risks are ordered by descending score, then ascending
``subnet_id``.  :func:`render_risk_matrix` turns the risks into a deterministic
Markdown table with a header row and one row per subnet.

Malformed input raises ``ValueError``: a row that is not a mapping, a blank
or non-string ``subnet_id``, or a change count that is not a non-negative
integer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_WEIGHT",
    "HIGH_THRESHOLD",
    "MEDIUM_THRESHOLD",
    "SubnetRisk",
    "build_risk_matrix",
    "render_risk_matrix",
]

BREAKING_WEIGHT = 3
HIGH_THRESHOLD = 9
MEDIUM_THRESHOLD = 4

_HEADER = ("Subnet", "Breaking", "Additive", "Risk score", "Tier")


@dataclass(frozen=True)
class SubnetRisk:
    """Upgrade risk of one subnet."""

    subnet_id: str
    breaking_changes: int
    additive_changes: int
    risk_score: float
    tier: str


def _tier(risk_score: float) -> str:
    if risk_score >= HIGH_THRESHOLD:
        return "high"
    if risk_score >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def _count(row: Mapping[str, object], key: str, where: str) -> int:
    value = row.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: {key} must be a non-negative integer")
    return value


def _subnet_risk(row: object, where: str) -> SubnetRisk:
    if not isinstance(row, Mapping):
        raise ValueError(f"{where}: each row must be a mapping")
    subnet_id = row.get("subnet_id")
    if not isinstance(subnet_id, str) or not subnet_id.strip():
        raise ValueError(f"{where}: subnet_id must be a non-blank string")
    breaking = _count(row, "breaking_changes", where)
    additive = _count(row, "additive_changes", where)
    risk_score = round(float(breaking * BREAKING_WEIGHT + additive), 2)
    return SubnetRisk(
        subnet_id=subnet_id.strip(),
        breaking_changes=breaking,
        additive_changes=additive,
        risk_score=risk_score,
        tier=_tier(risk_score),
    )


def build_risk_matrix(rows: Iterable[Mapping[str, object]]) -> list[SubnetRisk]:
    """Score every row and return the risks, riskiest first.

    Ties on ``risk_score`` are broken by ascending ``subnet_id``.
    """
    risks = [_subnet_risk(row, f"row {index}") for index, row in enumerate(rows)]
    return sorted(risks, key=lambda risk: (-risk.risk_score, risk.subnet_id))


def _cell(text: str) -> str:
    """Keep a value on one line and stop it from breaking the table."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_risk_matrix(risks: Iterable[SubnetRisk]) -> str:
    """Render ``risks`` as a Markdown table, in the order given.

    The text is the header row, the ``---`` delimiter row and one row per
    subnet, ending with a single trailing newline.
    """
    lines = [
        "| " + " | ".join(_HEADER) + " |",
        "| " + " | ".join("---" for _ in _HEADER) + " |",
    ]
    for risk in risks:
        cells = (
            _cell(risk.subnet_id),
            str(risk.breaking_changes),
            str(risk.additive_changes),
            f"{risk.risk_score:.2f}",
            risk.tier,
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
