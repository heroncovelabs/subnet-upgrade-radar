"""Miner claim-cap and concurrency-cap utilization alerts (stdlib only).

Each miner reports usage against three ceilings: a per-token daily claim cap,
an org-wide daily claim cap and a concurrency cap.  Utilization is
``used / cap`` computed with exact :class:`~fractions.Fraction` arithmetic.
Only high-acceptance miners (Graded acceptance rate at or above
``min_acceptance``) are flagged, because they are the ones most likely to be
throttled by a ceiling.  Output is deterministic: no clock or randomness.

Severity is ``"critical"`` when utilization >= ``critical`` threshold and
``"warning"`` when >= ``warn`` threshold.  Alerts sort by severity, then
utilization (descending), then miner id and ceiling name.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

CEILING_TOKEN = "token_claims"
CEILING_ORG = "org_claims"
CEILING_CONCURRENCY = "concurrency"
CEILINGS = (CEILING_TOKEN, CEILING_ORG, CEILING_CONCURRENCY)

SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

DEFAULT_WARN = Fraction(8, 10)
DEFAULT_CRITICAL = Fraction(95, 100)
DEFAULT_MIN_ACCEPTANCE = Fraction(8, 10)

SIGNATURE = "The Ormas team"


def _nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _cap(name: str, value: object) -> int:
    v = _nonneg_int(name, value)
    if v == 0:
        raise ValueError(f"{name} must be positive")
    return v


@dataclass(frozen=True)
class MinerUsage:
    """Usage snapshot for one miner (Graded counts for acceptance)."""

    miner_id: str
    token_claims: int
    token_cap: int
    org_claims: int
    org_cap: int
    concurrent: int
    concurrency_cap: int
    accepted: int
    graded: int

    def __post_init__(self) -> None:
        if not isinstance(self.miner_id, str) or not self.miner_id.strip():
            raise ValueError("miner_id must be a non-empty string")
        for n in ("token_claims", "org_claims", "concurrent", "accepted", "graded"):
            _nonneg_int(n, getattr(self, n))
        for n in ("token_cap", "org_cap", "concurrency_cap"):
            _cap(n, getattr(self, n))
        if self.accepted > self.graded:
            raise ValueError("accepted must not exceed graded")

    @property
    def acceptance(self) -> Fraction:
        """Graded acceptance rate; zero when nothing has been graded."""
        return Fraction(self.accepted, self.graded) if self.graded else Fraction(0)

    def utilization(self, ceiling: str) -> Fraction:
        if ceiling == CEILING_TOKEN:
            return Fraction(self.token_claims, self.token_cap)
        if ceiling == CEILING_ORG:
            return Fraction(self.org_claims, self.org_cap)
        if ceiling == CEILING_CONCURRENCY:
            return Fraction(self.concurrent, self.concurrency_cap)
        raise ValueError(f"unknown ceiling: {ceiling!r}")


def _pct(value: Fraction) -> str:
    # Round half up to one decimal place, exactly.
    tenths = (value * 1000 + Fraction(1, 2)).__floor__()
    return f"{tenths // 10}.{tenths % 10}%"


@dataclass(frozen=True)
class CapAlert:
    miner_id: str
    ceiling: str
    severity: str
    utilization: Fraction
    acceptance: Fraction

    @property
    def utilization_pct(self) -> str:
        return _pct(self.utilization)


def _fraction(name: str, value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an int or Fraction")
    f = Fraction(value)
    if f < 0 or f > 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return f


def coerce_usage(item: MinerUsage | Mapping[str, object]) -> MinerUsage:
    """Accept a :class:`MinerUsage` or a mapping with its field names."""
    if isinstance(item, MinerUsage):
        return item
    if not isinstance(item, Mapping):
        raise TypeError("usage must be a MinerUsage or a mapping")
    fields = MinerUsage.__dataclass_fields__
    missing = [k for k in fields if k not in item]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    extra = sorted(k for k in item if k not in fields)
    if extra:
        raise ValueError(f"unknown fields: {', '.join(extra)}")
    return MinerUsage(**{k: item[k] for k in fields})  # type: ignore[arg-type]


def find_cap_alerts(
    usages: Iterable[MinerUsage | Mapping[str, object]],
    *,
    warn: int | Fraction = DEFAULT_WARN,
    critical: int | Fraction = DEFAULT_CRITICAL,
    min_acceptance: int | Fraction = DEFAULT_MIN_ACCEPTANCE,
) -> list[CapAlert]:
    """Return alerts for high-acceptance miners nearing any ceiling."""
    w = _fraction("warn", warn)
    c = _fraction("critical", critical)
    m = _fraction("min_acceptance", min_acceptance)
    if w > c:
        raise ValueError("warn must not exceed critical")
    if w == 0:
        raise ValueError("warn must be positive")
    if isinstance(usages, (str, bytes, Mapping)):
        raise TypeError("usages must be an iterable of usage records")
    rows = [coerce_usage(u) for u in usages]
    seen: set[str] = set()
    for r in rows:
        if r.miner_id in seen:
            raise ValueError(f"duplicate miner_id: {r.miner_id}")
        seen.add(r.miner_id)
    alerts: list[CapAlert] = []
    for r in rows:
        acc = r.acceptance
        if acc < m:
            continue
        for ceiling in CEILINGS:
            u = r.utilization(ceiling)
            if u >= c:
                sev = SEVERITY_CRITICAL
            elif u >= w:
                sev = SEVERITY_WARNING
            else:
                continue
            alerts.append(CapAlert(r.miner_id, ceiling, sev, u, acc))
    alerts.sort(
        key=lambda a: (
            a.severity != SEVERITY_CRITICAL,
            -a.utilization,
            a.miner_id,
            a.ceiling,
        )
    )
    return alerts


def render_alerts(alerts: Iterable[CapAlert]) -> str:
    """Render alerts as deterministic plain text signed by the team."""
    lines = ["Miner cap utilization alerts (Graded acceptance)"]
    items = list(alerts)
    if not items:
        lines.append("- none")
    for a in items:
        lines.append(
            f"- [{a.severity}] {a.miner_id} {a.ceiling} at {a.utilization_pct}"
            f" (acceptance {_pct(a.acceptance)})"
        )
    lines.append("")
    lines.append(SIGNATURE)
    return "\n".join(lines) + "\n"
