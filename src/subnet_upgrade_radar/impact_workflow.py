"""End-to-end upgrade impact report for subnet operators (pure stdlib).

:func:`run_upgrade_impact_report` chains the radar's building blocks into one
operator-ready verdict:

1. :mod:`runtime_diff` compares the two metadata snapshots.
2. :mod:`breaking_call_index` finds pallet/call index shifts and reuses.
3. :mod:`watch_matrix` projects the next epoch of every monitored netuid.
4. :mod:`risk_scorer` scores the upgrade from the breaking calls, storage
   migrations, lead time (until the earliest monitored epoch) and subnet count.
5. :mod:`node_inventory` checks the fleet against the target ``spec_version``.
6. :mod:`rollback_plan` decides whether the upgrade can be rolled back.

The verdict is ``"go"``, ``"caution"`` or ``"hold"``: the most severe level of
any reason raised along the way. The wall clock is never read; ``now_utc`` is
the only time source, so identical inputs always yield identical reports.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from .breaking_call_index import find_call_index_shifts, index_extrinsic_calls
from .node_inventory import evaluate_fleet_versions
from .risk_scorer import score_upgrade_risk
from .rollback_plan import generate_rollback_checklist
from .runtime_diff import diff_runtime_metadata
from .watch_matrix import build_watch_matrix

__all__ = ["DEFAULT_TEMPO", "VERDICT_GO", "VERDICT_CAUTION", "VERDICT_HOLD", "run_upgrade_impact_report"]

DEFAULT_TEMPO = 360  # Finney's default subnet tempo in blocks

VERDICT_GO = "go"
VERDICT_CAUTION = "caution"
VERDICT_HOLD = "hold"
_VERDICT_RANK = {VERDICT_GO: 0, VERDICT_CAUTION: 1, VERDICT_HOLD: 2}

_BROKEN_CALL_KINDS = ("call_removed", "call_index_changed")
_STORAGE_MIGRATION_KINDS = ("storage_type_changed", "storage_removed")
_RISK_LEVELS = {"critical": VERDICT_HOLD, "high": VERDICT_HOLD, "medium": VERDICT_CAUTION}


def _require_spec_version(meta: Any, side: str) -> int:
    value = meta.get("spec_version") if isinstance(meta, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{side}_meta must declare a non-negative integer spec_version")
    return value


def _require_now(now_utc: Any) -> datetime:
    if not isinstance(now_utc, datetime) or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be a timezone-aware datetime")
    return now_utc.astimezone(timezone.utc)


def _require_block(current_block: Any) -> int:
    if isinstance(current_block, bool) or not isinstance(current_block, int) or current_block < 0:
        raise ValueError("current_block must be a non-negative integer")
    return current_block


def _broken_calls(
    diff: Mapping[str, Any], shifts: list[dict[str, Any]], before_meta: Mapping[str, Any]
) -> list[str]:
    """Return sorted ``"Pallet.call"`` names whose encoded extrinsics stop working."""
    broken = {f"{c['pallet']}.{c['item']}" for c in diff["changes"] if c["kind"] in _BROKEN_CALL_KINDS}
    broken.update(f"{s['pallet']}.{s['call']}" for s in shifts)
    removed_pallets = {c["pallet"] for c in diff["changes"] if c["kind"] == "pallet_removed"}
    broken.update(
        name for name in index_extrinsic_calls(before_meta) if name.split(".", 1)[0] in removed_pallets
    )
    return sorted(broken)


def _storage_migrations(diff: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Storage changes the target runtime must migrate; none can be undone by a downgrade."""
    return [
        {"name": f"{c['pallet']}.{c['item']}", "reversible": False, "description": c["detail"]}
        for c in diff["changes"]
        if c["kind"] in _STORAGE_MIGRATION_KINDS
    ]


def _watch_subnets(
    netuids: Any, *, current_block: int, from_spec: int, to_spec: int, breaking_changes: int
) -> list[dict[str, Any]]:
    """Expand bare netuids or subnet mappings into watch-matrix records."""
    if isinstance(netuids, (str, bytes, Mapping)) or not isinstance(netuids, Iterable):
        raise ValueError("netuids must be an iterable of netuids or subnet mappings")
    subnets = []
    for entry in netuids:
        record = {"tempo": DEFAULT_TEMPO, **entry} if isinstance(entry, Mapping) else {
            "netuid": entry, "tempo": DEFAULT_TEMPO
        }
        record.update(
            current_block=current_block,
            spec_version=from_spec,
            target_spec_version=to_spec,
            breaking_changes=breaking_changes,
        )
        subnets.append(record)
    return subnets


def run_upgrade_impact_report(
    before_meta: Mapping[str, Any],
    after_meta: Mapping[str, Any],
    *,
    subnet_nodes: Iterable[Mapping[str, Any]],
    netuids: Iterable[Any],
    current_block: int,
    now_utc: datetime,
) -> dict[str, Any]:
    """Assess a runtime upgrade from ``before_meta`` to ``after_meta``.

    Both snapshots must declare an integer ``spec_version``. ``subnet_nodes``
    are fleet node mappings as accepted by
    :func:`~subnet_upgrade_radar.node_inventory.evaluate_fleet_versions`, checked
    against the target ``spec_version``. ``netuids`` lists the monitored subnets,
    each a bare netuid or a mapping with ``netuid`` and optional ``tempo``
    (default :data:`DEFAULT_TEMPO`), ``name`` or ``last_epoch_block``.
    ``current_block`` is the chain head and ``now_utc`` a timezone-aware
    datetime used to timestamp the report and the next epoch.

    Returns a dict with ``generated_at``, ``current_block``,
    ``from_spec_version``, ``to_spec_version``, ``verdict``, ``reasons`` (each
    ``{"level", "source", "message"}``), ``breaking_calls``,
    ``storage_migrations``, ``next_epoch_utc`` and the component outputs
    ``runtime_diff``, ``call_index_shifts``, ``risk``, ``fleet``,
    ``watch_matrix`` and ``rollback``.

    Raises ``ValueError`` (or ``TypeError`` from a component) on invalid input.
    """
    from_spec = _require_spec_version(before_meta, "before")
    to_spec = _require_spec_version(after_meta, "after")
    now = _require_now(now_utc)
    block = _require_block(current_block)

    diff = diff_runtime_metadata(before_meta, after_meta)
    shifts = find_call_index_shifts(before_meta, after_meta)
    broken_calls = _broken_calls(diff, shifts, before_meta)
    migrations = _storage_migrations(diff)

    matrix = build_watch_matrix(_watch_subnets(
        netuids,
        current_block=block,
        from_spec=from_spec,
        to_spec=to_spec,
        breaking_changes=len(broken_calls) + len(migrations),
    ))
    next_eta_s = matrix["summary"]["next_epoch_eta_seconds"]
    # Without monitored subnets there is no epoch to wait for: assume no notice.
    lead_time_hours = 0.0 if next_eta_s is None else next_eta_s / 3600

    risk = score_upgrade_risk({
        "breaking_calls_count": len(broken_calls),
        "storage_migrations": len(migrations),
        "lead_time_hours": lead_time_hours,
        "active_subnet_count": matrix["subnet_count"],
    })
    fleet = evaluate_fleet_versions(subnet_nodes, target_spec_version=to_spec)
    rollback = generate_rollback_checklist(
        f"{from_spec}.0.0", f"{to_spec}.0.0", storage_migrations=migrations
    )

    reasons: list[dict[str, str]] = []

    def flag(level: str, source: str, message: str) -> None:
        reasons.append({"level": level, "source": source, "message": message})

    if risk["severity"] in _RISK_LEVELS:
        flag(_RISK_LEVELS[risk["severity"]], "risk_scorer",
             f"upgrade risk is {risk['severity']} (score {risk['score']}/100)")
    if fleet["total"] == 0:
        flag(VERDICT_HOLD, "node_inventory", "no subnet nodes were inventoried")
    if fleet["counts"]["unreachable"]:
        flag(VERDICT_HOLD, "node_inventory",
             f"{fleet['counts']['unreachable']} node(s) unreachable")
    if fleet["counts"]["lagging_spec"]:
        flag(VERDICT_CAUTION, "node_inventory",
             f"{fleet['counts']['lagging_spec']} node(s) below target spec_version {to_spec}")
    if not rollback["reversible"]:
        flag(VERDICT_CAUTION, "rollback_plan",
             f"{len(rollback['irreversible_reasons'])} irreversible storage migration(s); "
             "rollback requires a snapshot restore")

    verdict = max((r["level"] for r in reasons), key=_VERDICT_RANK.__getitem__, default=VERDICT_GO)
    next_epoch_utc = None if next_eta_s is None else (now + timedelta(seconds=next_eta_s)).isoformat()

    return {
        "generated_at": now.isoformat(),
        "current_block": block,
        "from_spec_version": from_spec,
        "to_spec_version": to_spec,
        "verdict": verdict,
        "reasons": reasons,
        "breaking_calls": broken_calls,
        "storage_migrations": [m["name"] for m in migrations],
        "next_epoch_utc": next_epoch_utc,
        "runtime_diff": diff,
        "call_index_shifts": shifts,
        "risk": risk,
        "fleet": fleet,
        "watch_matrix": matrix,
        "rollback": rollback,
    }
