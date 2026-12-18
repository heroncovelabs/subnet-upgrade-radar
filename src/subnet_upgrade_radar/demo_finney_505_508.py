"""Offline, reproducible Finney runtime spec 505 -> 508 upgrade simulation (pure stdlib).

:func:`build_finney_505_to_508_fixture` assembles a self-contained fixture from the
built-in Finney snapshots plus a representative upgrade announcement and validator
fleet. :func:`run_finney_demo` feeds such a fixture through the full impact pipeline
(metadata diff, migration report, risk score and rolling-upgrade plan) so operators
can exercise the complete report without network access.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from .diff import diff_runtime_metadata
from .finney_fixtures import get_builtin_snapshot
from .normalize import snapshot_sha256
from .report import render_json, render_markdown
from .risk_scorer import score_upgrade_risk
from .upgrade_sim import simulate_rolling_upgrade

BEFORE_SPEC = 505
AFTER_SPEC = 508

_STORAGE_MIGRATION_KINDS = frozenset({"storage_removed", "storage_type_changed"})
_REQUIRED_KEYS = ("before", "after", "upgrade_event", "nodes", "rollout")


def build_finney_505_to_508_fixture() -> dict:
    """Return a fresh, deterministic fixture describing the Finney 505 -> 508 upgrade.

    The fixture holds the normalized 505 and 508 runtime snapshots (with their
    SHA-256 digests), the upgrade announcement used for risk scoring, a five-node
    validator fleet and the rollout parameters. Every call returns an independent copy.
    """
    before = get_builtin_snapshot(BEFORE_SPEC)
    after = get_builtin_snapshot(AFTER_SPEC)
    return {
        "network": "finney",
        "before": before,
        "after": after,
        "snapshot_sha256": {
            str(BEFORE_SPEC): snapshot_sha256(before),
            str(AFTER_SPEC): snapshot_sha256(after),
        },
        "upgrade_event": {"lead_time_hours": 48, "active_subnet_count": 64},
        "nodes": [
            {"id": "finney-validator-01", "region": "us-east"},
            {"id": "finney-validator-02", "region": "us-west"},
            {"id": "finney-validator-03", "region": "eu-central"},
            {"id": "finney-validator-04", "region": "eu-west"},
            {"id": "finney-validator-05", "region": "ap-southeast"},
        ],
        "rollout": {"max_unavailable": 2, "step_duration_s": 300},
    }


def _spec_version(snapshot: Any, label: str) -> int:
    if not isinstance(snapshot, Mapping):
        raise ValueError(f"fixture '{label}' must be a mapping")
    spec = snapshot.get("spec_version")
    if isinstance(spec, bool) or not isinstance(spec, int):
        raise ValueError(f"fixture '{label}' must carry an integer spec_version")
    return spec


def run_finney_demo(fixture: Mapping[str, Any] | None = None) -> dict:
    """Run the full upgrade impact pipeline over ``fixture`` (default: the 505 -> 508 fixture).

    Returns a dict with the spec range, ``changes`` (diffed metadata changes),
    ``report`` (parsed JSON migration report), ``markdown`` (rendered report),
    ``risk`` (risk score), ``rollout`` (rolling-upgrade plan) and ``digest``
    (SHA-256 of the canonical result, for reproducibility checks).

    Raises:
        ValueError: if the fixture is malformed, its spec range does not move forward,
            or a pinned snapshot digest does not match.
    """
    if fixture is None:
        fixture = build_finney_505_to_508_fixture()
    if not isinstance(fixture, Mapping):
        raise ValueError("fixture must be a mapping")
    missing = [key for key in _REQUIRED_KEYS if key not in fixture]
    if missing:
        raise ValueError(f"fixture missing required keys: {', '.join(missing)}")

    before, after = fixture["before"], fixture["after"]
    before_spec = _spec_version(before, "before")
    after_spec = _spec_version(after, "after")
    if after_spec <= before_spec:
        raise ValueError(f"target spec {after_spec} must be newer than source spec {before_spec}")
    for spec, snapshot in ((before_spec, before), (after_spec, after)):
        expected = (fixture.get("snapshot_sha256") or {}).get(str(spec))
        if expected is not None and snapshot_sha256(snapshot) != expected:
            raise ValueError(f"snapshot for spec {spec} does not match its pinned SHA-256 digest")

    rollout = fixture["rollout"]
    if not isinstance(rollout, Mapping):
        raise ValueError("fixture 'rollout' must be a mapping")
    upgrade_event = fixture["upgrade_event"]
    if not isinstance(upgrade_event, Mapping):
        raise ValueError("fixture 'upgrade_event' must be a mapping")

    changes = diff_runtime_metadata(before, after)
    breaking_calls = sum(1 for change in changes if change.kind == "call_removed")
    storage_migrations = sum(1 for change in changes if change.kind in _STORAGE_MIGRATION_KINDS)
    risk = score_upgrade_risk({
        **upgrade_event,
        "breaking_calls_count": breaking_calls,
        "storage_migrations": storage_migrations,
    })
    plan = simulate_rolling_upgrade(
        fixture["nodes"],
        max_unavailable=rollout.get("max_unavailable", 1),
        step_duration_s=rollout.get("step_duration_s", 60),
    )

    result = {
        "network": fixture.get("network", "finney"),
        "before_spec": before_spec,
        "after_spec": after_spec,
        "changes": [
            {"kind": c.kind, "pallet": c.pallet, "item": c.item, "severity": c.severity, "detail": c.detail}
            for c in changes
        ],
        "report": json.loads(render_json(changes, before_spec, after_spec)),
        "markdown": render_markdown(changes, before_spec, after_spec),
        "risk": risk,
        "rollout": plan,
    }
    result["digest"] = snapshot_sha256(result)
    return result
