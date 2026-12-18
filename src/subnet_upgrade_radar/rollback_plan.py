"""Rollback planning for subnet node upgrades (pure stdlib).

Assesses whether moving a subnet node from ``current_release`` to
``target_release`` is cleanly reversible, or whether storage migrations make
it irreversible, and emits deterministic rollback commands and verification
gates.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["generate_rollback_checklist", "render_rollback_markdown"]

_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def _normalize_release(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    text = value.strip()
    match = _VERSION_RE.match(text)
    if not match:
        raise ValueError(f"{label} must look like 'X.Y.Z' or 'vX.Y.Z', got {value!r}")
    return "v" + ".".join(str(int(part)) for part in match.groups())


def _normalize_migrations(storage_migrations: Iterable[Any]) -> list[dict[str, Any]]:
    """Normalise migrations into dicts with name/reversible/description.

    Each entry is either a string (the migration name, irreversible by
    default) or a mapping with ``name`` and optional ``reversible`` (default
    False) and ``description`` keys. Storage migrations are treated as
    irreversible unless explicitly marked reversible.
    """
    if storage_migrations is None:
        return []
    if isinstance(storage_migrations, (str, bytes, Mapping)):
        raise TypeError("storage_migrations must be an iterable of migrations")
    result: list[dict[str, Any]] = []
    for entry in storage_migrations:
        if isinstance(entry, str):
            name, reversible, description = entry.strip(), False, ""
        elif isinstance(entry, Mapping):
            if "name" not in entry:
                raise ValueError("storage migration mapping requires a 'name' key")
            name = str(entry["name"]).strip()
            reversible = bool(entry.get("reversible", False))
            description = str(entry.get("description", "") or "")
        else:
            raise TypeError(
                f"storage migration must be str or mapping, got {type(entry).__name__}"
            )
        if not name:
            raise ValueError("storage migration name must be non-empty")
        result.append(
            {"name": name, "reversible": reversible, "description": description}
        )
    result.sort(key=lambda m: (m["name"], m["reversible"], m["description"]))
    return result


def generate_rollback_checklist(
    current_release: str,
    target_release: str,
    *,
    storage_migrations: Iterable[Any] = (),
) -> dict:
    """Build a deterministic rollback plan for a subnet node upgrade.

    Returns a dict with keys: ``current_release``, ``target_release``,
    ``reversible`` (bool), ``verdict`` (``"reversible"``/``"irreversible"``),
    ``storage_migrations``, ``irreversible_reasons``, ``rollback_commands``,
    ``verification_gates`` and ``warnings``.
    """
    current = _normalize_release(current_release, "current_release")
    target = _normalize_release(target_release, "target_release")
    migrations = _normalize_migrations(storage_migrations)

    irreversible = [m for m in migrations if not m["reversible"]]
    reasons = [
        f"storage migration '{m['name']}' cannot be reversed"
        + (f": {m['description']}" if m["description"] else "")
        for m in irreversible
    ]
    reversible = not irreversible

    warnings: list[str] = []
    if current == target:
        warnings.append("current and target release are identical; nothing to roll back")

    snapshot_dir = "/var/lib/subnet-node/backup-{}-to-{}".format(
        current.lstrip("v"), target.lstrip("v")
    )
    commands = [
        "systemctl stop subnet-node",
        f"cp -a /var/lib/subnet-node/data {snapshot_dir}",
        f"subnet-node-ctl install --release {current}",
        f"cp -a {snapshot_dir}/config /etc/subnet-node/config",
        "systemctl start subnet-node",
        "subnet-node-ctl status --json",
    ]
    if not reversible:
        commands[1] = (
            f"cp -a /var/lib/subnet-node/data {snapshot_dir}"
            "  # MUST succeed: restore point is the only recovery path"
        )
        commands.append(
            "# WARNING: storage migrations applied; restoring the snapshot is required"
            " because the previous binary cannot read migrated storage"
        )

    gates = [
        f"node reports release {current} after rollback",
        "node process is running and RPC endpoint responds",
        "chain head is advancing (no stalled sync)",
        "axon serves on configured port and registration is intact",
    ]
    if not reversible:
        gates.insert(0, f"snapshot {snapshot_dir} exists and checksum verified before stop")

    return {
        "current_release": current,
        "target_release": target,
        "reversible": reversible,
        "verdict": "reversible" if reversible else "irreversible",
        "storage_migrations": migrations,
        "irreversible_reasons": reasons,
        "rollback_commands": commands,
        "verification_gates": gates,
        "warnings": warnings,
    }


def render_rollback_markdown(plan: Mapping[str, Any]) -> str:
    """Render a rollback plan dict as deterministic Markdown."""
    lines = [
        "# Subnet node rollback plan",
        "",
        f"- Current release: {plan['current_release']}",
        f"- Target release: {plan['target_release']}",
        f"- Verdict: **{plan['verdict']}**",
        "",
        "## Storage migrations",
        "",
    ]
    migrations = plan.get("storage_migrations") or []
    if migrations:
        for m in migrations:
            status = "reversible" if m["reversible"] else "irreversible"
            desc = f" - {m['description']}" if m.get("description") else ""
            lines.append(f"- {m['name']} ({status}){desc}")
    else:
        lines.append("- none")
    lines.append("")

    if plan.get("irreversible_reasons"):
        lines.append("## Irreversibility reasons")
        lines.append("")
        lines.extend(f"- {r}" for r in plan["irreversible_reasons"])
        lines.append("")

    if plan.get("warnings"):
        lines.append("## Warnings")
        lines.append("")
        lines.extend(f"- {w}" for w in plan["warnings"])
        lines.append("")

    lines.append("## Rollback commands")
    lines.append("")
    lines.append("```sh")
    lines.extend(plan["rollback_commands"])
    lines.append("```")
    lines.append("")

    lines.append("## Verification gates")
    lines.append("")
    lines.extend(f"- [ ] {g}" for g in plan["verification_gates"])
    lines.append("")
    return "\n".join(lines)
