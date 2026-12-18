"""Deterministic Markdown operator runbooks for rolling node upgrades (stdlib only).

``release_info`` is a mapping describing the release being rolled out:

* ``version`` (required): non-empty target client version string.
* ``network`` (optional, default ``finney``): network name.
* ``spec_version`` (optional): non-negative integer runtime spec version.
* ``previous_version`` (optional): known-good version to roll back to.
* ``breaking`` (optional, default ``False``): whether the release is breaking.

``fleet_nodes`` is an iterable of mappings, one per node:

* ``id`` (required): unique, non-empty node identifier.
* ``role`` (optional, default ``node``): e.g. ``validator`` or ``miner``.
* ``current_version`` (optional): version the node currently runs.
* ``canary`` (optional, default ``False``): upgrade this node first.

:func:`render_upgrade_runbook` returns a Markdown document with pre-flight,
rolling-upgrade, verification and rollback checklists. Node order depends
only on the input values (canaries first, then by id), never on input order.
Error messages name the offending field but never echo its value.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

__all__ = ["render_upgrade_runbook"]

DEFAULT_NETWORK = "finney"
DEFAULT_ROLE = "node"


def _text(value: str) -> str:
    """Collapse whitespace (including newlines) so values cannot break the Markdown layout."""
    return " ".join(value.split())


def _optional_str(fields: Mapping[str, Any], name: str, context: str) -> str | None:
    value = fields.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{context} {name} must be a string or None, got {type(value).__name__}")
    return _text(value) or None


def _optional_bool(fields: Mapping[str, Any], name: str, context: str) -> bool:
    value = fields.get(name, False)
    if not isinstance(value, bool):
        raise ValueError(f"{context} {name} must be a bool, got {type(value).__name__}")
    return value


def _parse_release(release_info: Any) -> dict[str, Any]:
    context = "release_info"
    if not isinstance(release_info, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(release_info).__name__}")
    version = _optional_str(release_info, "version", context)
    if version is None:
        raise ValueError(f"{context} must have a non-empty string version")
    spec = release_info.get("spec_version")
    if spec is not None and (isinstance(spec, bool) or not isinstance(spec, int) or spec < 0):
        raise ValueError(f"{context} spec_version must be a non-negative integer or None")
    return {
        "version": version,
        "network": _optional_str(release_info, "network", context) or DEFAULT_NETWORK,
        "spec_version": spec,
        "previous_version": _optional_str(release_info, "previous_version", context),
        "breaking": _optional_bool(release_info, "breaking", context),
    }


def _parse_nodes(fleet_nodes: Any) -> list[dict[str, Any]]:
    if isinstance(fleet_nodes, (str, bytes, Mapping)) or not isinstance(fleet_nodes, Iterable):
        raise ValueError(f"fleet_nodes must be a sequence, got {type(fleet_nodes).__name__}")
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(fleet_nodes):
        context = f"fleet_nodes[{index}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{context} must be a mapping, got {type(raw).__name__}")
        node_id = _optional_str(raw, "id", context)
        if node_id is None:
            raise ValueError(f"{context} must have a non-empty string id")
        if node_id in seen:
            raise ValueError(f"{context} has a duplicate id")
        seen.add(node_id)
        nodes.append({
            "id": node_id,
            "role": _optional_str(raw, "role", context) or DEFAULT_ROLE,
            "current_version": _optional_str(raw, "current_version", context),
            "canary": _optional_bool(raw, "canary", context),
        })
    return sorted(nodes, key=lambda node: (not node["canary"], node["id"]))


def _label(node: Mapping[str, Any]) -> str:
    tags = [node["role"]] + (["canary"] if node["canary"] else [])
    return f"`{node['id']}` ({', '.join(tags)})"


def _preflight(release: Mapping[str, Any], pending: list[dict[str, Any]]) -> list[str]:
    version = release["version"]
    steps = [
        f"Announce the {release['network']} upgrade window to {version} to affected operators.",
        f"Stage the {version} binary on every node and verify its checksum.",
        "Snapshot node configuration and chain data so a rollback can restore them.",
        "Confirm monitoring and alerting are healthy before touching any node.",
    ]
    if release["previous_version"] is None:
        steps.append("Record the last known-good version; none was provided for rollback.")
    else:
        steps.append(f"Keep the {release['previous_version']} binary available for rollback.")
    if release["breaking"]:
        steps.append("Review the breaking changes and confirm dependent services are compatible.")
    unknown = [node["id"] for node in pending if node["current_version"] is None]
    if unknown:
        steps.append(f"Record the current version of: {', '.join(unknown)}.")
    return steps


def _upgrade_block(step: int, node: Mapping[str, Any], version: str) -> list[str]:
    current = node["current_version"] or "unknown"
    lines = [
        f"### Step {step}: {_label(node)}",
        "",
        f"- [ ] Drain `{node['id']}` from serving traffic.",
        f"- [ ] Stop the node, install {version} (from {current}) and restart it.",
        f"- [ ] Confirm `{node['id']}` is synced and healthy before continuing.",
    ]
    if node["canary"]:
        lines.append(f"- [ ] Soak canary `{node['id']}` and review metrics before proceeding.")
    return lines


def _verification(release: Mapping[str, Any], pending: list[dict[str, Any]]) -> list[str]:
    steps = [f"Confirm `{node['id']}` reports version {release['version']}." for node in pending]
    if release["spec_version"] is not None:
        steps.append(f"Confirm the chain reports spec_version {release['spec_version']}.")
    steps += [
        "Confirm every node is peering and keeping up with the chain head.",
        "Confirm error rates and alerts are back to their pre-upgrade baseline.",
    ]
    return steps


def _rollback(release: Mapping[str, Any], pending: list[dict[str, Any]]) -> list[str]:
    target = release["previous_version"] or "the last known-good version"
    steps = ["Halt the rolling upgrade; do not upgrade any further nodes."]
    steps += [
        f"Reinstall {target} on `{node['id']}`, restore its snapshot if needed, and restart it."
        for node in reversed(pending)
    ]
    steps += [
        f"Confirm every rolled-back node reports {target} and is synced.",
        "Record the failure and notify operators that the upgrade was rolled back.",
    ]
    return steps


def _checklist(steps: list[str]) -> list[str]:
    return [f"- [ ] {step}" for step in steps]


def render_upgrade_runbook(
    release_info: Mapping[str, Any],
    fleet_nodes: Iterable[Mapping[str, Any]],
) -> str:
    """Render a deterministic Markdown upgrade runbook for ``fleet_nodes``.

    Nodes whose ``current_version`` already equals the release version are
    listed as skipped and excluded from the upgrade, verification and rollback
    steps. Rollback undoes upgrades in reverse order.

    Raises ``ValueError`` for malformed ``release_info`` or ``fleet_nodes``.
    """
    release = _parse_release(release_info)
    nodes = _parse_nodes(fleet_nodes)
    version = release["version"]
    pending = [node for node in nodes if node["current_version"] != version]
    skipped = [node for node in nodes if node["current_version"] == version]
    spec = release["spec_version"]

    lines = [
        f"# Upgrade runbook: {release['network']} {version}",
        "",
        f"- Target version: {version}",
        f"- Target spec_version: {'unknown' if spec is None else spec}",
        f"- Rollback version: {release['previous_version'] or 'unknown'}",
        f"- Breaking release: {'yes' if release['breaking'] else 'no'}",
        f"- Fleet: {len(nodes)} nodes ({len(pending)} to upgrade, {len(skipped)} already on target)",
        "",
        "## Pre-flight",
        "",
        *_checklist(_preflight(release, pending)),
        "",
        "## Rolling upgrade",
        "",
    ]
    if pending:
        for step, node in enumerate(pending, start=1):
            lines += _upgrade_block(step, node, version) + [""]
    else:
        lines += ["- No nodes require an upgrade.", ""]
    if skipped:
        lines += [f"- Skipped (already on {version}): {', '.join(_label(n) for n in skipped)}", ""]
    lines += ["## Verification", "", *_checklist(_verification(release, pending))]
    lines += ["", "## Rollback", ""]
    lines += _checklist(_rollback(release, pending)) if pending else ["- Nothing to roll back."]
    return "\n".join(lines) + "\n"
