"""Role-grouped Finney upgrade checklists: pre-upgrade, cutover, and post-upgrade verification."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from .diff import MetadataChange
from .report import applicable_rules
from .sdk_scan import SdkFinding

ROLES: tuple[str, ...] = ("subnet_owner", "validator", "miner")
PHASES: tuple[str, ...] = ("pre_upgrade", "cutover", "post_upgrade")

_ROLE_TITLES = {"subnet_owner": "Subnet owner", "validator": "Validator", "miner": "Miner"}
_PHASE_TITLES = {
    "pre_upgrade": "Pre-upgrade",
    "cutover": "Cutover",
    "post_upgrade": "Post-upgrade verification",
}

# Finney migration rule_id -> roles that must act on its guidance.
_RULE_ROLES: dict[str, tuple[str, ...]] = {
    "FINNEY-506-EMISSION-WEIGHTS-U64": ("subnet_owner", "validator"),
    "FINNEY-507-EMISSION-WEIGHTS-V2-CALL": ("subnet_owner",),
    "FINNEY-508-MINER-VALIDATOR-FLOORS": ROLES,
}

# SDK scan rule_id -> roles whose code typically contains the pattern; unknown rules go to all.
_SDK_RULE_ROLES: dict[str, tuple[str, ...]] = {
    "SDK001": ("subnet_owner",),
    "SDK002": ("subnet_owner",),
    "SDK003": ("subnet_owner", "validator"),
    "SDK004": ("validator",),
}

# Metadata change kind -> (roles affected, pre-upgrade action, post-upgrade check).
_CHANGE_STEPS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "pallet_removed": (
        ROLES,
        "Remove every extrinsic and storage query that targets pallet {target}.",
        "Confirm no component still references pallet {target}.",
    ),
    "call_removed": (
        ("subnet_owner", "validator"),
        "Replace submissions of extrinsic {target} with its supported successor.",
        "Confirm no transactions to {target} are attempted or rejected.",
    ),
    "storage_removed": (
        ROLES,
        "Stop querying storage {target} and switch to its replacement.",
        "Confirm reads that previously used storage {target} return expected data.",
    ),
    "storage_type_changed": (
        ROLES,
        "Update decoders and encoders for storage {target} to its new type.",
        "Decode storage {target} from the live chain and verify the values are sane.",
    ),
}
_UNKNOWN_CHANGE_STEPS = (
    ROLES,
    "Review the {kind} change to {target} and plan a migration.",
    "Verify behaviour affected by the {kind} change to {target}.",
)


def _text(value: Any) -> str:
    """Collapse whitespace (including newlines) so values cannot break the Markdown layout."""
    return " ".join(str(value).split())


def _spec(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None, got {type(value).__name__}")
    return value


def _entries(values: Any, name: str) -> list[Any]:
    if values is None:
        return []
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a sequence, got {type(values).__name__}")
    return list(values)


def _fields(raw: Any, cls: type, names: tuple[str, ...], context: str) -> dict[str, Any]:
    if isinstance(raw, cls):
        return {name: getattr(raw, name) for name in names}
    if isinstance(raw, Mapping):
        return {name: raw.get(name) for name in names}
    raise ValueError(f"{context} must be a {cls.__name__} or mapping, got {type(raw).__name__}")


def _require_str(fields: dict[str, Any], names: tuple[str, ...], context: str) -> None:
    for name in names:
        if not isinstance(fields[name], str) or not fields[name].strip():
            raise ValueError(f"{context} must have a non-empty string {name}")


def _coerce_change(raw: Any, index: int) -> dict[str, Any]:
    context = f"changes[{index}]"
    fields = _fields(raw, MetadataChange, ("kind", "pallet", "item", "severity"), context)
    _require_str(fields, ("kind", "pallet", "severity"), context)
    if fields["item"] is not None and not isinstance(fields["item"], str):
        raise ValueError(f"{context} item must be a string or None")
    return {name: _text(value) if value is not None else None for name, value in fields.items()}


def _coerce_finding(raw: Any, index: int) -> dict[str, Any]:
    context = f"sdk_findings[{index}]"
    names = ("rule_id", "severity", "relpath", "line", "migration_hint")
    fields = _fields(raw, SdkFinding, names, context)
    _require_str(fields, ("rule_id", "severity", "relpath"), context)
    line = fields["line"]
    if isinstance(line, bool) or not isinstance(line, int) or line < 0:
        raise ValueError(f"{context} line must be a non-negative integer")
    hint = fields["migration_hint"]
    return {
        "rule_id": _text(fields["rule_id"]),
        "severity": _text(fields["severity"]),
        "relpath": _text(fields["relpath"]),
        "line": line,
        "migration_hint": _text(hint) if isinstance(hint, str) and hint.strip()
        else "Apply the documented SDK migration.",
    }


class _Steps:
    """Ordered (role, phase) -> action -> refs accumulator that merges duplicate actions."""

    def __init__(self) -> None:
        self._steps: dict[str, dict[str, dict[str, set[str]]]] = {
            role: {phase: {} for phase in PHASES} for role in ROLES
        }

    def add(self, roles: Iterable[str], phase: str, action: str, ref: str) -> None:
        for role in roles:
            self._steps[role][phase].setdefault(action, set()).add(ref)

    def as_dict(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        return {
            role: {
                phase: [
                    {"action": action, "refs": sorted(refs)}
                    for action, refs in self._steps[role][phase].items()
                ]
                for phase in PHASES
            }
            for role in ROLES
        }


def _add_baseline(steps: _Steps, before: str, after: str) -> None:
    ref = "baseline"
    steps.add(("subnet_owner",), "pre_upgrade",
              f"Announce the spec {before} -> {after} upgrade window to validators and miners.", ref)
    steps.add(("validator",), "pre_upgrade",
              f"Stage an upgraded validator build and test it against spec {after} metadata.", ref)
    steps.add(("miner",), "pre_upgrade",
              "Stage an upgraded miner build and confirm it still serves the validator protocol.", ref)
    steps.add(ROLES, "cutover",
              f"Wait until the chain reports spec_version {after} before switching builds.", ref)
    steps.add(("subnet_owner",), "cutover",
              "Hold hyperparameter and emission weight extrinsics until the upgrade is finalized.", ref)
    steps.add(("validator",), "cutover",
              "Pause weight setting during the runtime switch, then deploy the upgraded validator.", ref)
    steps.add(("miner",), "cutover",
              "Restart miners on the upgraded build and confirm their registration is unchanged.", ref)
    steps.add(ROLES, "post_upgrade", f"Confirm the connected node reports spec_version {after}.", ref)
    steps.add(("subnet_owner",), "post_upgrade",
              "Re-run the metadata diff against the live runtime and confirm no unexpected changes.", ref)
    steps.add(("validator",), "post_upgrade",
              "Confirm the first post-upgrade set_weights extrinsic is accepted.", ref)
    steps.add(("miner",), "post_upgrade",
              "Confirm validators are querying the miner and incentive is still received.", ref)


def build_migration_checklist(
    before_spec: int | None,
    after_spec: int | None,
    changes: Iterable[MetadataChange | Mapping[str, Any]] | None,
    sdk_findings: Iterable[SdkFinding | Mapping[str, Any]] | None = (),
) -> dict[str, Any]:
    """Build a deterministic upgrade checklist grouped by role and phase.

    ``changes`` are ``MetadataChange`` objects (or mappings with the same keys) from
    ``diff_runtime_metadata``; ``sdk_findings`` are ``SdkFinding`` objects (or mappings) from
    ``scan_python_tree``. The result maps each role in ``ROLES`` to each phase in ``PHASES`` to a
    list of ``{"action": str, "refs": [str]}`` steps; ordering does not depend on input order.

    Raises ``ValueError`` for malformed spec versions, changes, or findings. Error messages name
    only the offending position and type, never the input values.
    """
    before = _spec(before_spec, "before_spec")
    after = _spec(after_spec, "after_spec")
    parsed_changes = sorted(
        (_coerce_change(raw, i) for i, raw in enumerate(_entries(changes, "changes"))),
        key=lambda c: (c["pallet"], c["item"] or "", c["kind"], c["severity"]),
    )
    parsed_findings = sorted(
        (_coerce_finding(raw, i) for i, raw in enumerate(_entries(sdk_findings, "sdk_findings"))),
        key=lambda f: (f["relpath"], f["line"], f["rule_id"], f["severity"], f["migration_hint"]),
    )
    rules = applicable_rules(before, after)

    steps = _Steps()
    _add_baseline(steps, "unknown" if before is None else str(before),
                  "unknown" if after is None else str(after))

    for change in parsed_changes:
        target = f"{change['pallet']}.{change['item']}" if change["item"] else change["pallet"]
        roles, pre, post = _CHANGE_STEPS.get(change["kind"], _UNKNOWN_CHANGE_STEPS)
        ref = f"change:{change['kind']}:{target}"
        steps.add(roles, "pre_upgrade", pre.format(target=target, kind=change["kind"]), ref)
        steps.add(roles, "post_upgrade", post.format(target=target, kind=change["kind"]), ref)

    for rule in rules:
        roles = _RULE_ROLES.get(rule.rule_id, ROLES)
        ref = f"rule:{rule.rule_id}"
        steps.add(roles, "pre_upgrade", f"Apply {rule.rule_id}: {rule.guidance}", ref)
        steps.add(roles, "post_upgrade", f"Verify {rule.rule_id} holds on the live runtime.", ref)

    for finding in parsed_findings:
        roles = _SDK_RULE_ROLES.get(finding["rule_id"], ROLES)
        location = f"{finding['relpath']}:{finding['line']}"
        ref = f"sdk:{finding['rule_id']}:{location}"
        steps.add(roles, "pre_upgrade",
                  f"Fix {finding['rule_id']} at {location}: {finding['migration_hint']}", ref)
        steps.add(roles, "post_upgrade",
                  f"Re-run the SDK scan and confirm no {finding['rule_id']} findings remain.", ref)

    breaking_changes = sum(1 for change in parsed_changes if change["severity"] == "breaking")
    breaking_findings = sum(1 for finding in parsed_findings if finding["severity"] == "breaking")
    roles_dict = steps.as_dict()
    return {
        "before_spec": before,
        "after_spec": after,
        "breaking": breaking_changes + breaking_findings > 0,
        "summary": {
            "changes": len(parsed_changes),
            "breaking_changes": breaking_changes,
            "sdk_findings": len(parsed_findings),
            "breaking_sdk_findings": breaking_findings,
            "rules": [rule.rule_id for rule in rules],
            "steps": sum(len(items) for phases in roles_dict.values() for items in phases.values()),
        },
        "roles": roles_dict,
    }


def _render_steps(steps: Any) -> list[str]:
    lines = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, Mapping) or not isinstance(step.get("action"), str):
            continue
        refs = step.get("refs")
        refs = [_text(ref) for ref in refs if isinstance(ref, str)] if isinstance(refs, list) else []
        suffix = f" ({', '.join(refs)})" if refs else ""
        lines.append(f"- [ ] {_text(step['action'])}{suffix}")
    return lines or ["- No steps."]


def render_checklist_markdown(checklist: Mapping[str, Any]) -> str:
    """Render a ``build_migration_checklist`` result as a Markdown task list.

    Missing or malformed sections render as "No steps." rather than failing; a non-mapping
    ``checklist`` raises ``ValueError``.
    """
    if not isinstance(checklist, Mapping):
        raise ValueError(f"checklist must be a mapping, got {type(checklist).__name__}")
    before = checklist.get("before_spec")
    after = checklist.get("after_spec")
    summary = checklist.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}
    rules = summary.get("rules")
    rules = [_text(rule) for rule in rules if isinstance(rule, str)] if isinstance(rules, list) else []
    lines = [
        "# Upgrade migration checklist: spec "
        f"{'unknown' if before is None else _text(before)} -> {'unknown' if after is None else _text(after)}",
        "",
        f"- Breaking: {'yes' if checklist.get('breaking') is True else 'no'}",
        f"- Metadata changes: {_text(summary.get('changes', 0))} "
        f"({_text(summary.get('breaking_changes', 0))} breaking)",
        f"- SDK findings: {_text(summary.get('sdk_findings', 0))}",
        f"- Finney rules: {', '.join(rules) if rules else 'none'}",
    ]
    roles = checklist.get("roles")
    roles = roles if isinstance(roles, Mapping) else {}
    for role in ROLES:
        phases = roles.get(role)
        phases = phases if isinstance(phases, Mapping) else {}
        lines += ["", f"## {_ROLE_TITLES[role]}"]
        for phase in PHASES:
            lines += ["", f"### {_PHASE_TITLES[phase]}", ""]
            lines += _render_steps(phases.get(phase))
    return "\n".join(lines) + "\n"
