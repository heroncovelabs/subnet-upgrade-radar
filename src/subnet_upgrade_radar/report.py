"""Deterministic Markdown/JSON migration reports with Finney upgrade guidance."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from .diff import MetadataChange

U16_MAX = 2**16 - 1
U64_MAX = 2**64 - 1


@dataclass(frozen=True)
class MigrationRule:
    rule_id: str
    from_spec: int
    to_spec: int
    pallet: str
    items: tuple[str, ...]
    guidance: str

    def applies_to(self, before_spec: int | None, after_spec: int | None) -> bool:
        """True when the upgrade range before_spec -> after_spec covers this rule's step."""
        if before_spec is None or after_spec is None:
            return False
        return before_spec <= self.from_spec and self.to_spec <= after_spec

    def matches(self, change: MetadataChange) -> bool:
        return change.pallet == self.pallet and change.item in self.items


FINNEY_MIGRATION_RULES: tuple[MigrationRule, ...] = (
    MigrationRule(
        rule_id="FINNEY-506-EMISSION-WEIGHTS-U64",
        from_spec=505,
        to_spec=506,
        pallet="SubtensorModule",
        items=("SubnetEmissionWeights",),
        guidance=(
            "SubnetEmissionWeights changed from Vec<u16> to Vec<u64>: decode entries as u64 "
            f"and normalize weights against u64::MAX ({U64_MAX}) instead of u16::MAX ({U16_MAX})."
        ),
    ),
    MigrationRule(
        rule_id="FINNEY-507-EMISSION-WEIGHTS-V2-CALL",
        from_spec=506,
        to_spec=507,
        pallet="SubtensorModule",
        items=("sudo_set_subnet_emission_weights", "sudo_set_subnet_emission_weights_v2"),
        guidance=(
            "Submit sudo_set_subnet_emission_weights_v2(netuid: u16, weights: Vec<u64>) with "
            "weights summing to u64::MAX; the legacy Vec<u16> sudo_set_subnet_emission_weights "
            "call is no longer accepted."
        ),
    ),
    MigrationRule(
        rule_id="FINNEY-508-MINER-VALIDATOR-FLOORS",
        from_spec=507,
        to_spec=508,
        pallet="SubtensorModule",
        items=("MinerEmissionFloor", "ValidatorEmissionFloor"),
        guidance=(
            "Miner and validator emission floor checks are enforced: verify every normalized "
            "u64 weight vector keeps each active miner and validator at or above its floor "
            "before submitting, or the extrinsic is rejected."
        ),
    ),
)


def has_breaking_changes(changes: Sequence[MetadataChange]) -> bool:
    return any(change.severity == "breaking" for change in changes)


def applicable_rules(before_spec: int | None, after_spec: int | None) -> list[MigrationRule]:
    return [rule for rule in FINNEY_MIGRATION_RULES if rule.applies_to(before_spec, after_spec)]


def _build_report(
    changes: Sequence[MetadataChange],
    before_spec: int | None,
    after_spec: int | None,
) -> dict[str, Any]:
    rules = applicable_rules(before_spec, after_spec)
    breaking = sum(1 for change in changes if change.severity == "breaking")
    return {
        "before_spec": before_spec,
        "after_spec": after_spec,
        "breaking": breaking > 0,
        "summary": {"breaking": breaking, "info": len(changes) - breaking},
        "changes": [
            {
                "kind": change.kind,
                "pallet": change.pallet,
                "item": change.item,
                "severity": change.severity,
                "detail": change.detail,
                "guidance": [rule.rule_id for rule in rules if rule.matches(change)],
            }
            for change in changes
        ],
        "migration_guidance": [
            {
                "rule_id": rule.rule_id,
                "from_spec": rule.from_spec,
                "to_spec": rule.to_spec,
                "guidance": rule.guidance,
            }
            for rule in rules
        ],
    }


def render_json(
    changes: Sequence[MetadataChange],
    before_spec: int | None,
    after_spec: int | None,
) -> str:
    """Render a migration report as stable, key-sorted JSON."""
    return json.dumps(_build_report(changes, before_spec, after_spec), indent=2, sort_keys=True) + "\n"


def _cell(value: Any) -> str:
    return "-" if value in (None, "", []) else str(value).replace("|", "\\|")


def render_markdown(
    changes: Sequence[MetadataChange],
    before_spec: int | None,
    after_spec: int | None,
) -> str:
    """Render a migration report as Markdown."""
    report = _build_report(changes, before_spec, after_spec)
    summary = report["summary"]
    lines = [
        f"# Finney runtime migration report: spec {_cell(before_spec)} -> {_cell(after_spec)}",
        "",
        f"- Breaking changes: {summary['breaking']}",
        f"- Info changes: {summary['info']}",
        "",
        "## Changes",
        "",
    ]
    if report["changes"]:
        lines.append("| Severity | Kind | Pallet | Item | Detail | Guidance |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for change in report["changes"]:
            cells = [
                change["severity"],
                change["kind"],
                change["pallet"],
                change["item"],
                change["detail"],
                ", ".join(change["guidance"]),
            ]
            lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    else:
        lines.append("No compatibility changes detected.")
    lines += ["", "## Migration guidance", ""]
    if report["migration_guidance"]:
        for rule in report["migration_guidance"]:
            lines.append(
                f"- **{rule['rule_id']}** ({rule['from_spec']} -> {rule['to_spec']}): {rule['guidance']}"
            )
    else:
        lines.append("No built-in Finney migration guidance for this spec range.")
    return "\n".join(lines) + "\n"
