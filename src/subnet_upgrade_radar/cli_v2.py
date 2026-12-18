"""User-friendly v2 command-line interface with terminal, Markdown, HTML and JSON output.

Every subcommand builds a :class:`Report` that is rendered in the format chosen
with ``--format``. Output is deterministic: no wall clock, randomness or
third-party packages are used.

Exit codes:
  0  success, nothing needs attention
  1  invalid input (unreadable file, bad JSON, invalid values)
  2  the result needs attention (breaking changes or an irreversible rollback)
  64 command-line usage error
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .calendar_ics import _event_record, render_upgrade_ics
from .diff import diff_runtime_metadata
from .finney_fixtures import get_builtin_snapshot, list_builtin_specs
from .migration_checklist import _PHASE_TITLES, _ROLE_TITLES, PHASES, ROLES, build_migration_checklist
from .rollback_plan import generate_rollback_checklist
from .sdk_scan import SdkFinding, scan_python_tree
from .watch_matrix import build_watch_matrix

EXIT_OK = 0
EXIT_INPUT_ERROR = 1
EXIT_ATTENTION = 2
EXIT_USAGE = 64

FORMATS = ("terminal", "markdown", "html", "json")

DEMO_SUBNETS = [
    {"netuid": 1, "name": "text-prompting", "spec_version": 508, "tempo": 360,
     "current_block": 4_200_100},
    {"netuid": 3, "name": "data-universe", "spec_version": 507, "target_spec_version": 508,
     "tempo": 360, "current_block": 4_200_100, "risk_flags": ["Owner cut toggle"]},
    {"netuid": 18, "name": "cortex", "spec_version": 506, "target_spec_version": 508,
     "tempo": 99, "current_block": 4_200_100,
     "breaking_changes": [{"severity": "breaking"}, {"severity": "info"}]},
]


class InputError(Exception):
    """Raised for user input that cannot be loaded or interpreted."""


@dataclass
class Section:
    heading: str
    items: list[str]
    code: bool = False


@dataclass
class Report:
    title: str
    facts: list[tuple[str, str]]
    sections: list[Section]
    data: Any
    raw: dict[str, str] = field(default_factory=dict)


def render_terminal(report: Report) -> str:
    """Render a report as plain text for a terminal."""
    lines = [report.title, "=" * len(report.title)]
    lines += [f"  {label}: {value}" for label, value in report.facts]
    for section in report.sections:
        lines += ["", section.heading, "-" * len(section.heading)]
        prefix = "    " if section.code else "  - "
        lines += [prefix + item for item in section.items] or ["  (none)"]
    return "\n".join(lines) + "\n"


def render_markdown(report: Report) -> str:
    """Render a report as Markdown."""
    lines = [f"# {report.title}", ""]
    lines += [f"- **{label}:** {value}" for label, value in report.facts]
    for section in report.sections:
        lines += ["", f"## {section.heading}", ""]
        if section.code:
            lines += ["```sh", *section.items, "```"]
        else:
            lines += [f"- {item}" for item in section.items] or ["_None._"]
    return "\n".join(lines) + "\n"


def render_html(report: Report) -> str:
    """Render a report as a standalone, escaped HTML document."""
    esc = html.escape
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{esc(report.title)}</title>",
        "</head>",
        "<body>",
        f"<h1>{esc(report.title)}</h1>",
        "<dl>",
    ]
    for label, value in report.facts:
        lines.append(f"<dt>{esc(label)}</dt><dd>{esc(value)}</dd>")
    lines.append("</dl>")
    for section in report.sections:
        lines.append(f"<h2>{esc(section.heading)}</h2>")
        if section.code:
            lines.append("<pre><code>" + esc("\n".join(section.items)) + "</code></pre>")
        elif section.items:
            lines.append("<ul>")
            lines += [f"<li>{esc(item)}</li>" for item in section.items]
            lines.append("</ul>")
        else:
            lines.append("<p>None.</p>")
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


def render_json(report: Report) -> str:
    """Render a report's structured data as stable, key-sorted JSON."""
    return json.dumps(report.data, indent=2, sort_keys=True) + "\n"


RENDERERS = {
    "terminal": render_terminal,
    "markdown": render_markdown,
    "html": render_html,
    "json": render_json,
}


def render(report: Report, fmt: str) -> str:
    """Render ``report`` in ``fmt``, preferring a raw alternate output such as ``ics``."""
    if fmt in report.raw:
        return report.raw[fmt]
    return RENDERERS[fmt](report)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _load_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc.strerror}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON in {path}: {exc}") from exc


def _parse_timestamp(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise InputError(f"{name} must be an ISO 8601 timestamp string")
    text = value.strip()
    if text[-1:] in ("Z", "z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise InputError(f"{name} must be an ISO 8601 timestamp, got {value!r}") from None


def _format_utc(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def impact_report(from_spec: int, to_spec: int, findings: Sequence[SdkFinding] = ()) -> Report:
    """Build the upgrade impact report between two built-in Finney specs."""
    changes = diff_runtime_metadata(get_builtin_snapshot(from_spec), get_builtin_snapshot(to_spec))
    checklist = build_migration_checklist(from_spec, to_spec, changes, findings)
    summary = checklist["summary"]
    facts = [
        ("Upgrade", f"spec {from_spec} -> {to_spec}"),
        ("Breaking", _yes_no(checklist["breaking"])),
        ("Metadata changes", f"{summary['changes']} ({summary['breaking_changes']} breaking)"),
        ("SDK findings", f"{summary['sdk_findings']} ({summary['breaking_sdk_findings']} breaking)"),
        ("Finney rules", ", ".join(summary["rules"]) or "none"),
    ]
    sections = [
        Section(
            f"{_ROLE_TITLES[role]}: {_PHASE_TITLES[phase]}",
            [step["action"] for step in checklist["roles"][role][phase]],
        )
        for role in ROLES
        for phase in PHASES
    ]
    return Report(f"Upgrade impact: spec {from_spec} -> {to_spec}", facts, sections, checklist)


def watch_matrix_report(subnets: Any, block_time_s: float = 12.0) -> Report:
    """Build the subnet watch matrix report."""
    matrix = build_watch_matrix(subnets, block_time_s=block_time_s)
    summary = matrix["summary"]
    rows = []
    for row in matrix["subnets"]:
        label = f"netuid {row['netuid']}" + (f" ({row['name']})" if row["name"] else "")
        flags = ", ".join(row["risk_flags"]) or "none"
        rows.append(
            f"{label}: spec {row['spec_version']}, tempo {row['tempo']}, "
            f"next epoch at block {row['next_epoch_block']} in "
            f"{row['blocks_until_next_epoch']} blocks (~{row['eta_human']}), "
            f"risk {row['risk_level']}, flags: {flags}"
        )
    facts = [
        ("Block time", f"{matrix['block_time_s']:g} s"),
        ("Subnets monitored", str(summary["subnet_count"])),
        ("Subnets with breaking changes", str(summary["breaking_change_subnets"])),
    ]
    if summary["next_epoch_netuid"] is not None:
        facts.append(("Next epoch", f"netuid {summary['next_epoch_netuid']}"))
    return Report("Subnet watch matrix", facts, [Section("Subnets", rows)], matrix)


def calendar_report(events: Any, calendar_name: str = "Bittensor Upgrade Radar") -> Report:
    """Build an upgrade calendar report from JSON event objects with ISO 8601 timestamps."""
    if not isinstance(events, list) or not all(isinstance(ev, dict) for ev in events):
        raise InputError("events must be a JSON list of event objects")
    parsed = []
    for index, event in enumerate(events):
        if "start" not in event:
            raise InputError(f"events[{index}] is missing required field 'start'")
        item = dict(event, start=_parse_timestamp(event["start"], f"events[{index}].start"))
        if event.get("end") is not None:
            item["end"] = _parse_timestamp(event["end"], f"events[{index}].end")
        parsed.append(item)
    ics = render_upgrade_ics(parsed, calendar_name=calendar_name)
    records = sorted((_event_record(ev) for ev in parsed), key=lambda r: (r["start"], r["uid"]))
    items = []
    for rec in records:
        when = _format_utc(rec["start"])
        if rec["end"] is not None:
            when += f" -> {_format_utc(rec['end'])}"
        items.append(f"{when}: {rec['summary']}")
    data = {
        "calendar_name": calendar_name,
        "events": [
            {
                "uid": rec["uid"],
                "summary": rec["summary"],
                "start": rec["start"].isoformat(),
                "end": rec["end"].isoformat() if rec["end"] is not None else None,
                "description": rec["description"],
                "location": rec["location"],
            }
            for rec in records
        ],
        "ics": ics,
    }
    facts = [("Calendar", calendar_name), ("Events", str(len(records)))]
    return Report("Upgrade calendar", facts, [Section("Events", items)], data, raw={"ics": ics})


def rollback_report(current: str, target: str, migrations: Sequence[Any] = ()) -> Report:
    """Build a rollback plan report for a subnet node upgrade."""
    plan = generate_rollback_checklist(current, target, storage_migrations=migrations)
    migration_items = [
        f"{m['name']} ({'reversible' if m['reversible'] else 'irreversible'})"
        for m in plan["storage_migrations"]
    ]
    facts = [
        ("Current release", plan["current_release"]),
        ("Target release", plan["target_release"]),
        ("Verdict", plan["verdict"]),
    ]
    sections = [Section("Storage migrations", migration_items)]
    if plan["irreversible_reasons"]:
        sections.append(Section("Irreversibility reasons", plan["irreversible_reasons"]))
    if plan["warnings"]:
        sections.append(Section("Warnings", plan["warnings"]))
    sections += [
        Section("Rollback commands", plan["rollback_commands"], code=True),
        Section("Verification gates", plan["verification_gates"]),
    ]
    title = f"Rollback plan: {plan['target_release']} -> {plan['current_release']}"
    return Report(title, facts, sections, plan)


def demo_report() -> Report:
    """Build a self-contained tour using built-in Finney snapshots and sample subnets."""
    specs = list_builtin_specs()
    impact = impact_report(specs[0], specs[-1])
    matrix = watch_matrix_report(DEMO_SUBNETS)
    facts = [("Built-in Finney specs", ", ".join(str(spec) for spec in specs))]
    facts += [(f"Impact {label.lower()}", value) for label, value in impact.facts[1:3]]
    facts += [(f"Watch matrix: {label.lower()}", value) for label, value in matrix.facts[1:3]]
    sections = [
        Section(f"Subnet owner pre-upgrade steps {specs[0]} -> {specs[-1]}", impact.sections[0].items),
        *matrix.sections,
        Section("Try next", [
            f"subnet-upgrade-radar impact --from-spec {specs[0]} --to-spec {specs[-1]}",
            "subnet-upgrade-radar watch-matrix --input subnets.json",
            "subnet-upgrade-radar calendar-ics --input events.json > upgrades.ics",
            "subnet-upgrade-radar rollback-plan --current 1.4.0 --target 1.5.0 --migration v2",
        ]),
    ]
    data = {"specs": specs, "impact": impact.data, "watch_matrix": matrix.data}
    return Report("Subnet Upgrade Radar demo", facts, sections, data)


def _run_demo(args: argparse.Namespace) -> tuple[Report, int]:
    return demo_report(), EXIT_OK


def _run_impact(args: argparse.Namespace) -> tuple[Report, int]:
    findings: list[SdkFinding] = []
    if args.root is not None:
        root = Path(args.root)
        if not root.is_dir():
            raise InputError(f"{root} is not a directory")
        findings = scan_python_tree(root)
    report = impact_report(args.from_spec, args.to_spec, findings)
    return report, EXIT_ATTENTION if report.data["breaking"] else EXIT_OK


def _run_watch_matrix(args: argparse.Namespace) -> tuple[Report, int]:
    report = watch_matrix_report(_load_json(args.input), args.block_time)
    breaking = report.data["summary"]["breaking_change_subnets"] > 0
    return report, EXIT_ATTENTION if breaking else EXIT_OK


def _run_calendar_ics(args: argparse.Namespace) -> tuple[Report, int]:
    return calendar_report(_load_json(args.input), args.calendar_name), EXIT_OK


def _run_rollback_plan(args: argparse.Namespace) -> tuple[Report, int]:
    migrations = [
        *args.migration,
        *({"name": name, "reversible": True} for name in args.reversible_migration),
    ]
    report = rollback_report(args.current, args.target, migrations)
    return report, EXIT_OK if report.data["reversible"] else EXIT_ATTENTION


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subnet-upgrade-radar",
        description="Finney runtime upgrade radar for subnet owners, validators and miners.",
        epilog="Exit codes: 0 ok, 1 invalid input, 2 needs attention, 64 usage error.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add_command(name: str, help_text: str, handler: Any, formats: Sequence[str] = FORMATS,
                    default: str = "terminal") -> argparse.ArgumentParser:
        command = subcommands.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--format", choices=formats, default=default,
                             help=f"output format (default: {default})")
        command.set_defaults(handler=handler)
        return command

    add_command("demo", "show a quick tour using built-in Finney data", _run_demo)

    impact = add_command("impact", "report upgrade impact between built-in Finney specs", _run_impact)
    impact.add_argument("--from-spec", required=True, type=int, help="current runtime spec version")
    impact.add_argument("--to-spec", required=True, type=int, help="target runtime spec version")
    impact.add_argument("--root", help="optional Python source directory to scan for legacy SDK usage")

    watch = add_command("watch-matrix", "summarise epoch timing and risk for monitored subnets",
                        _run_watch_matrix)
    watch.add_argument("--input", required=True, help="JSON file with a list (or netuid map) of subnets")
    watch.add_argument("--block-time", type=float, default=12.0, help="seconds per block (default: 12)")

    calendar = add_command("calendar-ics", "export upgrade events as an iCalendar (.ics) feed",
                           _run_calendar_ics, formats=("ics", *FORMATS), default="ics")
    calendar.add_argument("--input", required=True,
                          help="JSON file with a list of events (ISO 8601 'start'/'end')")
    calendar.add_argument("--calendar-name", default="Bittensor Upgrade Radar", help="calendar title")

    rollback = add_command("rollback-plan", "plan a rollback of a subnet node upgrade", _run_rollback_plan)
    rollback.add_argument("--current", required=True, help="release currently running, e.g. 1.4.0")
    rollback.add_argument("--target", required=True, help="release being upgraded to, e.g. 1.5.0")
    rollback.add_argument("--migration", action="append", default=[], metavar="NAME",
                          help="irreversible storage migration applied by the target (repeatable)")
    rollback.add_argument("--reversible-migration", action="append", default=[], metavar="NAME",
                          help="reversible storage migration applied by the target (repeatable)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the v2 CLI and return a process exit code instead of raising ``SystemExit``."""
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    try:
        report, exit_code = args.handler(args)
        output = render(report, args.format)
    except (InputError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    sys.stdout.write(output)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
