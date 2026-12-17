"""Command-line interface for runtime compatibility scans and upgrade impact reports."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .diff import diff_runtime_metadata
from .finney_fixtures import get_builtin_snapshot, verify_builtin_integrity
from .migration_checklist import build_migration_checklist, render_checklist_markdown
from .normalize import normalize_substrate_metadata, snapshot_sha256
from .report import _cell, has_breaking_changes, render_json, render_markdown
from .sarif_export import export_sarif
from .sdk_scan import SdkFinding, scan_python_tree

EXIT_OK = 0
EXIT_INPUT_ERROR = 1
EXIT_BREAKING = 2

RENDERERS = {"markdown": render_markdown, "json": render_json}

class SnapshotError(Exception):
    pass

def _load_snapshot(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except OSError as exc:
        raise SnapshotError(f"cannot read {path}: {exc.strerror}") from exc
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(snapshot, dict):
        raise SnapshotError(f"invalid snapshot in {path}: expected a JSON object")
    return snapshot

def _scan_report(findings: Sequence[SdkFinding]) -> dict[str, Any]:
    breaking = sum(1 for finding in findings if finding.severity == "breaking")
    return {
        "breaking": breaking > 0,
        "summary": {"breaking": breaking, "warning": len(findings) - breaking},
        "findings": [asdict(finding) for finding in findings],
    }

def render_scan_json(findings: Sequence[SdkFinding]) -> str:
    """Render SDK scan findings as stable, key-sorted JSON."""
    return json.dumps(_scan_report(findings), indent=2, sort_keys=True) + "\n"

def render_scan_markdown(findings: Sequence[SdkFinding]) -> str:
    """Render SDK scan findings as Markdown."""
    summary = _scan_report(findings)["summary"]
    lines = [
        "# Bittensor SDK compatibility scan",
        "",
        f"- Breaking findings: {summary['breaking']}",
        f"- Warning findings: {summary['warning']}",
        "",
        "## Findings",
        "",
    ]
    if findings:
        lines.append("| Severity | Rule | File | Line | Message | Migration hint |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for finding in findings:
            cells = [
                finding.severity,
                finding.rule_id,
                finding.relpath,
                finding.line,
                finding.message,
                finding.migration_hint,
            ]
            lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    else:
        lines.append("No legacy SDK usage detected.")
    return "\n".join(lines) + "\n"

SCAN_RENDERERS = {"markdown": render_scan_markdown, "json": render_scan_json}

def _run_diff(args: argparse.Namespace) -> int:
    try:
        before = _load_snapshot(args.before)
        after = _load_snapshot(args.after)
    except SnapshotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    changes = diff_runtime_metadata(before, after)
    render = RENDERERS[args.format]
    sys.stdout.write(render(changes, before.get("spec_version"), after.get("spec_version")))
    return EXIT_BREAKING if has_breaking_changes(changes) else EXIT_OK

def _run_normalize(args: argparse.Namespace) -> int:
    try:
        raw = _load_snapshot(args.input)
        snapshot = normalize_substrate_metadata(raw, spec_version=args.spec_version)
    except (SnapshotError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    output: dict[str, Any] = snapshot
    if args.with_digest:
        output = {"sha256": snapshot_sha256(snapshot), "snapshot": snapshot}
    sys.stdout.write(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return EXIT_OK

def _run_scan(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return EXIT_INPUT_ERROR
    findings = scan_python_tree(root)
    sys.stdout.write(SCAN_RENDERERS[args.format](findings))
    breaking = any(finding.severity == "breaking" for finding in findings)
    return EXIT_BREAKING if breaking else EXIT_OK

def _run_impact(args: argparse.Namespace) -> int:
    """Compare built-in snapshots and optionally include local SDK findings."""
    try:
        before = get_builtin_snapshot(args.from_spec)
        after = get_builtin_snapshot(args.to_spec)
        findings: list[SdkFinding] = []
        if args.root is not None:
            root = Path(args.root)
            if not root.is_dir():
                raise ValueError(f"{root} is not a directory")
            findings = scan_python_tree(root)
        changes = diff_runtime_metadata(before, after)
        checklist = build_migration_checklist(
            args.from_spec, args.to_spec, changes, findings
        )
        if args.format == "sarif":
            output = json.dumps(
                export_sarif([*changes, *findings], tool_version="0.4.0"),
                indent=2,
                sort_keys=True,
            ) + "\n"
        elif args.format == "json":
            output = json.dumps(checklist, indent=2, sort_keys=True) + "\n"
        else:
            output = render_checklist_markdown(checklist)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    sys.stdout.write(output)
    return EXIT_BREAKING if checklist["breaking"] else EXIT_OK

def _run_specs(args: argparse.Namespace) -> int:
    """Print available built-in specs and their verified SHA-256 digests."""
    try:
        digests = verify_builtin_integrity()
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    sys.stdout.write("".join(
        f"{spec_version} {digests[spec_version]}\n"
        for spec_version in sorted(digests)
    ))
    return EXIT_OK

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subnet-upgrade-radar",
        description="Finney runtime metadata compatibility radar.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    diff_parser = subcommands.add_parser("diff", help="diff two runtime metadata snapshots")
    diff_parser.add_argument("--before", required=True, help="path to the current runtime snapshot (JSON)")
    diff_parser.add_argument("--after", required=True, help="path to the target runtime snapshot (JSON)")
    diff_parser.add_argument("--format", choices=sorted(RENDERERS), default="markdown")
    diff_parser.set_defaults(handler=_run_diff)

    normalize_parser = subcommands.add_parser(
        "normalize", help="normalize raw Substrate V14/V15 metadata into a snapshot"
    )
    normalize_parser.add_argument("--input", required=True, help="path to raw runtime metadata (JSON)")
    normalize_parser.add_argument("--spec-version", type=int, help="override the snapshot spec_version")
    normalize_parser.add_argument(
        "--with-digest", action="store_true", help="wrap the snapshot with its SHA-256 digest"
    )
    normalize_parser.set_defaults(handler=_run_normalize)

    scan_parser = subcommands.add_parser("scan", help="scan Python sources for legacy SDK usage")
    scan_parser.add_argument("--root", required=True, help="directory to scan")
    scan_parser.add_argument("--format", choices=sorted(SCAN_RENDERERS), default="markdown")
    scan_parser.set_defaults(handler=_run_scan)

    impact_parser = subcommands.add_parser(
        "impact", help="report upgrade impact using built-in Finney snapshots"
    )
    impact_parser.add_argument("--from-spec", required=True, type=int, help="current runtime spec version")
    impact_parser.add_argument("--to-spec", required=True, type=int, help="target runtime spec version")
    impact_parser.add_argument("--root", help="optional Python source directory to scan")
    impact_parser.add_argument(
        "--format", choices=("markdown", "json", "sarif"), default="markdown"
    )
    impact_parser.set_defaults(handler=_run_impact)

    specs_parser = subcommands.add_parser(
        "specs", help="list built-in Finney spec versions and verified SHA-256 digests"
    )
    specs_parser.set_defaults(handler=_run_specs)
    return parser

def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)

if __name__ == "__main__":
    sys.exit(main())
