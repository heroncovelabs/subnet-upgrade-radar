"""Command-line interface: python -m subnet_upgrade_radar.cli diff --before A --after B."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .diff import diff_runtime_metadata
from .report import has_breaking_changes, render_json, render_markdown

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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


if __name__ == "__main__":
    sys.exit(main())
