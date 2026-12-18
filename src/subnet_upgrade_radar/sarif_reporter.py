"""Deterministic SARIF 2.1.0 reporter for AST breaking-change findings (stdlib only).

Wraps :func:`export_sarif` for the GitHub Code Scanning upload path: it keeps
only the SDK findings produced by the AST scanner, drops non-breaking ones
unless asked otherwise, tags the run with a ``runAutomationDetails`` category
so separate uploads do not overwrite each other, and serializes the log to
byte-stable JSON text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .sarif_export import export_sarif
from .sdk_scan import SdkFinding

TOOL_VERSION = "0.4.0"
DEFAULT_CATEGORY = "subnet-upgrade-radar/ast"
BREAKING_SEVERITY = "breaking"
_CATEGORY_UNSAFE = re.compile(r"[^A-Za-z0-9._/-]+")


def _category_id(category: Any) -> str:
    """Normalize a Code Scanning category into a ``runAutomationDetails.id``.

    Unsafe characters collapse to ``-`` and surrounding slashes are trimmed; a
    single trailing ``/`` is appended as GitHub expects for category-only ids.
    Blank or non-string categories fall back to :data:`DEFAULT_CATEGORY`.
    """
    raw = category if isinstance(category, str) else ""
    slug = _CATEGORY_UNSAFE.sub("-", raw.strip()).strip("/-")
    return f"{slug or DEFAULT_CATEGORY}/"


def build_sarif_report(
    findings: Iterable[SdkFinding] | None,
    *,
    include_warnings: bool = False,
    category: str = DEFAULT_CATEGORY,
    tool_version: str = TOOL_VERSION,
) -> dict[str, Any]:
    """Build a SARIF 2.1.0 log from AST scanner findings.

    Only ``breaking`` findings are reported unless ``include_warnings`` is true,
    in which case every finding is kept. Ordering, de-duplication, severity
    mapping and field sanitizing follow :func:`export_sarif`, so the result is
    deterministic regardless of input order. ``None`` is treated as no findings.

    Raises TypeError if an item is not an :class:`SdkFinding`.
    """
    selected: list[SdkFinding] = []
    for finding in findings or ():
        if not isinstance(finding, SdkFinding):
            raise TypeError(
                f"build_sarif_report expects SdkFinding items, got {type(finding).__name__}"
            )
        if include_warnings or finding.severity == BREAKING_SEVERITY:
            selected.append(finding)

    log = export_sarif(selected, tool_version=tool_version)
    (run,) = log["runs"]
    log["runs"] = [{**run, "automationDetails": {"id": _category_id(category)}}]
    return log


def render_sarif_report(findings: Iterable[SdkFinding] | None, **options: Any) -> str:
    """Serialize :func:`build_sarif_report` output as stable, newline-terminated JSON."""
    log = build_sarif_report(findings, **options)
    return json.dumps(log, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_sarif_report(
    path: str | Path, findings: Iterable[SdkFinding] | None, **options: Any
) -> Path:
    """Write the rendered SARIF report to ``path`` as UTF-8 and return the path.

    Parent directories are created as needed; an existing file is overwritten.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_sarif_report(findings, **options), encoding="utf-8", newline="\n")
    return target
