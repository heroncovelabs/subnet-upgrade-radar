"""Deterministic SARIF 2.1.0 export for GitHub Code Scanning."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

from .diff import MetadataChange
from .sdk_scan import SdkFinding

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_NAME = "subnet-upgrade-radar"
METADATA_ARTIFACT_URI = "runtime-metadata"
FINGERPRINT_KEY = "subnetUpgradeRadar/v1"

SEVERITY_LEVELS: dict[str, str] = {
    "breaking": "error",
    "warning": "warning",
    "info": "note",
}
DEFAULT_LEVEL = "warning"

_METADATA_DESCRIPTIONS: dict[str, str] = {
    "pallet_removed": "Runtime pallet removed in target runtime.",
    "call_removed": "Runtime extrinsic removed in target runtime.",
    "storage_removed": "Runtime storage item removed in target runtime.",
    "storage_type_changed": "Runtime storage item type changed in target runtime.",
}
_METADATA_HELP = "Update client code to match the target runtime metadata before the upgrade."
_RULE_ID_UNSAFE = re.compile(r"[^A-Za-z0-9]+")
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _text(value: Any, default: str) -> str:
    """Return value if it is a non-blank string, else default."""
    if isinstance(value, str) and value.strip():
        return value
    return default


def _level(severity: Any) -> str:
    """Map a radar severity onto a SARIF result level."""
    return SEVERITY_LEVELS.get(severity, DEFAULT_LEVEL) if isinstance(severity, str) else DEFAULT_LEVEL


def _line(value: Any) -> int:
    """Return a valid 1-based SARIF line number."""
    if type(value) is int and value >= 1:
        return value
    return 1


def _artifact_uri(relpath: Any) -> str:
    """Normalize a path into a repo-relative POSIX URI without absolute or parent segments.

    Root/drive prefixes and ``.``/``..`` segments are stripped so every URI is
    relative and cannot escape the repository root; blank paths become ``unknown``.
    """
    raw = _text(relpath, "").replace("\\", "/")
    raw = _DRIVE_PREFIX.sub("", raw)
    parts = [part for part in raw.split("/") if part not in ("", ".", "..")]
    return "/".join(parts) or "unknown"


def _metadata_rule_id(kind: Any) -> str:
    """Build a stable ``META-*`` rule id from a metadata change kind."""
    slug = _RULE_ID_UNSAFE.sub("-", _text(kind, "unknown")).strip("-").upper()
    return f"META-{slug or 'UNKNOWN'}"


def _fingerprint(*parts: str) -> str:
    """Hash identifying fields into a stable SARIF partial fingerprint."""
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _sdk_entry(finding: SdkFinding) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the (rule descriptor, result) pair for an SDK finding."""
    rule_id = _text(finding.rule_id, "SDK-UNKNOWN")
    level = _level(finding.severity)
    message = _text(finding.message, f"Legacy SDK usage matched rule {rule_id}.")
    hint = _text(finding.migration_hint, "")
    uri = _artifact_uri(finding.relpath)
    line = _line(finding.line)
    rule = {
        "id": rule_id,
        "name": rule_id,
        "shortDescription": {"text": message},
        "fullDescription": {"text": message},
        "help": {"text": hint or message},
        "defaultConfiguration": {"level": level},
        "properties": {"tags": ["bittensor", "sdk"]},
    }
    result = {
        "ruleId": rule_id,
        "level": level,
        "message": {"text": f"{message} {hint}".strip()},
        "locations": [{
            "physicalLocation": {
                "artifactLocation": {"uri": uri},
                "region": {"startLine": line},
            },
        }],
        "partialFingerprints": {FINGERPRINT_KEY: _fingerprint(rule_id, level, uri, str(line), message)},
    }
    return rule, result


def _metadata_entry(change: MetadataChange) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the (rule descriptor, result) pair for a runtime metadata change."""
    rule_id = _metadata_rule_id(change.kind)
    level = _level(change.severity)
    pallet = _text(change.pallet, "unknown")
    item = _text(change.item, "")
    qualified = f"{pallet}.{item}" if item else pallet
    description = _METADATA_DESCRIPTIONS.get(
        _text(change.kind, ""), "Runtime metadata compatibility change."
    )
    message = _text(change.detail, f"{description} ({qualified})")
    rule = {
        "id": rule_id,
        "name": rule_id,
        "shortDescription": {"text": description},
        "fullDescription": {"text": description},
        "help": {"text": _METADATA_HELP},
        "defaultConfiguration": {"level": level},
        "properties": {"tags": ["bittensor", "runtime-metadata"]},
    }
    result = {
        "ruleId": rule_id,
        "level": level,
        "message": {"text": message},
        "locations": [{
            "physicalLocation": {
                "artifactLocation": {"uri": METADATA_ARTIFACT_URI},
                "region": {"startLine": 1},
            },
            "logicalLocations": [{"fullyQualifiedName": qualified, "kind": "member" if item else "module"}],
        }],
        "partialFingerprints": {FINGERPRINT_KEY: _fingerprint(rule_id, level, qualified, message)},
    }
    return rule, result


def _sort_keys(value: Any) -> Any:
    """Recursively rebuild dicts with lexicographically ordered keys."""
    if isinstance(value, dict):
        return {key: _sort_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sort_keys(item) for item in value]
    return value


def _result_sort_key(result: dict[str, Any]) -> tuple[str, int, str, str, str, str]:
    """Order results by location, rule, logical name, message and level."""
    location = result["locations"][0]
    physical = location["physicalLocation"]
    logical = location.get("logicalLocations", [{}])[0].get("fullyQualifiedName", "")
    return (
        physical["artifactLocation"]["uri"],
        physical["region"]["startLine"],
        result["ruleId"],
        logical,
        result["message"]["text"],
        result["level"],
    )


def export_sarif(
    findings: Iterable[SdkFinding | MetadataChange] | None,
    *,
    tool_version: str = "0.3.0",
) -> dict[str, Any]:
    """Convert SDK findings and runtime metadata changes into a SARIF 2.1.0 log.

    The returned dict is JSON-serializable and fully deterministic: results are
    sorted by location, rule and message; duplicate results are dropped; rules
    are sorted by id; and every mapping has lexicographically ordered keys.
    Severities map ``breaking`` -> ``error``, ``warning`` -> ``warning``,
    ``info`` -> ``note``; anything else falls back to ``warning``. Malformed
    field values (blank strings, non-positive lines, absolute paths) are
    replaced with safe defaults. ``None`` is treated as no findings.

    Raises TypeError if an item is neither an SdkFinding nor a MetadataChange.
    """
    entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for finding in findings or ():
        if isinstance(finding, SdkFinding):
            entries.append(_sdk_entry(finding))
        elif isinstance(finding, MetadataChange):
            entries.append(_metadata_entry(finding))
        else:
            raise TypeError(
                f"export_sarif expects SdkFinding or MetadataChange items, got {type(finding).__name__}"
            )
    entries.sort(key=lambda entry: _result_sort_key(entry[1]))

    rules: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    for rule, result in entries:
        # First descriptor in sorted result order wins, independent of input order.
        rules.setdefault(rule["id"], rule)
        results.setdefault(result["partialFingerprints"][FINGERPRINT_KEY], result)

    sorted_rules = [rules[rule_id] for rule_id in sorted(rules)]
    rule_index = {rule["id"]: index for index, rule in enumerate(sorted_rules)}
    sorted_results = list(results.values())
    for result in sorted_results:
        result["ruleIndex"] = rule_index[result["ruleId"]]

    log = {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [{
            "tool": {
                "driver": {
                    "name": TOOL_NAME,
                    "version": _text(tool_version, "0.0.0"),
                    "rules": sorted_rules,
                },
            },
            "results": sorted_results,
        }],
    }
    return _sort_keys(log)
