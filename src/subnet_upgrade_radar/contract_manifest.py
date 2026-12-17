"""Validate, diff and fingerprint Bittensor subnet capability contract manifests.

A manifest is a JSON-style mapping describing what a subnet serves::

    {
        "netuid": 18,
        "capability_class": "text-generation",
        "api_version": "1.2.0",
        "auth_mode": "hotkey_signature",
        "streaming": True,
        "rate_limits": {"requests_per_minute": 60, "burst": 10},
        "error_codes": {"RATE_LIMITED": 429, "BAD_REQUEST": 400},
        "endpoints": [
            {
                "name": "generate",
                "method": "POST",
                "path": "/v1/generate",
                "streaming": True,
                "request_schema": {"type": "object", "required": ["prompt"]},
                "response_schema": {"type": "object"},
            }
        ],
    }

Everything here is pure, deterministic and offline. Validation errors and diff
entries never echo raw field values except for the small, well-typed contract
fields themselves (versions, modes, codes, limits); schemas are reported only by
digest so embedded examples or defaults cannot leak through.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

AUTH_MODES = frozenset({"none", "api_key", "bearer", "hotkey_signature"})
HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
REQUIRED_FIELDS = (
    "netuid",
    "capability_class",
    "api_version",
    "auth_mode",
    "endpoints",
    "error_codes",
    "streaming",
    "rate_limits",
)
ENDPOINT_FIELDS = ("name", "method", "path", "request_schema", "response_schema", "streaming")
MAX_NETUID = 65535

_SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

BREAKING = "breaking"
NON_BREAKING = "non_breaking"
INFO = "info"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER.fullmatch(value))


def _is_valid_path(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("/")
        and "?" not in value
        and not any(c.isspace() for c in value)
    )


_SCALAR_CHECKS = {
    "netuid": lambda v: _is_int(v) and 0 <= v <= MAX_NETUID,
    "capability_class": _is_identifier,
    "api_version": lambda v: isinstance(v, str) and bool(_SEMVER.fullmatch(v)),
    "auth_mode": lambda v: isinstance(v, str) and v in AUTH_MODES,
    "streaming": lambda v: isinstance(v, bool),
    "method": lambda v: isinstance(v, str) and v in HTTP_METHODS,
    "path": _is_valid_path,
}


def _safe_value(field: str, value: Any) -> Any:
    """Return ``value`` if it is a valid ``field`` value, else a redaction marker."""
    if value is None or _SCALAR_CHECKS[field](value):
        return value
    return "<invalid>"


def _key_label(key: Any) -> str:
    """Render a mapping key for messages without dumping arbitrary objects."""
    if isinstance(key, str):
        return repr(key[:64])
    return f"<{type(key).__name__} key>"


def _validate_endpoint(index: int, endpoint: Any, seen: set[tuple[str, str]], errors: list[str]) -> None:
    where = f"endpoints[{index}]"
    if not isinstance(endpoint, Mapping):
        errors.append(f"{where}: must be a mapping")
        return
    for key in endpoint:
        if key not in ENDPOINT_FIELDS:
            errors.append(f"{where}: unknown field {_key_label(key)}")
    if not _is_identifier(endpoint.get("name")):
        errors.append(f"{where}.name: must be an identifier of 1-64 chars [A-Za-z0-9_.-]")
    method = endpoint.get("method")
    if not _SCALAR_CHECKS["method"](method):
        errors.append(f"{where}.method: must be one of {sorted(HTTP_METHODS)}")
    path = endpoint.get("path")
    if not _is_valid_path(path):
        errors.append(f"{where}.path: must start with '/' and contain no whitespace or query string")
    elif _SCALAR_CHECKS["method"](method):
        if (method, path) in seen:
            errors.append(f"{where}: duplicate route {method} {path}")
        seen.add((method, path))
    for schema_key in ("request_schema", "response_schema"):
        if not isinstance(endpoint.get(schema_key), Mapping):
            errors.append(f"{where}.{schema_key}: must be a mapping")
    if "streaming" in endpoint and not isinstance(endpoint["streaming"], bool):
        errors.append(f"{where}.streaming: must be a boolean")


def validate_subnet_manifest(doc: Any) -> list[str]:
    """Return a sorted list of human-readable problems with ``doc``; empty means valid.

    Never raises: any input, including non-mappings, yields a list of strings.
    Messages name the offending field path and expectation but not its value.
    """
    if not isinstance(doc, Mapping):
        return [f"manifest: must be a mapping, got {type(doc).__name__}"]

    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in doc:
            errors.append(f"{field}: missing required field")
    for key in doc:
        if key not in REQUIRED_FIELDS:
            errors.append(f"manifest: unknown field {_key_label(key)}")

    scalar_expectations = {
        "netuid": f"an integer in [0, {MAX_NETUID}]",
        "capability_class": "an identifier of 1-64 chars [A-Za-z0-9_.-]",
        "api_version": "a MAJOR.MINOR.PATCH version string",
        "auth_mode": f"one of {sorted(AUTH_MODES)}",
        "streaming": "a boolean",
    }
    for field, expectation in scalar_expectations.items():
        if field in doc and not _SCALAR_CHECKS[field](doc[field]):
            errors.append(f"{field}: must be {expectation}")

    if "endpoints" in doc:
        endpoints = doc["endpoints"]
        if not isinstance(endpoints, list) or not endpoints:
            errors.append("endpoints: must be a non-empty list")
        else:
            seen_routes: set[tuple[str, str]] = set()
            names = [e.get("name") for e in endpoints if isinstance(e, Mapping)]
            for index, endpoint in enumerate(endpoints):
                _validate_endpoint(index, endpoint, seen_routes, errors)
            for name in sorted({n for n in names if isinstance(n, str) and names.count(n) > 1}):
                errors.append(f"endpoints: duplicate endpoint name {_key_label(name)}")
            if doc.get("streaming") is False and any(
                isinstance(e, Mapping) and e.get("streaming") is True for e in endpoints
            ):
                errors.append("streaming: endpoint declares streaming but manifest streaming is false")

    if "error_codes" in doc:
        codes = doc["error_codes"]
        if not isinstance(codes, Mapping):
            errors.append("error_codes: must be a mapping of identifier to integer code")
        else:
            for key, code in codes.items():
                if not _is_identifier(key):
                    errors.append(f"error_codes: key {_key_label(key)} must be an identifier")
                elif not _is_int(code) or not 0 <= code <= 65535:
                    errors.append(f"error_codes.{key}: must be an integer in [0, 65535]")

    if "rate_limits" in doc:
        limits = doc["rate_limits"]
        if not isinstance(limits, Mapping):
            errors.append("rate_limits: must be a mapping of limit name to positive integer")
        else:
            for key, limit in limits.items():
                if not _is_identifier(key):
                    errors.append(f"rate_limits: key {_key_label(key)} must be an identifier")
                elif not _is_int(limit) or limit <= 0:
                    errors.append(f"rate_limits.{key}: must be a positive integer")

    return sorted(errors)


def _canonical(value: Any) -> Any:
    """Return a JSON-ready deep copy of ``value``, rejecting anything without a canonical form."""
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"manifest keys must be strings, got {type(key).__name__}")
            out[key] = _canonical(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("manifest values must not contain NaN or infinity")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"manifest values must be JSON-compatible, got {type(value).__name__}")


def compute_manifest_digest(doc: Mapping[str, Any]) -> str:
    """Return ``"sha256:<hex>"`` over the canonical JSON encoding of ``doc``.

    Neither mapping key order nor the order of ``endpoints`` affects the digest.
    Raises ``TypeError`` if ``doc`` is not a mapping and ``ValueError`` if it holds
    values that have no canonical JSON form (non-string keys, NaN, arbitrary objects).
    """
    if not isinstance(doc, Mapping):
        raise TypeError(f"manifest must be a mapping, got {type(doc).__name__}")
    canonical = _canonical(doc)
    endpoints = canonical.get("endpoints")
    if isinstance(endpoints, list):
        canonical["endpoints"] = sorted(endpoints, key=lambda e: json.dumps(e, sort_keys=True))
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _schema_digest(schema: Any) -> str | None:
    if schema is None:
        return None
    try:
        return compute_manifest_digest({"schema": schema})
    except ValueError:
        return "unhashable"


def _change(path: str, change: str, severity: str, old: Any, new: Any) -> dict[str, Any]:
    return {"path": path, "change": change, "severity": severity, "old": old, "new": new}


def _version_tuple(value: Any) -> tuple[int, int, int] | None:
    if isinstance(value, str):
        match = _SEMVER.fullmatch(value)
        if match:
            return int(match[1]), int(match[2]), int(match[3])
    return None


def _endpoints_by_name(doc: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Index well-formed endpoints by name; first occurrence wins on duplicates."""
    endpoints = doc.get("endpoints")
    indexed: dict[str, Mapping[str, Any]] = {}
    if isinstance(endpoints, list):
        for endpoint in endpoints:
            if isinstance(endpoint, Mapping) and _is_identifier(endpoint.get("name")):
                indexed.setdefault(endpoint["name"], endpoint)
    return indexed


def _int_mapping(doc: Mapping[str, Any], field: str) -> dict[str, int]:
    value = doc.get(field)
    if not isinstance(value, Mapping):
        return {}
    return {k: v for k, v in value.items() if _is_identifier(k) and _is_int(v)}


def diff_subnet_manifests(old: Any, new: Any) -> list[dict[str, Any]]:
    """Compare two manifests and return changes sorted by ``path``.

    Each change is ``{"path", "change", "severity", "old", "new"}`` where ``change``
    is ``"added"``, ``"removed"`` or ``"changed"`` and ``severity`` is ``"breaking"``,
    ``"non_breaking"`` or ``"info"`` from a client's point of view. Malformed or
    non-mapping inputs are treated as empty manifests and never raise. Unknown
    fields are ignored, and schemas are reported by digest rather than content.
    """
    old_doc: Mapping[str, Any] = old if isinstance(old, Mapping) else {}
    new_doc: Mapping[str, Any] = new if isinstance(new, Mapping) else {}
    changes: list[dict[str, Any]] = []

    for field in ("netuid", "capability_class", "auth_mode", "streaming", "api_version"):
        before = _safe_value(field, old_doc.get(field))
        after = _safe_value(field, new_doc.get(field))
        if before == after:
            continue
        kind = "added" if before is None else "removed" if after is None else "changed"
        severity = BREAKING
        if field == "api_version":
            old_v, new_v = _version_tuple(before), _version_tuple(after)
            if old_v and new_v and new_v[0] == old_v[0] and new_v > old_v:
                severity = INFO
        changes.append(_change(field, kind, severity, before, after))

    old_endpoints, new_endpoints = _endpoints_by_name(old_doc), _endpoints_by_name(new_doc)
    for name in sorted(old_endpoints.keys() | new_endpoints.keys()):
        path = f"endpoints.{name}"
        if name not in new_endpoints:
            changes.append(_change(path, "removed", BREAKING, name, None))
            continue
        if name not in old_endpoints:
            changes.append(_change(path, "added", NON_BREAKING, None, name))
            continue
        before_ep, after_ep = old_endpoints[name], new_endpoints[name]
        for key in ("method", "path", "streaming"):
            before = _safe_value(key, before_ep.get(key))
            after = _safe_value(key, after_ep.get(key))
            if before != after:
                changes.append(_change(f"{path}.{key}", "changed", BREAKING, before, after))
        for key in ("request_schema", "response_schema"):
            before_digest = _schema_digest(before_ep.get(key))
            after_digest = _schema_digest(after_ep.get(key))
            if before_digest != after_digest:
                changes.append(_change(f"{path}.{key}", "changed", BREAKING, before_digest, after_digest))

    old_codes, new_codes = _int_mapping(old_doc, "error_codes"), _int_mapping(new_doc, "error_codes")
    for key in sorted(old_codes.keys() | new_codes.keys()):
        before_code, after_code = old_codes.get(key), new_codes.get(key)
        if before_code is None:
            changes.append(_change(f"error_codes.{key}", "added", NON_BREAKING, None, after_code))
        elif after_code is None:
            changes.append(_change(f"error_codes.{key}", "removed", NON_BREAKING, before_code, None))
        elif before_code != after_code:
            changes.append(_change(f"error_codes.{key}", "changed", BREAKING, before_code, after_code))

    old_limits, new_limits = _int_mapping(old_doc, "rate_limits"), _int_mapping(new_doc, "rate_limits")
    for key in sorted(old_limits.keys() | new_limits.keys()):
        before_limit, after_limit = old_limits.get(key), new_limits.get(key)
        if before_limit is None:
            changes.append(_change(f"rate_limits.{key}", "added", BREAKING, None, after_limit))
        elif after_limit is None:
            changes.append(_change(f"rate_limits.{key}", "removed", NON_BREAKING, before_limit, None))
        elif before_limit != after_limit:
            severity = BREAKING if after_limit < before_limit else NON_BREAKING
            changes.append(_change(f"rate_limits.{key}", "changed", severity, before_limit, after_limit))

    return sorted(changes, key=lambda c: c["path"])
