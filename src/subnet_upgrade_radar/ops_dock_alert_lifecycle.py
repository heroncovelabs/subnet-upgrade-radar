"""Ops alert lifecycle validator (stdlib only).

Ops alerts raised by the radar move through ``open`` -> ``acknowledged`` ->
``resolved``. This module validates alert records before they are published
to the public repo issue tracker or status page, and applies lifecycle
transitions deterministically:

* fingerprints are 64-character lowercase SHA-256 hex digests derived from the
  alert's ``source``, ``rule`` and ``subject`` (see :func:`alert_fingerprint`);
* severities come from a fixed enum (:data:`SEVERITIES`);
* summaries are stripped, single-line and within
  [:data:`SUMMARY_MIN_LEN`, :data:`SUMMARY_MAX_LEN`] characters;
* resolving is idempotent: resolving an already resolved alert returns it
  unchanged, keeping the original ``resolved_at``.

Timestamps are Unix epoch seconds supplied by the caller, so behaviour never
depends on the wall clock. Only fields listed here are accepted, so no
private repo internals leak into public repo output.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping

SEVERITIES = ("info", "warning", "critical")
STATES = ("open", "acknowledged", "resolved")
SUMMARY_MIN_LEN = 8
SUMMARY_MAX_LEN = 200
FINGERPRINT_LEN = 64

_FINGERPRINT_RE = re.compile(r"[0-9a-f]{64}")
_REQUIRED_FIELDS = ("fingerprint", "severity", "summary", "state", "opened_at")
_KNOWN_FIELDS = frozenset(_REQUIRED_FIELDS + ("resolved_at",))


class AlertLifecycleError(ValueError):
    """Raised when an alert record or lifecycle transition is invalid."""


@dataclass(frozen=True)
class Alert:
    """A validated ops alert."""

    fingerprint: str
    severity: str
    summary: str
    state: str
    opened_at: int
    resolved_at: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with a stable key order."""
        return {
            "fingerprint": self.fingerprint,
            "severity": self.severity,
            "summary": self.summary,
            "state": self.state,
            "opened_at": self.opened_at,
            "resolved_at": self.resolved_at,
        }


def _check_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AlertLifecycleError(f"{name} must be a non-empty string")
    return value.strip()


def alert_fingerprint(source: str, rule: str, subject: str) -> str:
    """Return the deterministic SHA-256 hex fingerprint of an alert identity.

    Surrounding whitespace is ignored, so the same identity always maps to the
    same fingerprint across runs.
    """
    identity = [_check_text("source", source), _check_text("rule", rule), _check_text("subject", subject)]
    canonical = json.dumps(identity, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_timestamp(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def fingerprint_issue(value: Any) -> str | None:
    """Return why ``value`` is not a valid fingerprint, or ``None`` if it is."""
    if not isinstance(value, str):
        return "fingerprint must be a string"
    if len(value) != FINGERPRINT_LEN:
        return f"fingerprint must be {FINGERPRINT_LEN} hex characters, got {len(value)}"
    if not _FINGERPRINT_RE.fullmatch(value):
        return "fingerprint must be lowercase hex"
    return None


def severity_issue(value: Any) -> str | None:
    """Return why ``value`` is not a valid severity, or ``None`` if it is."""
    if not isinstance(value, str) or value not in SEVERITIES:
        return f"severity must be one of {', '.join(SEVERITIES)}"
    return None


def summary_issue(value: Any) -> str | None:
    """Return why ``value`` is not a valid summary, or ``None`` if it is."""
    if not isinstance(value, str):
        return "summary must be a string"
    if value != value.strip():
        return "summary must not have leading or trailing whitespace"
    if "\n" in value or "\r" in value:
        return "summary must be a single line"
    if not SUMMARY_MIN_LEN <= len(value) <= SUMMARY_MAX_LEN:
        return f"summary length must be between {SUMMARY_MIN_LEN} and {SUMMARY_MAX_LEN}, got {len(value)}"
    return None


def alert_issues(record: Any) -> list[str]:
    """Return every problem with ``record`` in a deterministic order.

    An empty list means :func:`parse_alert` will accept the record.
    """
    if not isinstance(record, Mapping):
        return ["alert record must be a mapping"]
    issues = [f"unknown field: {key}" for key in sorted(map(str, set(record) - _KNOWN_FIELDS))]
    issues += [f"missing field: {key}" for key in _REQUIRED_FIELDS if key not in record]
    for key, check in (
        ("fingerprint", fingerprint_issue),
        ("severity", severity_issue),
        ("summary", summary_issue),
    ):
        if key in record:
            issue = check(record[key])
            if issue is not None:
                issues.append(issue)
    state = record.get("state")
    if "state" in record and state not in STATES:
        issues.append(f"state must be one of {', '.join(STATES)}")
    opened_at = record.get("opened_at")
    if "opened_at" in record and not _is_timestamp(opened_at):
        issues.append("opened_at must be a non-negative integer")
    resolved_at = record.get("resolved_at")
    if state == "resolved":
        if not _is_timestamp(resolved_at):
            issues.append("resolved alert needs a non-negative integer resolved_at")
        elif _is_timestamp(opened_at) and resolved_at < opened_at:
            issues.append("resolved_at must not be earlier than opened_at")
    elif state in STATES and resolved_at is not None:
        issues.append(f"{state} alert must not have resolved_at")
    return issues


def parse_alert(record: Any) -> Alert:
    """Validate ``record`` and return it as an :class:`Alert`.

    Raises :class:`AlertLifecycleError` listing every problem found.
    """
    issues = alert_issues(record)
    if issues:
        raise AlertLifecycleError("; ".join(issues))
    return Alert(
        fingerprint=record["fingerprint"],
        severity=record["severity"],
        summary=record["summary"],
        state=record["state"],
        opened_at=record["opened_at"],
        resolved_at=record.get("resolved_at"),
    )


def acknowledge(alert: Alert) -> Alert:
    """Move an open alert to ``acknowledged``; acknowledging twice is a no-op."""
    if alert.state == "resolved":
        raise AlertLifecycleError("cannot acknowledge a resolved alert")
    return replace(alert, state="acknowledged")


def resolve(alert: Alert, at: int) -> Alert:
    """Resolve ``alert`` at epoch second ``at``.

    Idempotent: an already resolved alert is returned unchanged, keeping its
    original ``resolved_at`` even if ``at`` differs.
    """
    if not _is_timestamp(at):
        raise AlertLifecycleError("resolve time must be a non-negative integer")
    if alert.state == "resolved":
        return alert
    if at < alert.opened_at:
        raise AlertLifecycleError("resolve time must not be earlier than opened_at")
    return replace(alert, state="resolved", resolved_at=at)
