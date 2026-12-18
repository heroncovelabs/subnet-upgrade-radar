"""Deterministic one-page operator briefs for subnet upgrades (stdlib only).

``render_operator_brief`` turns an upgrade impact report into a concise
terminal/Markdown briefing.  The verdict comes first, followed by the affected
netuids, an exact action checklist, and the safe maintenance window.  The
renderer is pure: no clock reads, randomness, I/O, or input mutation.

The impact report may be a migration checklist, a runtime diff report, a
weekly digest, or a purpose-built mapping.  Recognised fields include
``before_spec``/``after_spec`` (plus aliases), ``breaking``, ``severity``,
``affected_netuids`` (plus aliases), ``actions`` (plus aliases), ``roles``,
``changes``, ``migration_guidance``, ``sdk_findings`` and
``maintenance_window`` (plus aliases).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from .epoch_schedule import compute_upcoming_tempos, find_maintenance_window

__all__ = ["render_operator_brief"]

MAX_NETUID = 65535
MAX_ACTIONS = 20
MAX_NETUIDS_SHOWN = 50
DEFAULT_MIN_GAP_BLOCKS = 60
DEFAULT_BLOCK_TIME_S = 12.0

_BEFORE_KEYS = ("before_spec", "from_spec", "current_spec", "source_spec", "old_spec")
_AFTER_KEYS = ("after_spec", "to_spec", "target_spec", "new_spec", "spec_version")
_VERDICT_KEYS = ("verdict", "decision", "recommendation", "status", "upgrade_verdict")
_SAFETY_KEYS = ("safe_to_upgrade", "safe", "proceed", "approved", "go", "upgrade_allowed")
_REASON_KEYS = ("verdict_reason", "reason", "message", "summary_text", "detail")
_ACTION_KEYS = (
    "action_checklist",
    "actions",
    "action_items",
    "checklist",
    "checklist_items",
    "recommended_actions",
    "required_actions",
    "next_actions",
    "next_steps",
)
_NETUID_KEYS = (
    "affected_netuids",
    "impacted_netuids",
    "affected_subnets",
    "impacted_subnets",
    "subnet_netuids",
    "subnet_ids",
    "netuid_ids",
    "netuids",
    "subnets",
    "impacts",
    "affected",
)
_NETUID_FIELDS = ("netuid", "subnet_uid", "net_uid", "subnet_id", "uid", "id")
_WINDOW_KEYS = (
    "safe_maintenance_window",
    "maintenance_window",
    "safe_window",
    "maintenance",
    "window",
)
_WINDOW_START_KEYS = (
    "start",
    "start_utc",
    "window_start",
    "start_time",
    "opens_at",
    "safe_start",
)
_WINDOW_END_KEYS = (
    "end",
    "end_utc",
    "window_end",
    "end_time",
    "closes_at",
    "safe_end",
)
_ROLE_ORDER = ("subnet_owner", "validator", "miner")
_PHASE_ORDER = ("pre_upgrade", "cutover", "post_upgrade")

_GO_WORDS = {
    "go", "proceed", "safe", "ok", "okay", "green", "ready", "pass", "passed",
    "allow", "allowed", "approved", "yes", "true", "compatible", "success",
}
_NO_GO_WORDS = {
    "no-go", "no_go", "nogo", "no go", "block", "blocked", "stop", "unsafe",
    "red", "fail", "failed", "reject", "rejected", "breaking", "incompatible",
    "deny", "denied", "false",
}
_HOLD_WORDS = {
    "hold", "caution", "warning", "warn", "review", "yellow", "conditional",
    "pending", "wait", "deferred", "medium",
}


def _text(value: Any) -> str:
    """Collapse whitespace so values cannot break the Markdown layout."""
    return " ".join(str(value).split())


def _first(mapping: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def _spec(report: Mapping[str, Any], names: tuple[str, ...], label: str) -> int | None:
    value = _first(report, names)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer or None")
    return value


def _netuid(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be an integer in 0..{MAX_NETUID}")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        if not text.isdecimal():
            raise ValueError(f"{context} must be an integer in 0..{MAX_NETUID}")
        number = int(text)
    else:
        raise ValueError(f"{context} must be an integer in 0..{MAX_NETUID}")
    if not 0 <= number <= MAX_NETUID:
        raise ValueError(f"{context} must be an integer in 0..{MAX_NETUID}")
    return number


def _add_netuid(value: Any, netuids: set[int], context: str) -> None:
    if value is None:
        return
    netuids.add(_netuid(value, context))


def _collect_netuid_source(value: Any, netuids: set[int], context: str) -> None:
    """Collect netuids from ints, strings, records, or mappings keyed by netuid."""
    if value is None:
        return
    if isinstance(value, Mapping):
        record_key = next((key for key in _NETUID_FIELDS if key in value), None)
        if record_key is not None:
            _add_netuid(value[record_key], netuids, f"{context}.{record_key}")
            return
        for key in value:
            _add_netuid(key, netuids, f"{context} key")
        return
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        _add_netuid(value, netuids, context)
        return
    for index, item in enumerate(value):
        item_context = f"{context}[{index}]"
        if isinstance(item, Mapping):
            record_key = next((key for key in _NETUID_FIELDS if key in item), None)
            if record_key is not None:
                _add_netuid(item[record_key], netuids, f"{item_context}.{record_key}")
            else:
                for key in item:
                    _add_netuid(key, netuids, f"{item_context} key")
        else:
            _add_netuid(item, netuids, item_context)


def _collect_netuids(report: Mapping[str, Any]) -> list[int]:
    netuids: set[int] = set()
    for key in _NETUID_KEYS:
        if key in report:
            _collect_netuid_source(report[key], netuids, key)
    for key in ("changes", "sdk_findings", "findings"):
        entries = report.get(key)
        if isinstance(entries, Mapping):
            entries = entries.get(key, entries)
        if isinstance(entries, Mapping) or entries is None:
            continue
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
            continue
        for index, entry in enumerate(entries):
            if isinstance(entry, Mapping) and entry.get("netuid") is not None:
                _add_netuid(entry["netuid"], netuids, f"{key}[{index}].netuid")
    return sorted(netuids)


def _normalise_verdict(value: Any, context: str) -> str:
    if isinstance(value, bool):
        return "GO" if value else "NO-GO"
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string or bool")
    text = _text(value)
    if not text:
        raise ValueError(f"{context} must be a non-empty string or bool")
    lowered = text.lower()
    if lowered in _GO_WORDS:
        return "GO"
    if lowered in _NO_GO_WORDS:
        return "NO-GO"
    if lowered in _HOLD_WORDS:
        return "HOLD"
    return text.upper()


def _count(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        return len(value)
    return 0


def _severity_verdict(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    severity = _text(value).lower()
    if severity in {"critical", "high", "severe", "blocker"}:
        return "NO-GO"
    if severity in {"medium", "moderate", "warning", "warn", "caution"}:
        return "HOLD"
    if severity in {"low", "info", "informational", "none", "safe", "ok"}:
        return "GO"
    return None


def _score_verdict(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    if value >= 50:
        return "NO-GO"
    if value >= 25:
        return "HOLD"
    return "GO"


def _summary_verdict(summary: Any) -> str | None:
    if not isinstance(summary, Mapping):
        return None
    breaking = summary.get("breaking")
    if isinstance(breaking, bool):
        if breaking:
            return "NO-GO"
    elif _count(breaking) > 0:
        return "NO-GO"
    for key in ("breaking_changes", "breaking_sdk_findings", "breaking_findings"):
        if _count(summary.get(key)) > 0:
            return "NO-GO"
    counts = summary.get("severity_counts")
    if isinstance(counts, Mapping):
        if _count(counts.get("critical")) > 0 or _count(counts.get("high")) > 0:
            return "NO-GO"
        if _count(counts.get("medium")) > 0 or _count(counts.get("warning")) > 0:
            return "HOLD"
        if _count(counts.get("low")) > 0:
            return "GO"
    return None


def _verdict(report: Mapping[str, Any]) -> str:
    for key in _VERDICT_KEYS:
        if key in report and report[key] is not None:
            return _normalise_verdict(report[key], key)
    strong: str | None = None
    for key in _SAFETY_KEYS:
        if key in report and report[key] is not None:
            verdict = _normalise_verdict(report[key], key)
            if verdict == "NO-GO":
                return "NO-GO"
            if verdict == "HOLD":
                strong = "HOLD"
    if "breaking" in report:
        breaking = report["breaking"]
        if breaking is True or _count(breaking) > 0:
            strong = "NO-GO"
    for key in ("severity", "risk_severity"):
        verdict = _severity_verdict(report.get(key))
        if verdict == "NO-GO":
            strong = "NO-GO"
        elif verdict == "HOLD" and strong is None:
            strong = "HOLD"
    risk_values: list[Any] = []
    risk = report.get("risk")
    if isinstance(risk, Mapping):
        risk_values.extend((risk.get("severity"), risk.get("score")))
    elif risk is not None:
        risk_values.append(risk)
    risk_values.extend(report.get(key) for key in ("risk_score", "upgrade_risk_score"))
    for value in risk_values:
        verdict = _severity_verdict(value) or _score_verdict(value)
        if verdict == "NO-GO":
            strong = "NO-GO"
        elif verdict == "HOLD" and strong is None:
            strong = "HOLD"
    for key in ("breaking_changes", "breaking_findings", "breaking_sdk_findings"):
        if _count(report.get(key)) > 0:
            strong = "NO-GO"
    for source in (report.get("summary"), report):
        verdict = _summary_verdict(source)
        if verdict == "NO-GO":
            strong = "NO-GO"
        elif verdict == "HOLD" and strong is None:
            strong = "HOLD"
    if strong is not None:
        return strong
    if _breaking_count(report) > 0:
        return "NO-GO"
    return "GO"


def _breaking_count(report: Mapping[str, Any]) -> int:
    """Best estimate of breaking items without double-counting summaries."""
    explicit = sum(
        _count(report.get(key))
        for key in ("breaking_changes", "breaking_findings", "breaking_sdk_findings")
    )
    summary_total = 0
    summary = report.get("summary")
    if isinstance(summary, Mapping):
        summary_total = sum(
            _count(summary.get(key))
            for key in ("breaking_changes", "breaking_sdk_findings", "breaking_findings")
        )
        if isinstance(summary.get("breaking"), int) and not isinstance(
            summary.get("breaking"), bool
        ):
            summary_total = max(summary_total, max(summary["breaking"], 0))

    observed = 0
    changes = report.get("changes")
    if isinstance(changes, Iterable) and not isinstance(changes, (str, bytes, Mapping)):
        observed += sum(
            1
            for change in changes
            if isinstance(change, Mapping)
            and _text(change.get("severity", "")).lower() == "breaking"
        )
    for key in ("sdk_findings", "findings"):
        findings = report.get(key)
        if isinstance(findings, Mapping):
            findings = findings.get(key, findings)
        if isinstance(findings, Mapping):
            findings = list(findings.values())
        if isinstance(findings, Iterable) and not isinstance(findings, (str, bytes)):
            observed += sum(
                1
                for finding in findings
                if isinstance(finding, Mapping)
                and _text(finding.get("severity", "")).lower() == "breaking"
            )
    return max(explicit, summary_total, observed)


def _reason(report: Mapping[str, Any], verdict: str) -> str:
    explicit = _first(report, _REASON_KEYS)
    if isinstance(explicit, str) and _text(explicit):
        return _text(explicit)
    breaking = _breaking_count(report)
    if breaking:
        return f"{breaking} breaking change(s) require action before cutover."
    severity = _first(report, ("severity", "risk_severity"))
    if verdict == "NO-GO" and isinstance(severity, str) and _text(severity):
        return f"{_text(severity).lower()} upgrade risk; resolve findings before cutover."
    counts = report.get("severity_counts")
    if not isinstance(counts, Mapping):
        summary = report.get("summary")
        counts = summary.get("severity_counts") if isinstance(summary, Mapping) else None
    if isinstance(counts, Mapping):
        critical = _count(counts.get("critical"))
        high = _count(counts.get("high"))
        medium = _count(counts.get("medium"))
        if verdict == "NO-GO" and critical + high:
            return (
                f"{critical + high} critical/high event(s) require action before cutover."
            )
        if verdict == "HOLD" and medium:
            return f"{medium} medium-severity event(s) require review before cutover."
    if verdict == "HOLD":
        return "no breaking changes detected; review is required before cutover."
    return "no breaking changes detected."


def _action_text(item: Any) -> str | None:
    if isinstance(item, str):
        text = _text(item)
    elif isinstance(item, Mapping):
        raw = _first(item, ("action", "step", "text", "description", "title", "name"))
        command = item.get("command")
        action = _text(raw) if raw is not None else ""
        command_text = _text(command) if command is not None else ""
        if action and command_text:
            text = f"{action} Run: {command_text}"
        elif command_text:
            text = f"Run: {command_text}"
        else:
            text = action
    else:
        return None
    text = _text(text)
    for prefix in ("- [ ] ", "- [x] ", "- [X] ", "* ", "- "):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text or None


def _collect_action_source(value: Any, actions: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        text = _action_text(value)
        if text:
            actions.append(text)
        return
    if isinstance(value, Mapping):
        text = _action_text(value)
        if text:
            actions.append(text)
            return
        for key in sorted(value, key=lambda item: str(item)):
            _collect_action_source(value[key], actions)
        return
    if isinstance(value, (bytes, bytearray)) or not isinstance(value, Iterable):
        return
    for item in value:
        _collect_action_source(item, actions)


def _role_actions(roles: Any, actions: list[str]) -> None:
    if not isinstance(roles, Mapping):
        return
    role_names = [role for role in _ROLE_ORDER if role in roles]
    role_names += sorted((role for role in roles if role not in _ROLE_ORDER), key=str)
    for role in role_names:
        phases = roles.get(role)
        if not isinstance(phases, Mapping):
            continue
        phase_names = [phase for phase in _PHASE_ORDER if phase in phases]
        phase_names += sorted((phase for phase in phases if phase not in _PHASE_ORDER), key=str)
        for phase in phase_names:
            entries = phases.get(phase)
            if isinstance(entries, Mapping):
                entries = [entries]
            if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
                continue
            texts = {
                text
                for text in (_action_text(entry) for entry in entries)
                if text
            }
            for text in sorted(texts):
                label = f"{_text(role).replace('_', ' ')}, {_text(phase).replace('_', ' ')}"
                actions.append(f"{text} ({label})")


def _change_action(change: Mapping[str, Any]) -> str | None:
    kind = _text(change.get("kind", ""))
    pallet = _text(change.get("pallet", ""))
    item = change.get("item")
    target = f"{pallet}.{_text(item)}" if item not in (None, "") else pallet
    if not target:
        return None
    if kind == "pallet_removed":
        action = f"Remove every extrinsic and storage query that targets pallet {target}."
    elif kind == "call_removed":
        action = f"Replace submissions of {target} with its supported successor before cutover."
    elif kind == "storage_removed":
        action = f"Stop querying storage {target} and switch to its replacement."
    elif kind == "storage_type_changed":
        action = f"Update decoders and encoders for {target} to its new type before cutover."
    else:
        action = f"Review the {kind or 'runtime'} change to {target} and complete its migration."
    guidance = change.get("guidance")
    if isinstance(guidance, str) and _text(guidance):
        action = f"{action} Guidance: {_text(guidance)}"
    elif isinstance(guidance, Iterable) and not isinstance(guidance, (bytes, Mapping)):
        rules = sorted({_text(rule) for rule in guidance if _text(rule)})
        if rules:
            action = f"{action} Guidance: {', '.join(rules)}"
    return action


def _change_actions(changes: Any, actions: list[str]) -> None:
    if isinstance(changes, Mapping):
        changes = list(changes.values())
    if isinstance(changes, (str, bytes)) or not isinstance(changes, Iterable):
        return
    ignored_severities = {"info", "informational", "low", "none", "safe", "ok"}
    breaking = [
        change
        for change in changes
        if isinstance(change, Mapping)
        and _text(change.get("severity", "")).lower() not in ignored_severities
    ]
    breaking.sort(
        key=lambda change: (
            _text(change.get("pallet", "")),
            _text(change.get("item", "")),
            _text(change.get("kind", "")),
        )
    )
    for change in breaking:
        action = _change_action(change)
        if action:
            actions.append(action)


def _guidance_actions(guidance: Any, actions: list[str]) -> None:
    if isinstance(guidance, Mapping):
        guidance = [guidance]
    if isinstance(guidance, (str, bytes)) or not isinstance(guidance, Iterable):
        return
    entries = []
    for entry in guidance:
        if isinstance(entry, str):
            text = _text(entry)
            if text:
                entries.append((text, "", "", text))
            continue
        if not isinstance(entry, Mapping):
            continue
        rule_id = _text(entry.get("rule_id", ""))
        body = _text(entry.get("guidance", ""))
        if rule_id and body:
            text = f"Apply {rule_id}: {body}"
        elif rule_id:
            text = f"Apply {rule_id} before cutover."
        else:
            text = body
        if text:
            entries.append(
                (
                    rule_id,
                    _text(entry.get("from_spec", "")),
                    _text(entry.get("to_spec", "")),
                    text,
                )
            )
    entries.sort()
    actions.extend(text for _, _, _, text in entries)


def _finding_actions(findings: Any, actions: list[str]) -> None:
    if isinstance(findings, Mapping):
        findings = findings.get("findings", findings)
    if isinstance(findings, Mapping):
        findings = list(findings.values())
    if isinstance(findings, (str, bytes)) or not isinstance(findings, Iterable):
        return
    entries = []
    for finding in findings:
        if not isinstance(finding, Mapping):
            continue
        rule_id = _text(finding.get("rule_id", ""))
        relpath = _text(
            _first(finding, ("relpath", "path", "file", "filename")) or ""
        )
        line = finding.get("line")
        location = relpath
        if relpath and isinstance(line, int) and not isinstance(line, bool):
            location = f"{relpath}:{line}"
        hint = _text(
            _first(finding, ("migration_hint", "hint", "action", "message")) or ""
        )
        if rule_id and location and hint:
            text = f"Fix {rule_id} at {location}: {hint}"
        elif rule_id and location:
            text = f"Fix {rule_id} at {location}."
        elif rule_id:
            text = f"Fix {rule_id}: {hint}" if hint else f"Resolve {rule_id}."
        else:
            text = hint
        if text:
            entries.append((relpath, line if isinstance(line, int) else -1, rule_id, text))
    entries.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
    actions.extend(text for _, _, _, text in entries)


def _dedupe(actions: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for action in actions:
        if action not in seen:
            seen.add(action)
            result.append(action)
    return result


def _actions(report: Mapping[str, Any], before: int | None, after: int | None) -> tuple[list[str], int]:
    actions: list[str] = []
    for key in _ACTION_KEYS:
        if key in report:
            _collect_action_source(report[key], actions)
    _role_actions(report.get("roles"), actions)
    _change_actions(report.get("changes"), actions)
    _guidance_actions(report.get("migration_guidance"), actions)
    _finding_actions(report.get("sdk_findings"), actions)
    _finding_actions(report.get("findings"), actions)

    actions = _dedupe(actions)
    if not actions:
        if before is not None and after is not None:
            actions.append(
                f"Announce the spec {before} -> {after} upgrade to affected operators."
            )
        else:
            actions.append("Announce the upgrade window to affected operators.")
        actions.append("Snapshot node configuration and chain data before cutover.")
        if after is not None:
            actions.append(f"Confirm the node reports spec_version {after} after cutover.")
        else:
            actions.append("Confirm node sync, peer count, and alert baselines after cutover.")
    omitted = max(len(actions) - MAX_ACTIONS, 0)
    return actions[:MAX_ACTIONS], omitted


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{int(round(seconds))} seconds"
    minutes = seconds / 60
    if minutes < 90:
        if abs(minutes - round(minutes)) < 1e-9:
            return f"{int(round(minutes))} minutes"
        return f"{minutes:.1f} minutes"
    return f"{seconds / 3600:.1f} hours"


def _block_window(
    start: Any,
    end: Any,
    gap: Any = None,
    block_time_s: Any = None,
    netuids: Any = None,
) -> str:
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("maintenance window start_block must be a non-negative integer")
    if isinstance(end, bool) or not isinstance(end, int) or end < 0:
        raise ValueError("maintenance window end_block must be a non-negative integer")
    if gap is None:
        gap = end - start
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValueError("maintenance window gap_blocks must be a non-negative integer")
    if block_time_s is None:
        block_time_s = DEFAULT_BLOCK_TIME_S
    if (
        isinstance(block_time_s, bool)
        or not isinstance(block_time_s, (int, float))
        or block_time_s <= 0
    ):
        raise ValueError("maintenance window block_time_s must be a positive number")
    text = (
        f"Blocks {start} to {end} ({gap} blocks, about "
        f"{_duration(gap * float(block_time_s))} at {float(block_time_s):g}s/block). "
        "Keep both boundary blocks clear of cutover work."
    )
    if isinstance(netuids, Iterable) and not isinstance(netuids, (str, bytes, Mapping)):
        border = sorted({_netuid(netuid, "window netuid") for netuid in netuids})
        if border:
            text += f" Bordering netuids: {', '.join(str(netuid) for netuid in border)}."
    return text


def _window_mapping(window: Mapping[str, Any], min_gap: int) -> str:
    if window.get("found") is False:
        return (
            "No conflict-free maintenance window was found in the supplied schedule. "
            f"Hold the upgrade until a gap of at least {min_gap} blocks is available."
        )
    start = _first(window, _WINDOW_START_KEYS)
    end = _first(window, _WINDOW_END_KEYS)
    if start is not None or end is not None:
        if start is not None and end is not None:
            return f"Start {_text(start)}; finish by {_text(end)}."
        if start is not None:
            return f"Start no earlier than {_text(start)}."
        return f"Finish by {_text(end)}."
    block_start = _first(
        window, ("start_block", "window_start_block", "safe_start_block")
    )
    block_end = _first(window, ("end_block", "window_end_block", "safe_end_block"))
    if block_start is not None or block_end is not None:
        return _block_window(
            block_start,
            block_end,
            _first(window, ("gap_blocks", "window_gap_blocks")),
            _first(window, ("block_time_s", "block_time")),
            window.get("netuids"),
        )
    allowed = window.get("allowed_at")
    if allowed is not None:
        return f"Start no earlier than {_text(allowed)}."
    for key in ("text", "description", "summary"):
        if isinstance(window.get(key), str) and _text(window[key]):
            return _text(window[key])
    if window.get("found") is True:
        return (
            "The supplied schedule has a conflict-free window; confirm its exact "
            f"bounds before cutover and keep a {min_gap}-block gap."
        )
    return (
        f"Use a conflict-free gap of at least {min_gap} blocks and confirm the "
        "chain schedule before cutover."
    )


def _min_gap(report: Mapping[str, Any]) -> int:
    value = report.get("min_gap_blocks", DEFAULT_MIN_GAP_BLOCKS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("min_gap_blocks must be a positive integer")
    return value


def _tempo_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("tempo must be a positive integer")
    return value


def _maintenance_window(report: Mapping[str, Any]) -> str:
    min_gap = _min_gap(report)
    for key in _WINDOW_KEYS:
        if key not in report or report[key] is None:
            continue
        window = report[key]
        if isinstance(window, str):
            text = _text(window)
            if not text:
                raise ValueError(f"{key} must be a non-empty string or mapping")
            return text
        if not isinstance(window, Mapping):
            raise ValueError(f"{key} must be a string or mapping")
        return _window_mapping(window, min_gap)

    start = _first(
        report,
        ("window_start", "safe_window_start", "start_utc", "start_time", "safe_start"),
    )
    end = _first(
        report,
        ("window_end", "safe_window_end", "end_utc", "end_time", "safe_end"),
    )
    if start is not None or end is not None:
        if start is not None and end is not None:
            return (
                f"Reported window: {_text(start)} to {_text(end)}. "
                "Confirm it clears affected-netuid epoch boundaries before cutover."
            )
        if start is not None:
            return f"Start no earlier than {_text(start)}."
        return f"Finish by {_text(end)}."

    block_start = _first(
        report, ("start_block", "window_start_block", "safe_start_block")
    )
    block_end = _first(report, ("end_block", "window_end_block", "safe_end_block"))
    if block_start is not None or block_end is not None:
        return _block_window(
            block_start,
            block_end,
            _first(report, ("gap_blocks", "window_gap_blocks")),
            _first(report, ("block_time_s", "block_time")),
            report.get("netuids"),
        )

    for key in ("allowed_at", "next_allowed_window"):
        if key not in report or report[key] is None:
            continue
        value = report[key]
        if isinstance(value, Mapping):
            return _window_mapping(value, min_gap)
        if not isinstance(value, str) or not _text(value):
            raise ValueError(f"{key} must be a non-empty string or mapping")
        return f"Start no earlier than {_text(value)}."

    for key in ("schedules", "epoch_boundaries", "boundaries"):
        if key not in report or report[key] is None:
            continue
        schedule = report[key]
        if isinstance(schedule, Mapping):
            schedule = [schedule]
        if isinstance(schedule, (str, bytes)) or not isinstance(schedule, Iterable):
            raise ValueError(f"{key} must be an iterable of boundary mappings")
        window = find_maintenance_window(schedule, min_gap_blocks=min_gap)
        if not window["found"]:
            return (
                f"No conflict-free gap of at least {min_gap} blocks was found in the "
                "supplied schedule; hold the upgrade until one opens."
            )
        return _block_window(
            window["start_block"],
            window["end_block"],
            window["gap_blocks"],
            report.get("block_time_s"),
            window.get("netuids"),
        )

    current_block = report.get("current_block")
    tempo = report.get("tempo")
    if current_block is not None and tempo is not None:
        if (
            isinstance(current_block, bool)
            or not isinstance(current_block, int)
            or current_block < 0
        ):
            raise ValueError("current_block must be a non-negative integer")
        netuids = _collect_netuids(report)
        if isinstance(tempo, Mapping):
            tempo_by_netuid = {
                _netuid(key, "tempo netuid"): _tempo_value(value)
                for key, value in tempo.items()
            }
            tempos = [
                (netuid, tempo_by_netuid[netuid])
                for netuid in netuids
                if netuid in tempo_by_netuid
            ]
        else:
            shared_tempo = _tempo_value(tempo)
            tempos = [(netuid, shared_tempo) for netuid in netuids]
        if tempos:
            count = _first(report, ("tempo_count", "schedule_count"))
            if count is None:
                count = 5
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("tempo_count must be a non-negative integer")
            block_time = _first(report, ("block_time_s", "block_time"))
            if block_time is None:
                block_time = DEFAULT_BLOCK_TIME_S
            schedules = [
                compute_upcoming_tempos(
                    current_block,
                    netuid,
                    netuid_tempo,
                    count=count,
                    block_time_s=block_time,
                )
                for netuid, netuid_tempo in tempos
            ]
            window = find_maintenance_window(schedules, min_gap_blocks=min_gap)
            if not window["found"]:
                return (
                    f"No conflict-free gap of at least {min_gap} blocks was found in "
                    "the computed tempo schedule; hold the upgrade until one opens."
                )
            return _block_window(
                window["start_block"],
                window["end_block"],
                window["gap_blocks"],
                block_time,
                window.get("netuids"),
            )

    subnets = report.get("subnets")
    if isinstance(subnets, Mapping):
        subnets = list(subnets.values())
    if isinstance(subnets, Iterable) and not isinstance(subnets, (str, bytes)):
        rows = [
            row
            for row in subnets
            if isinstance(row, Mapping)
            and isinstance(row.get("next_epoch_block"), int)
            and not isinstance(row.get("next_epoch_block"), bool)
        ]
        if rows:
            row = min(
                rows,
                key=lambda item: (
                    item["next_epoch_block"],
                    str(item.get("netuid", "")),
                ),
            )
            netuid = row.get("netuid")
            suffix = (
                f" for netuid {netuid}"
                if isinstance(netuid, int) and not isinstance(netuid, bool)
                else ""
            )
            eta = row.get("eta_human")
            eta_text = f" (about {_text(eta)})" if isinstance(eta, str) and _text(eta) else ""
            return (
                f"Complete cutover before block {row['next_epoch_block']}{suffix}"
                f"{eta_text}, or wait for the following conflict-free gap."
            )

    return (
        f"No window was supplied. Use a conflict-free gap of at least {min_gap} blocks "
        "between epoch boundaries for the affected netuids, and confirm the chain "
        "schedule before cutover."
    )


def render_operator_brief(impact_report: Mapping[str, Any]) -> str:
    """Render an upgrade impact report as a one-page operator brief.

    The first line is the verdict (``GO``, ``NO-GO`` or ``HOLD``).  The brief
    then lists the affected netuids, a deterministic action checklist, and the
    safe maintenance window.  Malformed top-level fields raise ``ValueError``;
    optional sections that are absent degrade to safe, explicit defaults.
    """
    if not isinstance(impact_report, Mapping):
        raise ValueError(
            f"impact_report must be a mapping, got {type(impact_report).__name__}"
        )

    # Materialize top-level iterables once so generators are not consumed by
    # the verdict pass before the action and netuid passes see them.
    report: dict[str, Any] = {}
    for key, value in impact_report.items():
        if isinstance(value, (set, frozenset)):
            report[key] = sorted(value, key=lambda item: str(item))
        elif isinstance(value, Iterable) and not isinstance(
            value, (Mapping, str, bytes, bytearray)
        ):
            report[key] = list(value)
        else:
            report[key] = value

    before = _spec(report, _BEFORE_KEYS, "before_spec")
    after = _spec(report, _AFTER_KEYS, "after_spec")
    if before is None or after is None:
        for container_key in ("spec", "upgrade", "runtime"):
            nested = report.get(container_key)
            if not isinstance(nested, Mapping):
                continue
            if before is None:
                before = _spec(
                    nested,
                    (*_BEFORE_KEYS, "before", "from", "current", "old"),
                    "before_spec",
                )
            if after is None:
                after = _spec(
                    nested,
                    (*_AFTER_KEYS, "after", "to", "target", "new"),
                    "after_spec",
                )
    verdict = _verdict(report)
    reason = _reason(report, verdict)
    netuids = _collect_netuids(report)
    actions, omitted = _actions(report, before, after)
    window = _maintenance_window(report)

    shown = netuids[:MAX_NETUIDS_SHOWN]
    netuid_text = ", ".join(str(netuid) for netuid in shown) or "none reported"
    if len(netuids) > MAX_NETUIDS_SHOWN:
        netuid_text += f", ... ({len(netuids)} total)"

    lines = [
        f"VERDICT: {verdict}",
        f"Scope: spec {before if before is not None else 'unknown'} -> "
        f"{after if after is not None else 'unknown'}",
        f"Reason: {reason}",
        f"Affected netuids: {netuid_text}",
        "",
        "## Action checklist",
        "",
    ]
    lines.extend(f"- [ ] {action}" for action in actions)
    if omitted:
        lines.append(f"... and {omitted} more action(s) in the impact report.")
    lines.extend(["", "## Safe maintenance window", "", window])
    return "\n".join(lines) + "\n"