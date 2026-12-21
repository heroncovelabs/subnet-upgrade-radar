"""Drift checks for deployed systemd ``.service`` and ``.timer`` units (pure stdlib).

Each deployed unit file is compared against a canonical expected template.
Both sides are parsed with systemd's unit-file syntax: ``[Section]`` headers,
``Key=Value`` assignments, ``#``/``;`` comments, backslash line continuation,
repeated keys accumulating values, and an empty assignment (``Key=``)
resetting the values collected so far.

Findings are reported as :class:`UnitDrift` records sorted deterministically
by unit, section, key and kind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

UnitSections = Dict[str, Dict[str, Tuple[str, ...]]]

UNIT_SUFFIXES: Tuple[str, ...] = (".service", ".timer")

# Keys whose drift changes what runs, as whom, or when.
HIGH_SEVERITY_KEYS = frozenset({
    "ExecStart",
    "ExecStartPre",
    "ExecStartPost",
    "ExecStop",
    "User",
    "Group",
    "WorkingDirectory",
    "Environment",
    "EnvironmentFile",
    "OnCalendar",
    "OnBootSec",
    "OnUnitActiveSec",
    "OnUnitInactiveSec",
    "Unit",
    "Persistent",
})

_TRUE_WORDS = frozenset({"yes", "true", "on"})
_FALSE_WORDS = frozenset({"no", "false", "off"})


@dataclass(frozen=True)
class UnitDrift:
    """One difference between a deployed unit and its expected template."""

    unit: str
    kind: str
    section: str
    key: str
    expected: Tuple[str, ...]
    actual: Tuple[str, ...]
    severity: str
    detail: str


def parse_unit(text: str) -> UnitSections:
    """Parse systemd unit-file text into ``{section: {key: values}}``.

    Raises ``TypeError`` for non-string input and ``ValueError`` for
    malformed lines, assignments outside a section, or duplicate sections.
    """
    if not isinstance(text, str):
        raise TypeError(f"unit text must be a str, got {type(text).__name__}")
    sections: Dict[str, Dict[str, List[str]]] = {}
    current: Optional[str] = None
    for lineno, line in _logical_lines(text):
        if line.startswith("["):
            if not line.endswith("]") or len(line) < 3:
                raise ValueError(f"line {lineno}: malformed section header {line!r}")
            current = line[1:-1].strip()
            if not current:
                raise ValueError(f"line {lineno}: empty section name")
            if current in sections:
                raise ValueError(f"line {lineno}: duplicate section [{current}]")
            sections[current] = {}
            continue
        if "=" not in line:
            raise ValueError(f"line {lineno}: expected Key=Value, got {line!r}")
        if current is None:
            raise ValueError(f"line {lineno}: assignment outside of any section")
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or any(ch.isspace() for ch in key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        value = value.strip()
        values = sections[current].setdefault(key, [])
        if value:
            values.append(value)
        else:
            values.clear()
    return {
        section: {key: tuple(values) for key, values in entries.items()}
        for section, entries in sections.items()
    }


def _logical_lines(text: str) -> Iterable[Tuple[int, str]]:
    pending: List[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not pending and (not line or line[0] in "#;"):
            continue
        if not pending:
            start = lineno
        if line.endswith("\\"):
            pending.append(line[:-1].strip())
            continue
        pending.append(line)
        yield start, " ".join(part for part in pending if part)
        pending = []
    if pending:
        yield start, " ".join(part for part in pending if part)


def _normalize(value: str) -> str:
    lowered = value.lower()
    if lowered in _TRUE_WORDS:
        return "yes"
    if lowered in _FALSE_WORDS:
        return "no"
    return " ".join(value.split())


def _validate_unit_name(unit: str) -> None:
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit name must be a non-empty string")
    if not unit.endswith(UNIT_SUFFIXES) or unit in UNIT_SUFFIXES:
        raise ValueError(f"unit {unit!r}: expected a .service or .timer unit name")


def _severity(key: str) -> str:
    return "high" if key in HIGH_SEVERITY_KEYS else "medium"


def check_unit_drift(
    unit: str,
    deployed: str,
    expected: str,
    *,
    ignore_keys: Iterable[str] = (),
    allow_extra_keys: bool = False,
) -> List[UnitDrift]:
    """Compare one deployed unit file against its expected template.

    Kinds reported: ``missing_section``, ``missing_key``, ``value_mismatch``
    and (unless ``allow_extra_keys``) ``unexpected_section`` /
    ``unexpected_key``. Boolean words (yes/true/on, no/false/off) and runs of
    whitespace are normalized before values are compared; value order is
    significant. Keys listed in ``ignore_keys`` are skipped everywhere.
    """
    _validate_unit_name(unit)
    ignored = frozenset(ignore_keys)
    want = parse_unit(expected)
    have = parse_unit(deployed)
    if unit.endswith(".timer") and "Timer" not in want:
        raise ValueError(f"unit {unit!r}: expected template has no [Timer] section")
    if unit.endswith(".service") and "Service" not in want:
        raise ValueError(f"unit {unit!r}: expected template has no [Service] section")

    drifts: List[UnitDrift] = []
    for section, want_keys in want.items():
        if section not in have:
            drifts.append(UnitDrift(
                unit, "missing_section", section, "", (), (), "high",
                f"{unit}: section [{section}] is missing.",
            ))
            continue
        have_keys = have[section]
        for key, want_values in want_keys.items():
            if key in ignored:
                continue
            if key not in have_keys:
                drifts.append(UnitDrift(
                    unit, "missing_key", section, key, want_values, (), _severity(key),
                    f"{unit}: [{section}] {key} is missing.",
                ))
                continue
            have_values = have_keys[key]
            if [_normalize(v) for v in have_values] != [_normalize(v) for v in want_values]:
                drifts.append(UnitDrift(
                    unit, "value_mismatch", section, key, want_values, have_values,
                    _severity(key),
                    f"{unit}: [{section}] {key} is {list(have_values)}, "
                    f"expected {list(want_values)}.",
                ))
        if not allow_extra_keys:
            for key in have_keys:
                if key not in want_keys and key not in ignored:
                    drifts.append(UnitDrift(
                        unit, "unexpected_key", section, key, (), have_keys[key], "low",
                        f"{unit}: [{section}] {key} is not in the expected template.",
                    ))
    if not allow_extra_keys:
        for section in have:
            if section not in want:
                drifts.append(UnitDrift(
                    unit, "unexpected_section", section, "", (), (), "low",
                    f"{unit}: section [{section}] is not in the expected template.",
                ))
    drifts.sort(key=lambda d: (d.unit, d.section, d.key, d.kind))
    return drifts


def check_fleet_drift(
    deployed: Mapping[str, str],
    expected: Mapping[str, str],
    *,
    ignore_keys: Iterable[str] = (),
    allow_extra_keys: bool = False,
) -> Dict[str, object]:
    """Compare a set of deployed units against their expected templates.

    Both mappings are keyed by unit name with unit-file text as values.
    Units only in ``expected`` are reported as ``missing_unit`` and units only
    in ``deployed`` as ``unexpected_unit``. Returns a summary dict with
    ``drifted`` (bool), ``units_checked``, ``severity_counts`` and the sorted
    ``drifts`` list.
    """
    if not isinstance(deployed, Mapping) or not isinstance(expected, Mapping):
        raise TypeError("deployed and expected must be mappings of unit name to text")
    ignored = tuple(ignore_keys)
    drifts: List[UnitDrift] = []
    for unit in sorted(set(deployed) | set(expected)):
        _validate_unit_name(unit)
        if unit not in deployed:
            drifts.append(UnitDrift(
                unit, "missing_unit", "", "", (), (), "high",
                f"{unit}: unit is not deployed.",
            ))
        elif unit not in expected:
            drifts.append(UnitDrift(
                unit, "unexpected_unit", "", "", (), (), "medium",
                f"{unit}: unit has no expected template.",
            ))
        else:
            drifts.extend(check_unit_drift(
                unit, deployed[unit], expected[unit],
                ignore_keys=ignored, allow_extra_keys=allow_extra_keys,
            ))
    drifts.sort(key=lambda d: (d.unit, d.section, d.key, d.kind))
    counts = {"high": 0, "medium": 0, "low": 0}
    for drift in drifts:
        counts[drift.severity] += 1
    return {
        "drifted": bool(drifts),
        "units_checked": len(set(deployed) & set(expected)),
        "severity_counts": counts,
        "drifts": drifts,
    }
