"""Deterministic aggregation of monitored subnet runtime and tempo risk.

``build_watch_matrix`` accepts an operator's monitored subnets either as an
iterable of mappings or as a mapping keyed by netuid.  Each record is validated
and normalized, the next tempo epoch and its ETA are derived, and
breaking-change risk flags are aggregated into a JSON-serializable dictionary.
``format_watch_matrix_markdown`` renders that dictionary as a stable Markdown
report.  No wall clock, randomness, or third-party packages are used; rows,
flags, and summary keys are always emitted in a deterministic order.

Canonical per-subnet fields
---------------------------
``netuid``
    Required integer in ``0..65535``; ``bool`` is rejected.
``spec_version``
    Required integer ``>= 0``; ``bool`` is rejected.
``tempo``
    Required integer in ``1..65535``; ``bool`` is rejected.
``current_block``
    Required integer ``>= 0``; ``bool`` is rejected.
``last_epoch_block``
    Optional integer ``>= 0``; ``bool`` is rejected.  When omitted, the next
    epoch is derived from ``current_block`` and ``tempo`` alone.
``name``
    Optional non-empty printable string; surrounding whitespace is stripped.
``breaking_changes``
    Optional, default ``0``.  Accepts a non-negative integer, a mapping with a
    ``"breaking"`` count, or an iterable of change records.  Only records whose
    ``severity`` is ``"breaking"`` (case-insensitive) are counted; string
    records count as one breaking change each.
``risk_flags``
    Optional iterable of non-empty printable strings (``str``/``bytes`` are not
    valid containers).  Each flag is lower-cased, converted to snake_case,
    de-duplicated, and sorted.
``target_spec_version``
    Optional integer ``>= 0``; ``bool`` is rejected.  When greater than
    ``spec_version`` it adds the ``"runtime_upgrade_pending"`` flag.

Accepted aliases (first present wins; canonical names take precedence)
----------------------------------------------------------------------
- ``netuid``: ``netuid``, ``subnet_uid``, ``net_uid``, ``uid``, ``id``.
- ``spec_version``: ``spec_version``, ``runtime_spec_version``,
  ``runtime_version``; otherwise ``runtime.spec_version`` when ``runtime`` is a
  mapping, or ``runtime`` itself when it is an integer.
- ``tempo``: ``tempo``, ``epoch_tempo``; otherwise
  ``hyperparameters.tempo`` when ``hyperparameters`` is a mapping.
- ``current_block``: ``current_block``, ``block_number``, ``block``,
  ``head_block``, ``finalized_block``, ``observed_block``, ``height``.
- ``last_epoch_block``: ``last_epoch_block``, ``last_epoch``, ``epoch_block``,
  ``last_epoch_start_block``.  A mapping value is inspected for ``block``,
  ``block_number``, or ``start_block``.
- ``breaking_changes``: ``breaking_changes``, ``breaking_change_count``,
  ``breaking``, ``changes``, ``findings``, ``metadata_changes``.  A value under
  the ``breaking`` key that is a bool means ``1`` when true and ``0`` when false.
- ``risk_flags``: ``risk_flags``, ``flags``.
- ``name``: ``name``, ``label``, ``subnet_name``.
- ``target_spec_version``: ``target_spec_version``, ``pending_spec_version``,
  ``latest_spec_version``.

Derived per-subnet values are ``next_epoch_block``,
``blocks_until_next_epoch``, ``eta_seconds`` (exact decimal multiplication of
``blocks_until_next_epoch`` by ``block_time_s``, returned as ``float``),
``eta_human`` (rounded to the nearest second), the normalized
``breaking_changes`` count, the sorted ``risk_flags`` list, and ``risk_level``
(``"critical"`` when breaking changes exist, otherwise ``"warning"`` when any
risk flag is present, otherwise ``"ok"``).
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

RISK_OK = "ok"
RISK_WARNING = "warning"
RISK_CRITICAL = "critical"
FLAG_BREAKING_CHANGE = "breaking_change"
FLAG_RUNTIME_UPGRADE_PENDING = "runtime_upgrade_pending"
MAX_NETUID = 65535
MAX_TEMPO = 65535

__all__ = [
    "RISK_OK",
    "RISK_WARNING",
    "RISK_CRITICAL",
    "FLAG_BREAKING_CHANGE",
    "FLAG_RUNTIME_UPGRADE_PENDING",
    "MAX_NETUID",
    "MAX_TEMPO",
    "build_watch_matrix",
    "format_watch_matrix_markdown",
]

_NETUID_ALIASES = ("netuid", "subnet_uid", "net_uid", "uid", "id")
_SPEC_VERSION_ALIASES = ("spec_version", "runtime_spec_version", "runtime_version")
_TEMPO_ALIASES = ("tempo", "epoch_tempo")
_CURRENT_BLOCK_ALIASES = (
    "current_block",
    "block_number",
    "block",
    "head_block",
    "finalized_block",
    "observed_block",
    "height",
)
_LAST_EPOCH_ALIASES = (
    "last_epoch_block",
    "last_epoch",
    "epoch_block",
    "last_epoch_start_block",
)
_LAST_EPOCH_INNER_KEYS = ("block", "block_number", "start_block")
_BREAKING_ALIASES = (
    "breaking_changes",
    "breaking_change_count",
    "breaking",
    "changes",
    "findings",
    "metadata_changes",
)
_RISK_FLAGS_ALIASES = ("risk_flags", "flags")
_NAME_ALIASES = ("name", "label", "subnet_name")
_TARGET_SPEC_VERSION_ALIASES = (
    "target_spec_version",
    "pending_spec_version",
    "latest_spec_version",
)

_MISSING = object()


def _first_present(data: Mapping[str, Any], aliases: Iterable[str]) -> tuple[str | None, Any]:
    """Return the first ``(alias, value)`` pair present in ``data``."""
    for alias in aliases:
        if alias in data:
            return alias, data[alias]
    return None, _MISSING


def _require_int(value: Any, field: str, minimum: int, maximum: int | None = None) -> int:
    """Return ``value`` as an int in range, rejecting bools and other types."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{field} must be >= {minimum}")
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    return value


def _parse_netuid_key(key: Any) -> int:
    """Validate a mapping key as a netuid (plain int or decimal string)."""
    if isinstance(key, bool):
        raise ValueError("netuid mapping keys must be ints or decimal strings, not bool")
    if isinstance(key, int):
        return _require_int(key, "netuid", 0, MAX_NETUID)
    if isinstance(key, str):
        if not key or not key.isascii() or not key.isdigit():
            raise ValueError(f"netuid mapping key {key!r} must be an int or decimal string")
        return _require_int(int(key), "netuid", 0, MAX_NETUID)
    raise ValueError(f"netuid mapping key must be an int or decimal string, got {type(key).__name__}")


def _normalize_name(value: Any) -> str:
    """Validate and strip a subnet name."""
    if not isinstance(value, str):
        raise ValueError(f"name must be a string, got {type(value).__name__}")
    if any(not char.isprintable() for char in value):
        raise ValueError("name must contain only printable characters")
    text = value.strip()
    if not text:
        raise ValueError("name must be a non-empty string")
    return text


def _snake_case(text: str) -> str:
    """Lowercase ``text`` and collapse non-alphanumeric runs to single underscores."""
    chars: list[str] = []
    pending_separator = False
    for char in text.lower():
        if char.isalnum():
            if pending_separator and chars:
                chars.append("_")
            chars.append(char)
            pending_separator = False
        else:
            pending_separator = True
    return "".join(chars)


def _normalize_risk_flags(value: Any) -> list[str]:
    """Validate, normalize, de-duplicate, and sort an iterable of risk flags."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise ValueError("risk_flags must be an iterable of non-empty printable strings")
    flags: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"risk_flags entries must be strings, got {type(item).__name__}")
        if any(not char.isprintable() for char in item):
            raise ValueError("risk_flags entries must contain only printable characters")
        text = item.strip()
        if not text:
            raise ValueError("risk_flags entries must be non-empty strings")
        normalized = _snake_case(text)
        if not normalized:
            raise ValueError("risk_flags entries must contain letters or digits")
        flags.add(normalized)
    return sorted(flags)


def _count_breaking_records(records: Iterable[Any]) -> int:
    """Count breaking records in an iterable of mappings or severity objects."""
    count = 0
    for record in records:
        if isinstance(record, str):
            count += 1
            continue
        if isinstance(record, Mapping):
            if "severity" not in record:
                raise ValueError("change record mapping must contain a 'severity' field")
            severity = record["severity"]
        else:
            try:
                severity = getattr(record, "severity")
            except AttributeError:
                raise ValueError(
                    f"change record must be a mapping, string, or object with severity, "
                    f"got {type(record).__name__}"
                ) from None
        if not isinstance(severity, str):
            raise ValueError(
                f"change record severity must be a string, got {type(severity).__name__}"
            )
        if severity.casefold() == "breaking":
            count += 1
    return count


def _normalize_breaking_changes(value: Any, *, source: str) -> int:
    """Normalize the accepted breaking-change forms to a non-negative count."""
    if source == "breaking" and isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, bool):
        raise ValueError("breaking_changes must be a non-negative integer, mapping, or iterable")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("breaking_changes must be >= 0")
        return value
    if isinstance(value, Mapping):
        if "breaking" not in value:
            raise ValueError("breaking_changes mapping must contain a 'breaking' count")
        count = value["breaking"]
        if isinstance(count, bool):
            return 1 if count else 0
        if not isinstance(count, int) or count < 0:
            raise ValueError("breaking_changes['breaking'] must be a non-negative integer")
        return count
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise ValueError(
            "breaking_changes must be a non-negative integer, a mapping with a "
            "'breaking' count, or an iterable of change records"
        )
    return _count_breaking_records(value)


def _next_epoch_block(current_block: int, tempo: int, last_epoch_block: int | None) -> int:
    """Return the first tempo boundary strictly greater than ``current_block``."""
    if last_epoch_block is None:
        return current_block + (tempo - current_block % tempo)
    next_block = last_epoch_block + tempo
    if next_block <= current_block:
        steps = (current_block - next_block) // tempo + 1
        next_block += steps * tempo
    return next_block


def _humanize_seconds(total_seconds: int) -> str:
    """Render a non-negative whole-second duration, omitting leading zero units."""
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}h")
    if hours or minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def _eta_human_from_decimal(eta_seconds: Decimal) -> str:
    """Round an exact decimal ETA to the nearest second and humanize it."""
    whole_seconds = int(eta_seconds.to_integral_value(rounding=ROUND_HALF_UP))
    return _humanize_seconds(whole_seconds)


def _eta_human_from_value(value: Any) -> str:
    """Best-effort human ETA for rendering matrices with missing ``eta_human``."""
    try:
        eta_seconds = Decimal(str(value))
        whole_seconds = int(eta_seconds.to_integral_value(rounding=ROUND_HALF_UP))
    except (InvalidOperation, OverflowError, TypeError, ValueError):
        return "0s"
    return _humanize_seconds(whole_seconds)


def _validate_block_time(value: Any) -> tuple[float, Decimal]:
    """Validate ``block_time_s`` and return its float and exact Decimal forms."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("block_time_s must be a finite int or float greater than 0")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("block_time_s must be finite")
    if value <= 0:
        raise ValueError("block_time_s must be greater than 0")
    try:
        as_float = float(value)
    except (OverflowError, ValueError):
        raise ValueError("block_time_s must be representable as a finite float") from None
    if not math.isfinite(as_float):
        raise ValueError("block_time_s must be finite")
    return as_float, Decimal(str(value))


def _normalize_subnet(data: Mapping[str, Any], block_time_decimal: Decimal) -> dict[str, Any]:
    """Validate one subnet mapping and return its complete canonical row."""
    netuid_key, netuid_value = _first_present(data, _NETUID_ALIASES)
    if netuid_key is None:
        raise ValueError("subnet is missing required field 'netuid'")
    netuid = _require_int(netuid_value, "netuid", 0, MAX_NETUID)

    spec_key, spec_value = _first_present(data, _SPEC_VERSION_ALIASES)
    if spec_key is None:
        runtime = data.get("runtime", _MISSING)
        if isinstance(runtime, Mapping):
            spec_value = runtime.get("spec_version", _MISSING)
        elif isinstance(runtime, int) and not isinstance(runtime, bool):
            spec_value = runtime
        else:
            spec_value = _MISSING
        if spec_value is _MISSING:
            raise ValueError("subnet is missing required field 'spec_version'")
    spec_version = _require_int(spec_value, "spec_version", 0)

    tempo_key, tempo_value = _first_present(data, _TEMPO_ALIASES)
    if tempo_key is None:
        hyperparameters = data.get("hyperparameters", _MISSING)
        if isinstance(hyperparameters, Mapping):
            tempo_value = hyperparameters.get("tempo", _MISSING)
        else:
            tempo_value = _MISSING
        if tempo_value is _MISSING:
            raise ValueError("subnet is missing required field 'tempo'")
    tempo = _require_int(tempo_value, "tempo", 1, MAX_TEMPO)

    current_key, current_value = _first_present(data, _CURRENT_BLOCK_ALIASES)
    if current_key is None:
        raise ValueError("subnet is missing required field 'current_block'")
    current_block = _require_int(current_value, "current_block", 0)

    last_epoch_key, last_epoch_value = _first_present(data, _LAST_EPOCH_ALIASES)
    if last_epoch_key is None:
        last_epoch_block = None
    else:
        if isinstance(last_epoch_value, Mapping):
            inner_key, inner_value = _first_present(last_epoch_value, _LAST_EPOCH_INNER_KEYS)
            if inner_key is None:
                raise ValueError(
                    "last_epoch_block mapping must contain 'block', 'block_number', "
                    "or 'start_block'"
                )
            last_epoch_value = inner_value
        last_epoch_block = _require_int(last_epoch_value, "last_epoch_block", 0)

    name_key, name_value = _first_present(data, _NAME_ALIASES)
    name = None if name_key is None else _normalize_name(name_value)

    breaking_key, breaking_value = _first_present(data, _BREAKING_ALIASES)
    breaking_changes = (
        0
        if breaking_key is None
        else _normalize_breaking_changes(breaking_value, source=breaking_key)
    )

    flags_key, flags_value = _first_present(data, _RISK_FLAGS_ALIASES)
    risk_flags = set() if flags_key is None else set(_normalize_risk_flags(flags_value))

    target_key, target_value = _first_present(data, _TARGET_SPEC_VERSION_ALIASES)
    target_spec_version = (
        None if target_key is None else _require_int(target_value, "target_spec_version", 0)
    )

    if breaking_changes > 0:
        risk_flags.add(FLAG_BREAKING_CHANGE)
    if target_spec_version is not None and target_spec_version > spec_version:
        risk_flags.add(FLAG_RUNTIME_UPGRADE_PENDING)
    sorted_flags = sorted(risk_flags)

    if breaking_changes > 0:
        risk_level = RISK_CRITICAL
    elif sorted_flags:
        risk_level = RISK_WARNING
    else:
        risk_level = RISK_OK

    next_epoch_block = _next_epoch_block(current_block, tempo, last_epoch_block)
    blocks_until_next_epoch = next_epoch_block - current_block
    eta_decimal = Decimal(blocks_until_next_epoch) * block_time_decimal

    return {
        "netuid": netuid,
        "name": name,
        "spec_version": spec_version,
        "tempo": tempo,
        "current_block": current_block,
        "last_epoch_block": last_epoch_block,
        "next_epoch_block": next_epoch_block,
        "blocks_until_next_epoch": blocks_until_next_epoch,
        "eta_seconds": float(eta_decimal),
        "eta_human": _eta_human_from_decimal(eta_decimal),
        "breaking_changes": breaking_changes,
        "risk_flags": sorted_flags,
        "risk_level": risk_level,
    }


def build_watch_matrix(
    subnets: Iterable[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]],
    *,
    block_time_s: float = 12.0,
) -> dict[str, Any]:
    """Build a deterministic watch matrix from monitored subnet mappings.

    ``subnets`` is either an iterable of subnet mappings or a mapping keyed by
    netuid (plain ints or decimal strings) whose values are subnet mappings.  In
    mapping form, a missing value netuid is filled from the key; a key and value
    netuid that disagree raise ``ValueError``.  Strings, bytes, and non-iterable
    containers are rejected.

    ``block_time_s`` must be a finite int or float greater than zero (``bool`` is
    rejected).  ETAs use ``Decimal(str(block_time_s))`` so fractional block times
    do not accumulate binary float drift.

    Returns a dictionary with exactly ``block_time_s``, ``subnet_count``,
    ``subnets`` (rows sorted ascending by netuid), and ``summary``.  Each row
    contains exactly ``netuid``, ``name``, ``spec_version``, ``tempo``,
    ``current_block``, ``last_epoch_block``, ``next_epoch_block``,
    ``blocks_until_next_epoch``, ``eta_seconds``, ``eta_human``,
    ``breaking_changes``, ``risk_flags``, and ``risk_level``.

    Raises ``ValueError`` for malformed containers, unknown/invalid fields,
    duplicate netuids, or invalid ``block_time_s``.
    """
    block_time_float, block_time_decimal = _validate_block_time(block_time_s)

    prepared: list[Mapping[str, Any]] = []
    if isinstance(subnets, Mapping):
        for key, value in subnets.items():
            if not isinstance(value, Mapping):
                raise ValueError("subnet mapping values must be mappings")
            key_netuid = _parse_netuid_key(key)
            netuid_key, netuid_value = _first_present(value, _NETUID_ALIASES)
            if netuid_key is None:
                item = dict(value)
                item["netuid"] = key_netuid
            else:
                value_netuid = _require_int(netuid_value, "netuid", 0, MAX_NETUID)
                if value_netuid != key_netuid:
                    raise ValueError(
                        f"netuid key {key_netuid} disagrees with value netuid {value_netuid}"
                    )
                item = value
            prepared.append(item)
    elif isinstance(subnets, (str, bytes, bytearray)) or not isinstance(subnets, Iterable):
        raise ValueError(
            "subnets must be an iterable of mappings or a mapping keyed by netuid"
        )
    else:
        for item in subnets:
            if not isinstance(item, Mapping):
                raise ValueError("each subnet must be a mapping")
            prepared.append(item)

    rows_by_netuid: dict[int, dict[str, Any]] = {}
    for item in prepared:
        row = _normalize_subnet(item, block_time_decimal)
        if row["netuid"] in rows_by_netuid:
            raise ValueError(f"duplicate netuid {row['netuid']}")
        rows_by_netuid[row["netuid"]] = row

    rows = [rows_by_netuid[netuid] for netuid in sorted(rows_by_netuid)]

    flag_counts: Counter[str] = Counter()
    for row in rows:
        flag_counts.update(row["risk_flags"])

    summary: dict[str, Any] = {
        "subnet_count": len(rows),
        "breaking_change_subnets": sum(1 for row in rows if row["breaking_changes"] > 0),
        "risk_flag_counts": {flag: flag_counts[flag] for flag in sorted(flag_counts)},
        "spec_versions": sorted({row["spec_version"] for row in rows}),
        "next_epoch_netuid": None,
        "next_epoch_eta_seconds": None,
    }
    if rows:
        next_row = min(rows, key=lambda row: (row["eta_seconds"], row["netuid"]))
        summary["next_epoch_netuid"] = next_row["netuid"]
        summary["next_epoch_eta_seconds"] = next_row["eta_seconds"]

    return {
        "block_time_s": block_time_float,
        "subnet_count": len(rows),
        "subnets": rows,
        "summary": summary,
    }


def _escape_cell(text: str) -> str:
    """Escape backslashes and pipes for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _format_number(value: Any) -> str:
    """Format a number deterministically: no ``.0`` and at most 3 decimals."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value.is_integer():
            return str(int(value))
        text = f"{value:.3f}".rstrip("0").rstrip(".")
        return "0" if text in ("", "-0") else text
    return str(value)


def _is_positive_int(value: Any) -> bool:
    """Return True for a non-bool integer greater than zero."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _next_epoch_sort_key(row: Mapping[str, Any]) -> tuple[Any, Any]:
    """Sort key matching the summary's earliest-ETA/smallest-netuid rule."""
    return row.get("eta_seconds", 0), row.get("netuid", 0)


def format_watch_matrix_markdown(matrix: Mapping[str, Any]) -> str:
    """Render a watch matrix as deterministic Markdown ending in a newline.

    ``matrix`` must be a mapping with a ``"subnets"`` list, normally the result
    of :func:`build_watch_matrix`; anything else raises ``ValueError``.  Rows are
    rendered sorted ascending by netuid without mutating ``matrix``.  Backslashes
    and pipes in text cells are escaped.  An empty ``subnets`` list renders only
    the title, a blank line, and ``_No monitored subnets._``.

    Numbers are rendered without a trailing ``.0`` and with at most three
    decimal places, trimming trailing zeros.
    """
    if not isinstance(matrix, Mapping):
        raise ValueError("matrix must be a mapping")
    subnets = matrix.get("subnets")
    if not isinstance(subnets, list):
        raise ValueError("matrix must contain a 'subnets' list")
    for row in subnets:
        if not isinstance(row, Mapping):
            raise ValueError("each subnet row must be a mapping")
    rows = sorted(subnets, key=lambda row: row.get("netuid", 0))

    lines = ["# Subnet watch matrix", ""]
    if not rows:
        lines.append("_No monitored subnets._")
        return "\n".join(lines) + "\n"

    monitored = matrix.get("subnet_count", len(rows))
    lines.append(
        f"Block time: {_format_number(matrix.get('block_time_s', 0))} s | "
        f"Monitored subnets: {_format_number(monitored)}"
    )
    lines.append("")
    lines.append(
        "| netuid | name | spec_version | tempo | next epoch block | "
        "blocks until epoch | ETA | risk flags |"
    )
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |")

    for row in rows:
        name_value = row.get("name")
        name_text = "-" if name_value is None else _escape_cell(str(name_value))

        flags_value = row.get("risk_flags")
        if not flags_value:
            flags_text = "-"
        elif isinstance(flags_value, str):
            flags_text = _escape_cell(flags_value)
        else:
            flags_text = _escape_cell(", ".join(str(flag) for flag in flags_value))

        eta_human = row.get("eta_human")
        if eta_human is None:
            eta_human = _eta_human_from_value(row.get("eta_seconds", 0))
        eta_text = _escape_cell(
            f"{eta_human} ({_format_number(row.get('eta_seconds', 0))} s)"
        )

        lines.append(
            f"| {_format_number(row.get('netuid', 0))} "
            f"| {name_text} "
            f"| {_format_number(row.get('spec_version', 0))} "
            f"| {_format_number(row.get('tempo', 0))} "
            f"| {_format_number(row.get('next_epoch_block', 0))} "
            f"| {_format_number(row.get('blocks_until_next_epoch', 0))} "
            f"| {eta_text} "
            f"| {flags_text} |"
        )

    summary = matrix.get("summary")
    if not isinstance(summary, Mapping):
        summary = {}
    summary_monitored = summary.get("subnet_count", monitored)
    summary_breaking = summary.get("breaking_change_subnets")
    if summary_breaking is None:
        summary_breaking = sum(
            1 for row in rows if _is_positive_int(row.get("breaking_changes", 0))
        )

    next_netuid = summary.get("next_epoch_netuid")
    next_row = None
    if next_netuid is not None:
        for row in rows:
            if row.get("netuid") == next_netuid:
                next_row = row
                break
    if next_row is None:
        next_row = min(rows, key=_next_epoch_sort_key)
        next_netuid = next_row.get("netuid", 0)

    blocks = next_row.get("blocks_until_next_epoch", 0)
    next_eta_human = next_row.get("eta_human")
    if next_eta_human is None:
        next_eta_value = summary.get("next_epoch_eta_seconds")
        if next_eta_value is None:
            next_eta_value = next_row.get("eta_seconds", 0)
        next_eta_human = _eta_human_from_value(next_eta_value)

    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Subnets monitored: {_format_number(summary_monitored)}")
    lines.append(f"- Subnets with breaking changes: {_format_number(summary_breaking)}")
    lines.append(
        f"- Next epoch: netuid {_format_number(next_netuid)} in "
        f"{_format_number(blocks)} blocks ({_escape_cell(str(next_eta_human))})"
    )
    return "\n".join(lines) + "\n"