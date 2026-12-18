"""Worst-case block weight, irreversibility, and backup analysis for storage migrations.

Pure stdlib and deterministic: the same input always yields the same output.

Each migration is a mapping with these keys:

- ``name`` (str, required, non-empty, unique across the list)
- ``items`` (int >= 0, default 0): storage entries the migration iterates over
- ``reads_per_item`` (int >= 0, default 1)
- ``writes_per_item`` (int >= 0, default 1)
- ``read_weight`` (int >= 0, default ``DEFAULT_READ_WEIGHT``)
- ``write_weight`` (int >= 0, default ``DEFAULT_WRITE_WEIGHT``)
- ``base_weight`` (int >= 0, default 0): fixed weight independent of item count
- ``reversible`` (bool, default True)
- ``drops_data`` (bool, default False): deletes or truncates existing storage
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

DEFAULT_READ_WEIGHT = 25_000_000
DEFAULT_WRITE_WEIGHT = 100_000_000
BLOCK_WEIGHT_LIMIT = 2_000_000_000_000

_INT_FIELDS: dict[str, int] = {
    "items": 0,
    "reads_per_item": 1,
    "writes_per_item": 1,
    "read_weight": DEFAULT_READ_WEIGHT,
    "write_weight": DEFAULT_WRITE_WEIGHT,
    "base_weight": 0,
}


def _require_int(name: str, field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"migration {name!r}: {field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"migration {name!r}: {field} must be >= 0, got {value}")
    return value


def _analyze_one(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("each migration must be a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("migration 'name' must be a non-empty string")

    values = {f: _require_int(name, f, raw.get(f, default)) for f, default in _INT_FIELDS.items()}
    reversible = raw.get("reversible", True)
    drops_data = raw.get("drops_data", False)
    if not isinstance(reversible, bool) or not isinstance(drops_data, bool):
        raise ValueError(f"migration {name!r}: reversible and drops_data must be bool")

    per_item = (
        values["reads_per_item"] * values["read_weight"]
        + values["writes_per_item"] * values["write_weight"]
    )
    worst_case = values["base_weight"] + values["items"] * per_item
    # Reversibility: a migration is irreversible if it is flagged so or destroys data.
    irreversible = (not reversible) or drops_data
    exceeds_block = worst_case > BLOCK_WEIGHT_LIMIT

    return {
        "name": name,
        "items": values["items"],
        "worst_case_weight": worst_case,
        "exceeds_block_limit": exceeds_block,
        "irreversible": irreversible,
        "writes_storage": values["items"] > 0 and values["writes_per_item"] > 0,
    }


def _prerequisites(results: Iterable[Mapping[str, Any]]) -> list[str]:
    steps: set[str] = set()
    for r in results:
        name = r["name"]
        if r["irreversible"]:
            steps.add(f"Export a full state snapshot before irreversible migration {name}.")
        elif r["writes_storage"]:
            steps.add(f"Snapshot affected storage before migration {name}.")
        if r["exceeds_block_limit"]:
            steps.add(f"Split migration {name} across multiple blocks; it exceeds the block weight limit.")
    return sorted(steps)


def analyze_storage_migrations(migrations: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Estimate worst-case weight, irreversibility, and backup prerequisites.

    Returns a dict with per-migration ``results`` (in input order), totals,
    the list of ``irreversible`` migration names, and sorted ``backup_prerequisites``.
    Raises ``ValueError`` on malformed input or duplicate names.
    """
    if isinstance(migrations, Mapping) or isinstance(migrations, (str, bytes)):
        raise ValueError("migrations must be a sequence of mappings")
    items = list(migrations)
    results = [_analyze_one(m) for m in items]

    seen: set[str] = set()
    for r in results:
        if r["name"] in seen:
            raise ValueError(f"duplicate migration name {r['name']!r}")
        seen.add(r["name"])

    total = sum(r["worst_case_weight"] for r in results)
    peak = max(results, key=lambda r: r["worst_case_weight"], default=None)
    return {
        "migration_count": len(results),
        "results": results,
        "total_worst_case_weight": total,
        "peak_migration": peak["name"] if peak else None,
        "peak_worst_case_weight": peak["worst_case_weight"] if peak else 0,
        "block_weight_limit": BLOCK_WEIGHT_LIMIT,
        "exceeds_block_limit": [r["name"] for r in results if r["exceeds_block_limit"]],
        "irreversible": [r["name"] for r in results if r["irreversible"]],
        "backup_required": any(r["irreversible"] or r["writes_storage"] for r in results),
        "backup_prerequisites": _prerequisites(results),
    }
