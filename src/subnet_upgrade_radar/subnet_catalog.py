"""Deterministic, validated subnet catalog: merge, filter, and render as Markdown (stdlib only)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Union

MAX_NETUID = 65535

CatalogInput = Union["SubnetEntry", Mapping[str, Any]]


def _validate_netuid(netuid: Any) -> int:
    if isinstance(netuid, bool) or not isinstance(netuid, int):
        raise ValueError(f"netuid must be an integer, got {type(netuid).__name__}")
    if not 0 <= netuid <= MAX_NETUID:
        raise ValueError(f"netuid must be between 0 and {MAX_NETUID}")
    return netuid


def _validate_text(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{context} must be a non-empty string")
    if any(not char.isprintable() for char in text):
        raise ValueError(f"{context} must not contain control characters")
    return text


def _normalize_capability(capability: Any) -> str:
    return _validate_text(capability, "capability").lower()


def _normalize_capabilities(capabilities: Any) -> tuple[str, ...]:
    if isinstance(capabilities, (str, bytes)) or not isinstance(capabilities, Iterable):
        raise ValueError("capabilities must be an iterable of strings")
    return tuple(sorted({_normalize_capability(capability) for capability in capabilities}))


@dataclass(frozen=True)
class SubnetEntry:
    """A single subnet catalog record.

    ``name`` is stripped; ``capabilities`` are stripped, lower-cased, de-duplicated and sorted,
    so equal inputs always produce equal (and equally ordered) entries.
    """

    netuid: int
    name: str
    capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "netuid", _validate_netuid(self.netuid))
        object.__setattr__(self, "name", _validate_text(self.name, f"subnet {self.netuid} name"))
        object.__setattr__(self, "capabilities", _normalize_capabilities(self.capabilities))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SubnetEntry":
        """Build an entry from a mapping with ``netuid``, ``name`` and optional ``capabilities``."""
        if not isinstance(data, Mapping):
            raise ValueError(f"catalog entry must be a mapping, got {type(data).__name__}")
        missing = [key for key in ("netuid", "name") if key not in data]
        if missing:
            raise ValueError(f"catalog entry is missing required keys: {', '.join(missing)}")
        return cls(
            netuid=data["netuid"],
            name=data["name"],
            capabilities=data.get("capabilities", ()),
        )


def _coerce(entry: Any) -> SubnetEntry:
    if isinstance(entry, SubnetEntry):
        return entry
    return SubnetEntry.from_mapping(entry)


def merge_catalog_entries(entries: Iterable[CatalogInput]) -> list[SubnetEntry]:
    """Validate and merge catalog entries, returning one entry per netuid sorted by netuid.

    Entries may be ``SubnetEntry`` instances or mappings. Entries sharing a netuid must agree on
    ``name`` (otherwise ``ValueError``); their capabilities are unioned.
    """
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise ValueError("entries must be an iterable of SubnetEntry objects or mappings")
    merged: dict[int, SubnetEntry] = {}
    for entry in map(_coerce, entries):
        existing = merged.get(entry.netuid)
        if existing is None:
            merged[entry.netuid] = entry
            continue
        if existing.name != entry.name:
            raise ValueError(f"conflicting names for netuid {entry.netuid}")
        merged[entry.netuid] = SubnetEntry(
            entry.netuid, entry.name, existing.capabilities + entry.capabilities
        )
    return [merged[netuid] for netuid in sorted(merged)]


def filter_by_capability(entries: Iterable[CatalogInput], capability: str) -> list[SubnetEntry]:
    """Return merged entries (sorted by netuid) that advertise ``capability`` (case-insensitive)."""
    wanted = _normalize_capability(capability)
    return [entry for entry in merge_catalog_entries(entries) if wanted in entry.capabilities]


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_catalog_markdown(entries: Iterable[CatalogInput]) -> str:
    """Render merged entries as a Markdown table sorted by netuid, ending with a newline."""
    merged = merge_catalog_entries(entries)
    lines = ["# Subnet catalog", ""]
    if not merged:
        lines.append("_No subnets._")
        return "\n".join(lines) + "\n"
    lines += ["| netuid | name | capabilities |", "| ---: | --- | --- |"]
    for entry in merged:
        capabilities = ", ".join(entry.capabilities) or "-"
        lines.append(f"| {entry.netuid} | {_escape_cell(entry.name)} | {_escape_cell(capabilities)} |")
    return "\n".join(lines) + "\n"
