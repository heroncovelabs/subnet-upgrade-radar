"""Compose per-subnet MCP tool manifests into one collision-safe Bittensor MCP hub (stdlib only).

A manifest describes the MCP tools one subnet exposes::

    {"netuid": 1, "subnet": "apex", "tools": [
        {"name": "generate", "description": "...", "inputSchema": {"type": "object", ...}}
    ]}

Unknown manifest and tool fields (endpoints, headers, API keys, ...) are ignored, so they
never reach the exported hub; scalar values stored under secret-looking schema keys are
redacted. Error messages name manifests and tools by position or name, never by value.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

MAX_NETUID = 65535  # netuids are u16 on Subtensor
TOOL_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(
    r"(secret|token|password|passwd|api[_-]?key|private[_-]?key|mnemonic|seed|authorization|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE_FIELDS = ("default", "examples", "example", "const", "enum")
_DEFAULT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


@dataclass(frozen=True)
class McpToolSpec:
    """One MCP tool offered by a subnet, namespaced by its netuid for hub composition."""

    netuid: int
    subnet: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(_DEFAULT_SCHEMA), hash=False)

    @property
    def qualified_name(self) -> str:
        """Hub-unique tool name, e.g. ``sn1_generate``."""
        return f"sn{self.netuid}_{self.name}"

    def to_mcp_dict(self) -> dict[str, Any]:
        """Render the tool as an MCP ``tools/list`` entry."""
        return {
            "name": self.qualified_name,
            "description": f"[SN{self.netuid} {self.subnet}] {self.description}".rstrip(),
            "inputSchema": copy.deepcopy(self.input_schema),
        }


def _sanitize(value: Any, key: str = "") -> Any:
    """Deep-copy a JSON-like schema, redacting values that could carry secrets.

    Scalars under secret-looking keys become ``[REDACTED]``; a sub-schema under a
    secret-looking key keeps its structure but drops example/default-style values.
    """
    secret = bool(_SECRET_KEY.search(key))
    if isinstance(value, Mapping):
        cleaned = {}
        for child_key, child in value.items():
            if not isinstance(child_key, str):
                raise ValueError("schema keys must be strings")
            if secret and child_key in _SECRET_VALUE_FIELDS:
                continue
            cleaned[child_key] = _sanitize(child, child_key)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, key) for item in value]
    if secret and value is not None:
        return REDACTED
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("schema values must be JSON-serializable")


def _netuid(manifest: Mapping[str, Any], context: str) -> int:
    netuid = manifest.get("netuid")
    if isinstance(netuid, bool) or not isinstance(netuid, int) or not 0 <= netuid <= MAX_NETUID:
        raise ValueError(f"{context} must have an integer netuid between 0 and {MAX_NETUID}")
    return netuid


def _tool(raw: Any, netuid: int, subnet: str, context: str) -> McpToolSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name or not TOOL_NAME_PATTERN.fullmatch(f"sn{netuid}_{name}"):
        raise ValueError(
            f"{context} must have a name of letters, digits, '_' or '-' that stays within "
            "64 characters once prefixed with sn<netuid>_"
        )
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"{context} ({name}) description must be a string")
    schema = raw.get("inputSchema", raw.get("input_schema"))
    if schema is None:
        schema = _DEFAULT_SCHEMA
    if not isinstance(schema, Mapping) or schema.get("type", "object") != "object":
        raise ValueError(f"{context} ({name}) inputSchema must be an object schema mapping")
    try:
        clean_schema = _sanitize(schema)
    except (ValueError, RecursionError):
        raise ValueError(f"{context} ({name}) inputSchema must be JSON-serializable") from None
    clean_schema.setdefault("type", "object")
    return McpToolSpec(netuid, subnet, name, description.strip(), clean_schema)


def load_subnet_tool_registry(manifests: Iterable[Mapping[str, Any]]) -> list[McpToolSpec]:
    """Validate subnet MCP manifests and flatten them into a registry sorted by (netuid, name).

    Each manifest needs an integer ``netuid`` (0-65535) and a ``tools`` list; ``subnet``
    defaults to ``sn<netuid>``. Tool ``inputSchema`` (or ``input_schema``) defaults to an
    empty object schema. Raises ``ValueError`` on malformed input; duplicates are kept so
    :func:`detect_tool_name_collisions` can report them.
    """
    if isinstance(manifests, (str, bytes, Mapping)) or not isinstance(manifests, Iterable):
        raise ValueError("manifests must be an iterable of manifest mappings")
    registry: list[McpToolSpec] = []
    for index, manifest in enumerate(manifests):
        context = f"manifest #{index}"
        if not isinstance(manifest, Mapping):
            raise ValueError(f"{context} must be a mapping")
        netuid = _netuid(manifest, context)
        subnet = manifest.get("subnet", f"sn{netuid}")
        if not isinstance(subnet, str) or not subnet.strip():
            raise ValueError(f"{context} subnet must be a non-empty string")
        tools = manifest.get("tools", [])
        if not isinstance(tools, list):
            raise ValueError(f"{context} tools must be a list")
        registry.extend(
            _tool(raw, netuid, subnet.strip(), f"{context} tool #{position}")
            for position, raw in enumerate(tools)
        )
    return sorted(
        registry,
        key=lambda spec: (
            spec.netuid,
            spec.name,
            spec.subnet,
            spec.description,
            json.dumps(spec.input_schema, sort_keys=True),
        ),
    )


def _specs(registry: Iterable[McpToolSpec]) -> list[McpToolSpec]:
    specs = list(registry)
    if not all(isinstance(spec, McpToolSpec) for spec in specs):
        raise TypeError("registry must contain only McpToolSpec instances")
    return specs


def detect_tool_name_collisions(registry: Iterable[McpToolSpec]) -> dict[str, list[int]]:
    """Map each tool name offered more than once to the sorted netuids offering it.

    A netuid listed twice means the subnet declares the same tool twice, which would
    also collide after namespacing. Keys are sorted; an empty dict means no collisions.
    """
    owners: dict[str, list[int]] = {}
    for spec in _specs(registry):
        owners.setdefault(spec.name, []).append(spec.netuid)
    return {name: sorted(netuids) for name, netuids in sorted(owners.items()) if len(netuids) > 1}


def export_mcp_tools_json(registry: Iterable[McpToolSpec]) -> str:
    """Serialize the registry as a deterministic MCP ``{"tools": [...]}`` JSON document.

    Tools are exposed under their netuid-qualified names, so identical names on different
    subnets coexist. Raises ``ValueError`` if a subnet declares the same tool twice.
    """
    specs = sorted(_specs(registry), key=lambda spec: (spec.netuid, spec.name))
    duplicates = sorted(
        {spec.qualified_name for spec, nxt in zip(specs, specs[1:]) if spec.qualified_name == nxt.qualified_name}
    )
    if duplicates:
        raise ValueError(f"duplicate tools within a subnet: {', '.join(duplicates)}")
    return json.dumps({"tools": [spec.to_mcp_dict() for spec in specs]}, indent=2, sort_keys=True)
