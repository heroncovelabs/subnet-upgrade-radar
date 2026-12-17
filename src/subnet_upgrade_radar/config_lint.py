"""Offline linting of subnet operator configs (stdlib only, no network calls).

Expected config shape (all keys optional; missing required ones are reported)::

    {
        "netuid": 1,
        "tempo": 360,
        "hyperparameters": {"tempo": 360},
        "rpc_url": "wss://entrypoint-finney.opentensor.ai:443",
        "rpc_endpoints": ["wss://backup.example:443"],
        ...
    }

Secret-looking fields are reported by path only; their values are never echoed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping
from urllib.parse import urlsplit

NETUID_MAX = 65535  # netuids are u16 on-chain
TEMPO_MAX = 65535  # tempo is u16 on-chain
MIN_RPC_ENDPOINTS = 2

INSECURE_DEFAULT_PORTS: Mapping[int, str] = {
    9933: "default Substrate HTTP RPC port",
    9944: "default Substrate WebSocket RPC port",
    9615: "default Substrate Prometheus port",
    30333: "default Substrate p2p port",
}
SECRET_KEY_MARKERS = (
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "private_key", "mnemonic", "seed", "credential",
)
SECRET_REFERENCE_PREFIXES = ("${", "env:", "file:", "vault:")

_SEVERITY_RANK = {"error": 0, "warning": 1}


@dataclass(frozen=True)
class ConfigIssue:
    """A single lint finding; ``message`` never contains secret values."""

    code: str  # e.g. "netuid_out_of_range", "plaintext_secret"
    severity: str  # "error" | "warning"
    path: str  # dotted path to the offending field, "" for the whole config
    message: str


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_netuid(config: Mapping[str, Any]) -> list[ConfigIssue]:
    if "netuid" not in config:
        return [ConfigIssue("netuid_missing", "error", "netuid", "netuid is required.")]
    netuid = config["netuid"]
    if not _is_int(netuid):
        return [ConfigIssue("netuid_invalid", "error", "netuid", "netuid must be an integer.")]
    if not 0 <= netuid <= NETUID_MAX:
        return [ConfigIssue(
            "netuid_out_of_range", "error", "netuid",
            f"netuid {netuid} is outside the valid range 0..{NETUID_MAX}.",
        )]
    return []


def _tempo_issues(tempo: Any, path: str) -> list[ConfigIssue]:
    if not _is_int(tempo):
        return [ConfigIssue("tempo_invalid", "error", path, f"{path} must be an integer.")]
    if not 1 <= tempo <= TEMPO_MAX:
        return [ConfigIssue(
            "tempo_out_of_range", "error", path,
            f"{path} {tempo} is outside the valid range 1..{TEMPO_MAX}.",
        )]
    return []


def _check_tempo(config: Mapping[str, Any]) -> list[ConfigIssue]:
    hyperparameters = config.get("hyperparameters")
    nested_present = isinstance(hyperparameters, Mapping) and "tempo" in hyperparameters
    if "tempo" not in config and not nested_present:
        return [ConfigIssue("tempo_missing", "error", "tempo", "tempo is required.")]
    issues: list[ConfigIssue] = []
    if "tempo" in config:
        issues += _tempo_issues(config["tempo"], "tempo")
    if nested_present:
        issues += _tempo_issues(hyperparameters["tempo"], "hyperparameters.tempo")
        if not issues and "tempo" in config and config["tempo"] != hyperparameters["tempo"]:
            issues.append(ConfigIssue(
                "tempo_mismatch", "error", "hyperparameters.tempo",
                f"hyperparameters.tempo {hyperparameters['tempo']} does not match "
                f"tempo {config['tempo']}.",
            ))
    return issues


def _rpc_endpoints(config: Mapping[str, Any]) -> tuple[list[tuple[str, str]], list[ConfigIssue]]:
    """Collect (path, url) pairs from ``rpc_url`` and ``rpc_endpoints``."""
    endpoints: list[tuple[str, str]] = []
    issues: list[ConfigIssue] = []
    if "rpc_url" in config:
        if isinstance(config["rpc_url"], str) and config["rpc_url"].strip():
            endpoints.append(("rpc_url", config["rpc_url"].strip()))
        else:
            issues.append(ConfigIssue(
                "rpc_endpoint_invalid", "error", "rpc_url", "rpc_url must be a non-empty string.",
            ))
    if "rpc_endpoints" in config:
        raw = config["rpc_endpoints"]
        if not isinstance(raw, (list, tuple)):
            issues.append(ConfigIssue(
                "rpc_endpoint_invalid", "error", "rpc_endpoints",
                "rpc_endpoints must be a list of URL strings.",
            ))
            raw = []
        for index, url in enumerate(raw):
            path = f"rpc_endpoints[{index}]"
            if isinstance(url, str) and url.strip():
                endpoints.append((path, url.strip()))
            else:
                issues.append(ConfigIssue(
                    "rpc_endpoint_invalid", "error", path, f"{path} must be a non-empty string.",
                ))
    return endpoints, issues


def _check_rpc(config: Mapping[str, Any]) -> list[ConfigIssue]:
    endpoints, issues = _rpc_endpoints(config)
    distinct = {url for _, url in endpoints}
    if not distinct:
        issues.append(ConfigIssue(
            "rpc_missing", "error", "rpc_endpoints", "No RPC endpoint is configured.",
        ))
    elif len(distinct) < MIN_RPC_ENDPOINTS:
        issues.append(ConfigIssue(
            "rpc_failover_missing", "warning", "rpc_endpoints",
            f"Only {len(distinct)} distinct RPC endpoint configured; "
            f"at least {MIN_RPC_ENDPOINTS} are needed for failover.",
        ))
    for path, url in endpoints:
        try:
            port = urlsplit(url).port
        except ValueError:
            issues.append(ConfigIssue(
                "rpc_endpoint_invalid", "error", path, f"{path} has an invalid port.",
            ))
            continue
        if port in INSECURE_DEFAULT_PORTS:
            issues.append(_port_issue(path, port))
    return issues


def _port_issue(path: str, port: int) -> ConfigIssue:
    return ConfigIssue(
        "insecure_default_port", "warning", path,
        f"{path} uses port {port} ({INSECURE_DEFAULT_PORTS[port]}); "
        "expose it behind TLS on a non-default port.",
    )


def _check_port_fields(config: Mapping[str, Any]) -> list[ConfigIssue]:
    """Flag top-level ``port`` / ``*_port`` integer fields set to well-known defaults."""
    return [
        _port_issue(key, value)
        for key, value in config.items()
        if isinstance(key, str) and (key == "port" or key.endswith("_port"))
        and _is_int(value) and value in INSECURE_DEFAULT_PORTS
    ]


def _is_secret_key(key: str) -> bool:
    lowered = key.lower().replace("-", "_")
    return any(marker in lowered for marker in SECRET_KEY_MARKERS)


def _walk(value: Any, path: str, seen: set[int]) -> Iterator[tuple[str, Any, Any]]:
    """Yield (path, key, value) for every mapping entry, tolerating cycles."""
    if isinstance(value, Mapping):
        if id(value) in seen:
            return
        seen.add(id(value))
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            yield child_path, key, child
            yield from _walk(child, child_path, seen)
    elif isinstance(value, (list, tuple)):
        if id(value) in seen:
            return
        seen.add(id(value))
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]", seen)


def _check_secrets(config: Mapping[str, Any]) -> list[ConfigIssue]:
    issues: list[ConfigIssue] = []
    for path, key, value in _walk(config, "", set()):
        if not isinstance(key, str) or not _is_secret_key(key):
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        if value.strip().startswith(SECRET_REFERENCE_PREFIXES):
            continue
        issues.append(ConfigIssue(
            "plaintext_secret", "error", path,
            f"{path} holds a plaintext secret; reference it via an environment "
            "variable or secret store instead (value redacted).",
        ))
    return issues


def lint_subnet_config(config: Mapping[str, Any]) -> list[ConfigIssue]:
    """Lint a subnet config mapping and return issues sorted deterministically.

    Checks netuid bounds, tempo validity and consistency, RPC failover coverage,
    well-known default ports, and plaintext secret fields. Never raises for
    malformed input and never includes secret values in any message.
    """
    if not isinstance(config, Mapping):
        return [ConfigIssue("config_invalid", "error", "", "Config must be a mapping.")]
    issues = (
        _check_netuid(config)
        + _check_tempo(config)
        + _check_rpc(config)
        + _check_port_fields(config)
        + _check_secrets(config)
    )
    return sorted(
        set(issues),
        key=lambda issue: (_SEVERITY_RANK[issue.severity], issue.path, issue.code, issue.message),
    )
