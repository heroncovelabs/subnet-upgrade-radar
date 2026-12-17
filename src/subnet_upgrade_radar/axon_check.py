"""Offline validation of announced axon endpoints (IP, port, scheme).

Each axon is a mapping with the keys:

* ``ip`` (required): IPv4/IPv6 address as a string, or as an integer as
  stored on-chain.
* ``port`` (required): integer in ``1..65535``.
* ``hotkey`` (optional): identifier echoed back in findings.
* ``scheme`` or ``url`` (optional): used to detect plaintext ``http``.
* ``public`` (optional, default ``True``): whether the axon is announced
  publicly; private addresses are only flagged for public announcements.

Findings never echo raw URLs or arbitrary input values, so credentials
embedded in an endpoint (``http://user:pass@host``) are not leaked.
"""
from __future__ import annotations

import ipaddress
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

MIN_PORT = 1
MAX_PORT = 65535

# rule_id -> (severity, message template)
_RULES: dict[str, tuple[str, str]] = {
    "AXN000": ("error", "Malformed axon entry: {reason}."),
    "AXN001": ("error", "Public axon announces a non-routable {kind} address."),
    "AXN002": ("warning", "Axon endpoint uses plaintext HTTP; use HTTPS."),
    "AXN003": ("error", "Invalid port: {reason}."),
    "AXN004": ("error", "Duplicate endpoint, already announced by axon #{first}."),
}


@dataclass(frozen=True)
class AxonFinding:
    """A single problem detected in an axon announcement.

    ``index`` is the position of the axon in the input; ``endpoint`` is the
    normalized ``ip:port`` (``None`` when the IP or port is invalid).
    """

    rule_id: str
    severity: str  # "error" | "warning"
    index: int
    hotkey: str | None
    endpoint: str | None
    message: str


def _finding(
    rule_id: str,
    index: int,
    hotkey: str | None,
    endpoint: str | None,
    **fmt: object,
) -> AxonFinding:
    severity, template = _RULES[rule_id]
    return AxonFinding(
        rule_id=rule_id,
        severity=severity,
        index=index,
        hotkey=hotkey,
        endpoint=endpoint,
        message=template.format(**fmt),
    )


def _parse_ip(
    value: object,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().strip("[]")
    elif not isinstance(value, int):
        return None
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _non_routable_kind(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    checks = (
        ("loopback", ip.is_loopback),
        ("unspecified", ip.is_unspecified),
        ("link-local", ip.is_link_local),
        ("multicast", ip.is_multicast),
        ("private", ip.is_private),
        ("reserved", ip.is_reserved),
    )
    for kind, matched in checks:
        if matched:
            return kind
    return None


def _port_error(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return "port must be an integer"
    if not MIN_PORT <= value <= MAX_PORT:
        return f"port must be between {MIN_PORT} and {MAX_PORT}"
    return None


def _uses_plain_http(axon: Mapping[object, object]) -> bool:
    scheme = axon.get("scheme")
    if not isinstance(scheme, str):
        url = axon.get("url")
        if not isinstance(url, str):
            return False
        try:
            scheme = urlsplit(url.strip()).scheme
        except ValueError:
            return False
    return scheme.strip().lower() == "http"


def _format_endpoint(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address, port: int
) -> str:
    host = f"[{ip.compressed}]" if ip.version == 6 else ip.compressed
    return f"{host}:{port}"


def validate_axon_configs(axons: Iterable[object] | None) -> list[AxonFinding]:
    """Validate axon announcements and return findings.

    Checks, per axon: malformed entries (AXN000), non-routable
    private/loopback/RFC1918 addresses on public announcements (AXN001),
    plaintext HTTP endpoints (AXN002), invalid ports (AXN003) and
    duplicate ``ip:port`` collisions (AXN004, reported on every repeat).

    ``None`` is treated as no axons. Findings are sorted by
    ``(index, rule_id)`` so output is deterministic for a given input.
    Raises ``TypeError`` if ``axons`` is not an iterable of entries.
    """
    if axons is None:
        return []
    if isinstance(axons, (str, bytes, Mapping)) or not isinstance(axons, Iterable):
        raise TypeError("axons must be an iterable of axon mappings")

    findings: list[AxonFinding] = []
    seen: dict[str, int] = {}

    for index, axon in enumerate(axons):
        if not isinstance(axon, Mapping):
            findings.append(
                _finding("AXN000", index, None, None, reason="expected a mapping")
            )
            continue

        raw_hotkey = axon.get("hotkey")
        hotkey = raw_hotkey if isinstance(raw_hotkey, str) else None

        ip = _parse_ip(axon.get("ip"))
        if ip is None:
            findings.append(
                _finding(
                    "AXN000", index, hotkey, None, reason="missing or invalid ip"
                )
            )

        port = axon.get("port")
        port_error = _port_error(port)
        if port_error is not None:
            findings.append(
                _finding("AXN003", index, hotkey, None, reason=port_error)
            )

        endpoint = (
            _format_endpoint(ip, port)
            if ip is not None and port_error is None and isinstance(port, int)
            else None
        )

        if ip is not None and axon.get("public", True) is not False:
            kind = _non_routable_kind(ip)
            if kind is not None:
                findings.append(_finding("AXN001", index, hotkey, endpoint, kind=kind))

        if _uses_plain_http(axon):
            findings.append(_finding("AXN002", index, hotkey, endpoint))

        if endpoint is not None:
            first = seen.setdefault(endpoint, index)
            if first != index:
                findings.append(
                    _finding("AXN004", index, hotkey, endpoint, first=first)
                )

    findings.sort(key=lambda f: (f.index, f.rule_id))
    return findings
