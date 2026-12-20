"""Audit an injected axon endpoint inventory for health-audit defects (stdlib only).

Each audit record is a mapping describing one axon endpoint announcement::

    {
        "hotkey": "5F...",             # required, non-empty str
        "ip": "203.0.113.7",           # required, IPv4/IPv6 str or on-chain int
        "port": 8091,                  # required, int in 1..65535
        "netuid": 7,                   # optional, non-negative int
        "healthProbe": True,           # optional probe declaration (see below)
    }

The inventory is *injected*: nothing here performs I/O, opens sockets or reads
clocks, so equal inputs always produce equal findings.

:func:`auditAxonEndpointHealth` returns one :class:`EndpointFinding` per
problem, ordered by input index and then by rule id:

* :data:`RULE_MISCONFIGURED` -- the record is malformed: it is not a mapping,
  its ``hotkey`` is missing or blank, its ``ip`` does not parse, or its
  ``port`` is not an integer in ``1..65535``. A record may carry several
  such defects; each one is reported as its own finding.
* :data:`RULE_PORT_COLLISION` -- the normalized ``ip:port`` endpoint was
  already announced by an earlier, well-formed record in the inventory. The
  first announcement is authoritative; every later repeat is flagged and
  names the index of the first announcement.
* :data:`RULE_MISSING_HEALTH_PROBE` -- the record declares no health probe
  (``healthProbe`` / ``health_probe`` absent or ``None``) or a probe that is
  false, blank or otherwise unusable.

Addresses are normalized before comparison, so ``" 8.8.8.8 "``, ``134744072``
and ``"8.8.8.8"`` all name the same endpoint, as do ``"2001:db8:0:0::1"`` and
``"[2001:DB8::1]"``. IPv6 endpoints are reported bracketed (``[addr]:port``).

Findings echo only the normalized endpoint, the hotkey and structural
reasons; raw values, URLs and free-form text from the input are never copied
into a message, so credentials embedded in an endpoint are not leaked.

Malformed records produce findings rather than exceptions; only a non-iterable
top-level argument (or a bare string, bytes or mapping passed where the
inventory belongs) raises ``TypeError``.
"""
from __future__ import annotations

import ipaddress
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "EndpointFinding",
    "MAX_PORT",
    "MIN_PORT",
    "RULE_MISCONFIGURED",
    "RULE_MISSING_HEALTH_PROBE",
    "RULE_PORT_COLLISION",
    "RULES",
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "auditAxonEndpointHealth",
    "audit_axon_endpoint_health",
]

#: Lowest valid TCP/UDP port number.
MIN_PORT = 1
#: Highest valid TCP/UDP port number.
MAX_PORT = 65535

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"

#: Rule id for a malformed record (bad hotkey, address or port).
RULE_MISCONFIGURED = "AEH000"
#: Rule id for an endpoint already announced by an earlier record.
RULE_PORT_COLLISION = "AEH001"
#: Rule id for an endpoint without a usable health probe.
RULE_MISSING_HEALTH_PROBE = "AEH002"

# rule_id -> (severity, message template)
RULES: dict[str, tuple[str, str]] = {
    RULE_MISCONFIGURED: (
        SEVERITY_ERROR,
        "Malformed axon endpoint record: {reason}.",
    ),
    RULE_PORT_COLLISION: (
        SEVERITY_ERROR,
        "Port collision: endpoint {endpoint} is already announced by record #{first}.",
    ),
    RULE_MISSING_HEALTH_PROBE: (
        SEVERITY_WARNING,
        "Axon endpoint is missing a usable health probe.",
    ),
}

_PROBE_KEYS: tuple[str, ...] = ("healthProbe", "health_probe")
_PROBE_FLAG_KEYS: tuple[str, ...] = ("healthProbeEnabled", "health_probe_enabled")


@dataclass(frozen=True)
class EndpointFinding:
    """A single problem detected in an axon endpoint inventory record.

    Attributes:
        rule_id: One of the keys in :data:`RULES`.
        severity: ``"error"`` or ``"warning"``.
        index: Position of the offending record in the audited inventory.
        hotkey: The record's trimmed hotkey, or ``None`` when it has none.
        endpoint: Normalized ``ip:port`` of the record (IPv6 bracketed), or
            ``None`` when the address or port is unusable.
        message: Deterministic, human-readable description.
        related_index: For a port collision, the index of the first record
            that announced the endpoint; ``None`` otherwise.
    """

    rule_id: str
    severity: str
    index: int
    hotkey: str | None
    endpoint: str | None
    message: str
    related_index: int | None = field(default=None)

    @property
    def rule(self) -> str:
        """Alias of ``rule_id``."""
        return self.rule_id

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-serialisable mapping of the finding."""
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "index": self.index,
            "hotkey": self.hotkey,
            "endpoint": self.endpoint,
            "message": self.message,
            "related_index": self.related_index,
        }

    def to_json(self) -> str:
        """Return the finding as canonical JSON (sorted keys, no whitespace)."""
        return json.dumps(self.to_dict(), sort_keys=True)


def _finding(
    rule_id: str,
    index: int,
    hotkey: str | None,
    endpoint: str | None,
    *,
    related_index: int | None = None,
    **fmt: object,
) -> EndpointFinding:
    severity, template = RULES[rule_id]
    fields: dict[str, object] = {"endpoint": endpoint, **fmt}
    return EndpointFinding(
        rule_id=rule_id,
        severity=severity,
        index=index,
        hotkey=hotkey,
        endpoint=endpoint,
        message=template.format(**fields),
        related_index=related_index,
    )


def _parse_ip(value: object) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return the parsed address, or ``None`` for anything that is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().strip("[]").strip()
    elif not isinstance(value, int):
        return None
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _port_error(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return "port must be an integer"
    if not MIN_PORT <= value <= MAX_PORT:
        return f"port must be between {MIN_PORT} and {MAX_PORT}"
    return None


def _format_endpoint(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address, port: int
) -> str:
    host = f"[{ip.compressed}]" if ip.version == 6 else ip.compressed
    return f"{host}:{port}"


def _hotkey_of(record: Mapping[object, object]) -> str | None:
    raw = record.get("hotkey")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _probe_value_usable(value: object) -> bool:
    """True when a declared probe value describes a usable health probe."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value)
    return False


def _has_health_probe(record: Mapping[object, object]) -> bool:
    """True when the record declares a usable health probe.

    A probe is usable when ``healthProbe`` / ``health_probe`` is ``True``, a
    non-blank string (a probe path or URL), or a non-empty mapping, or when
    one of the explicit ``healthProbeEnabled`` / ``health_probe_enabled``
    flags is ``True``.  Everything else -- absent, ``None``, false, blank, an
    empty collection or a bare number -- counts as missing.
    """
    for key in _PROBE_FLAG_KEYS:
        flag = record.get(key)
        if isinstance(flag, bool) and flag:
            return True
    for key in _PROBE_KEYS:
        if key not in record:
            continue
        if _probe_value_usable(record.get(key)):
            return True
    return False


def _audit_record(
    index: int,
    record: object,
    seen: dict[str, int],
) -> list[EndpointFinding]:
    """Audit one inventory record and return its findings."""
    if not isinstance(record, Mapping):
        return [
            _finding(
                RULE_MISCONFIGURED, index, None, None, reason="expected a mapping"
            )
        ]

    findings: list[EndpointFinding] = []
    hotkey = _hotkey_of(record)
    if hotkey is None:
        findings.append(
            _finding(
                RULE_MISCONFIGURED,
                index,
                None,
                None,
                reason="missing or invalid hotkey",
            )
        )

    ip = _parse_ip(record.get("ip"))
    if ip is None:
        findings.append(
            _finding(
                RULE_MISCONFIGURED,
                index,
                hotkey,
                None,
                reason="missing or invalid ip address",
            )
        )

    port = record.get("port")
    port_error = _port_error(port)
    if port_error is not None:
        findings.append(
            _finding(RULE_MISCONFIGURED, index, hotkey, None, reason=port_error)
        )

    endpoint = (
        _format_endpoint(ip, port)
        if ip is not None and port_error is None and isinstance(port, int)
        else None
    )

    if endpoint is not None:
        first = seen.setdefault(endpoint, index)
        if first != index:
            findings.append(
                _finding(
                    RULE_PORT_COLLISION,
                    index,
                    hotkey,
                    endpoint,
                    related_index=first,
                    first=first,
                )
            )

    if not _has_health_probe(record):
        findings.append(
            _finding(RULE_MISSING_HEALTH_PROBE, index, hotkey, endpoint)
        )

    return findings


def auditAxonEndpointHealth(
    audits: Iterable[object] | None,
) -> list[EndpointFinding]:
    """Audit an injected axon endpoint inventory and return deterministic findings.

    ``audits`` is an iterable of record mappings (``None`` is treated as an
    empty inventory). Each record should carry a non-empty ``hotkey``, an
    ``ip`` (IPv4/IPv6 string or integer as stored on-chain), a ``port`` in
    ``1..65535`` and a health probe declaration (``healthProbe`` or
    ``health_probe``).

    Checks, per record: malformed entries (:data:`RULE_MISCONFIGURED`, one
    finding per defect), ``ip:port`` collisions with an earlier well-formed
    record (:data:`RULE_PORT_COLLISION`, reported on every repeat and naming
    the first announcement) and absent or unusable health probes
    (:data:`RULE_MISSING_HEALTH_PROBE`).

    Findings are sorted by ``(index, rule_id)`` so output is deterministic for
    a given input. The input is never mutated, and the input order alone
    decides which record is "first" for a collision.

    Raises ``TypeError`` if ``audits`` is not an iterable of records (strings,
    bytes, mappings and other non-iterables are rejected).
    """
    if audits is None:
        return []
    if isinstance(audits, (str, bytes, bytearray, Mapping)) or not isinstance(
        audits, Iterable
    ):
        raise TypeError("audits must be an iterable of endpoint records")

    findings: list[EndpointFinding] = []
    seen: dict[str, int] = {}
    for index, record in enumerate(audits):
        findings.extend(_audit_record(index, record, seen))

    findings.sort(key=lambda f: (f.index, f.rule_id))
    return findings


audit_axon_endpoint_health = auditAxonEndpointHealth
