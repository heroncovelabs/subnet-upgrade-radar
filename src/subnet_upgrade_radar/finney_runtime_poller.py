"""Read-only Finney runtime version and metadata hash poller (stdlib only).

:class:`FinneyRuntimePoller` issues two JSON-RPC calls over HTTP —
``state_getRuntimeVersion`` and ``state_getMetadata`` — and condenses the
answers into a :class:`RuntimeSnapshot` holding the ``spec_version`` and a
BLAKE2b-256 hash of the SCALE-encoded metadata. Comparing two snapshots with
:func:`compare_snapshots` tells whether a runtime upgrade happened between
polls. Only the read-only methods in :data:`READ_ONLY_METHODS` can be sent.

The HTTP transport is injectable: any callable ``(url, body, timeout) -> bytes``
works, so tests and offline tooling never touch the network. Endpoint URLs
often embed API keys, so snapshots and error messages only ever expose the
redacted ``scheme://host[:port]`` form.
"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from .rpc_failover import redact_url

DEFAULT_FINNEY_URL = "https://entrypoint-finney.opentensor.ai:443"
DEFAULT_TIMEOUT_S = 10.0
READ_ONLY_METHODS = frozenset({"state_getRuntimeVersion", "state_getMetadata"})

Transport = Callable[[str, bytes, float], bytes]


class PollerError(RuntimeError):
    """Raised when the endpoint cannot be reached or returns an unusable answer."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def urllib_transport(url: str, body: bytes, timeout: float) -> bytes:
    """POST ``body`` as JSON to ``url`` and return the raw response bytes."""
    request = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - scheme checked by caller
        return response.read()


@dataclass(frozen=True)
class RuntimeSnapshot:
    """Runtime identity observed at one poll.

    ``metadata_hash`` is ``0x``-prefixed lowercase hex BLAKE2b-256 of the metadata
    bytes; ``endpoint`` is the redacted endpoint the snapshot was read from and
    ``block_hash`` the block it was pinned to (``None`` means the best block).
    """

    endpoint: str
    spec_name: str
    spec_version: int
    impl_version: int
    transaction_version: int
    metadata_hash: str
    metadata_size: int
    block_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict suitable for persisting between polls."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeSnapshot:
        """Rebuild a snapshot from :meth:`to_dict` output, validating field types."""
        if not isinstance(data, Mapping):
            raise TypeError("snapshot data must be a mapping")
        for name in ("endpoint", "spec_name", "metadata_hash"):
            if not isinstance(data.get(name), str):
                raise ValueError(f"snapshot field {name!r} must be a string")
        for name in ("spec_version", "impl_version", "transaction_version", "metadata_size"):
            value = data.get(name)
            if not _is_int(value) or value < 0:
                raise ValueError(f"snapshot field {name!r} must be a non-negative int")
        block_hash = data.get("block_hash")
        if block_hash is not None and not isinstance(block_hash, str):
            raise ValueError("snapshot field 'block_hash' must be a string or None")
        return cls(
            endpoint=data["endpoint"],
            spec_name=data["spec_name"],
            spec_version=data["spec_version"],
            impl_version=data["impl_version"],
            transaction_version=data["transaction_version"],
            metadata_hash=data["metadata_hash"],
            metadata_size=data["metadata_size"],
            block_hash=block_hash,
        )


@dataclass(frozen=True)
class SnapshotChange:
    """Difference between two snapshots.

    ``kind`` is ``"unchanged"``, ``"upgrade"`` (spec_version increased),
    ``"downgrade"`` (spec_version decreased) or ``"metadata_only"`` (same
    spec_version but different metadata hash, e.g. a misbehaving node).
    ``changed_fields`` lists the differing runtime fields in a fixed order.
    """

    kind: str
    from_spec_version: int
    to_spec_version: int
    changed_fields: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.kind != "unchanged"


_COMPARED_FIELDS = ("spec_name", "spec_version", "impl_version", "transaction_version", "metadata_hash")


def compare_snapshots(previous: RuntimeSnapshot, current: RuntimeSnapshot) -> SnapshotChange:
    """Classify the runtime change from ``previous`` to ``current``.

    Endpoint, block hash and metadata size are ignored: the same runtime read from
    another node or block is not a change.
    """
    if not isinstance(previous, RuntimeSnapshot) or not isinstance(current, RuntimeSnapshot):
        raise TypeError("compare_snapshots expects RuntimeSnapshot instances")
    changed_fields = tuple(
        name for name in _COMPARED_FIELDS if getattr(previous, name) != getattr(current, name)
    )
    if current.spec_version > previous.spec_version:
        kind = "upgrade"
    elif current.spec_version < previous.spec_version:
        kind = "downgrade"
    elif changed_fields:
        kind = "metadata_only"
    else:
        kind = "unchanged"
    return SnapshotChange(
        kind=kind,
        from_spec_version=previous.spec_version,
        to_spec_version=current.spec_version,
        changed_fields=changed_fields,
    )


def metadata_hash(metadata_hex: str) -> tuple[str, int]:
    """Return ``(0x-prefixed BLAKE2b-256 hex, byte length)`` of hex-encoded metadata."""
    if not isinstance(metadata_hex, str) or not metadata_hex.startswith("0x"):
        raise PollerError("state_getMetadata result must be a 0x-prefixed hex string")
    try:
        raw = bytes.fromhex(metadata_hex[2:])
    except ValueError:
        raise PollerError("state_getMetadata result is not valid hex") from None
    if not raw:
        raise PollerError("state_getMetadata result is empty")
    return "0x" + hashlib.blake2b(raw, digest_size=32).hexdigest(), len(raw)


class FinneyRuntimePoller:
    """Poll one Finney JSON-RPC HTTP endpoint for its runtime version and metadata hash."""

    def __init__(
        self,
        url: str = DEFAULT_FINNEY_URL,
        *,
        transport: Transport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        if not isinstance(url, str) or urlsplit(url.strip()).scheme.lower() not in ("http", "https"):
            raise ValueError("url must be an http(s) URL")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not (
            math.isfinite(timeout_s) and timeout_s > 0
        ):
            raise ValueError("timeout_s must be a positive finite number")
        self._url = url.strip()
        self._transport = transport if transport is not None else urllib_transport
        self._timeout_s = float(timeout_s)
        self._next_id = 1
        self.endpoint = redact_url(self._url)

    def __repr__(self) -> str:
        return f"FinneyRuntimePoller(endpoint={self.endpoint!r})"

    def _call(self, method: str, params: list[Any]) -> Any:
        if method not in READ_ONLY_METHODS:
            raise ValueError(f"refusing non read-only RPC method {method!r}")
        request_id = self._next_id
        self._next_id += 1
        body = json.dumps(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
            separators=(",", ":"),
        ).encode()
        try:
            raw = self._transport(self._url, body, self._timeout_s)
        except Exception as exc:  # transport failures of any kind
            raise PollerError(f"{method} request to {self.endpoint} failed: {type(exc).__name__}") from exc
        try:
            reply = json.loads(raw)
        except (TypeError, ValueError):
            raise PollerError(f"{method} response from {self.endpoint} is not valid JSON") from None
        if not isinstance(reply, dict) or reply.get("id") != request_id:
            raise PollerError(f"{method} response from {self.endpoint} is not a matching JSON-RPC reply")
        if "error" in reply:
            error = reply["error"]
            message = error.get("message") if isinstance(error, dict) else None
            raise PollerError(f"{method} returned JSON-RPC error: {message or 'unknown error'}")
        if "result" not in reply:
            raise PollerError(f"{method} response from {self.endpoint} has no result")
        return reply["result"]

    def poll(self, block_hash: str | None = None) -> RuntimeSnapshot:
        """Read the runtime at ``block_hash`` (best block if ``None``) as a snapshot."""
        if block_hash is not None and not (isinstance(block_hash, str) and block_hash.startswith("0x")):
            raise ValueError("block_hash must be a 0x-prefixed hex string or None")
        params = [] if block_hash is None else [block_hash]
        version = self._call("state_getRuntimeVersion", params)
        if not isinstance(version, dict):
            raise PollerError("state_getRuntimeVersion result must be an object")
        spec_name = version.get("specName")
        if not isinstance(spec_name, str):
            raise PollerError("state_getRuntimeVersion result has no specName")
        numbers = {}
        for key in ("specVersion", "implVersion", "transactionVersion"):
            value = version.get(key)
            if not _is_int(value) or value < 0:
                raise PollerError(f"state_getRuntimeVersion field {key!r} must be a non-negative int")
            numbers[key] = value
        digest, size = metadata_hash(self._call("state_getMetadata", params))
        return RuntimeSnapshot(
            endpoint=self.endpoint,
            spec_name=spec_name,
            spec_version=numbers["specVersion"],
            impl_version=numbers["implVersion"],
            transaction_version=numbers["transactionVersion"],
            metadata_hash=digest,
            metadata_size=size,
            block_hash=block_hash,
        )

    def poll_for_change(
        self, previous: RuntimeSnapshot | None, block_hash: str | None = None
    ) -> tuple[RuntimeSnapshot, SnapshotChange | None]:
        """Poll and compare against ``previous``; the change is ``None`` on the first poll."""
        current = self.poll(block_hash)
        return current, None if previous is None else compare_snapshots(previous, current)
