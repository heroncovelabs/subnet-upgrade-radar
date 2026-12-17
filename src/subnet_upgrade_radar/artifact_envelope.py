"""Portable content-addressed artifact envelope for multi-subnet workflows.

An envelope is a small, deterministic JSON-serialisable record describing an
opaque artifact (model weights, datasets, reports, ...) by its SHA-256 digest,
so that miners and validators on different subnets can exchange and verify
artifacts without sharing a storage backend. Everything here is pure stdlib
and performs no network or filesystem I/O.

Error messages name the offending field but never echo its value, so storage
URIs or provenance data passed in cannot leak through exceptions or logs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from typing import Any, Mapping
from urllib.parse import urlsplit

SCHEMA_VERSION = "1"
MAX_SUBNET_UID = 65535  # netuids are u16 on-chain
MAX_TTL_SECONDS = 10 * 365 * 24 * 60 * 60
MAX_STORAGE_URI_LENGTH = 2048

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPE_RE = re.compile(
    r"[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}"
)
_URI_SCHEME_RE = re.compile(r"[a-z][a-z0-9+.-]*")
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class EnvelopeError(ValueError):
    """Raised when an envelope or one of its inputs is malformed."""


@dataclass(frozen=True)
class ArtifactEnvelope:
    """Immutable, validated description of a content-addressed artifact.

    Attributes:
        schema_version: Envelope schema version; currently always ``"1"``.
        sha256: Lowercase hex SHA-256 digest of the artifact bytes.
        size_bytes: Exact artifact length in bytes.
        media_type: Lowercase ``type/subtype`` media type (no parameters).
        storage_uri: Where the bytes can be fetched; must not embed credentials.
        source_subnet_uid: Netuid of the subnet that produced the artifact.
        created_at: UTC timestamp formatted as ``YYYY-MM-DDTHH:MM:SSZ``.
        provenance_digest: Hex SHA-256 of canonical provenance JSON, or None.
        ttl_seconds: Retention hint in seconds, or None for no expiry.
    """

    schema_version: str
    sha256: str
    size_bytes: int
    media_type: str
    storage_uri: str
    source_subnet_uid: int
    created_at: str
    provenance_digest: str | None
    ttl_seconds: int | None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise EnvelopeError("schema_version: unsupported version")
        _check_digest("sha256", self.sha256)
        _check_int("size_bytes", self.size_bytes, minimum=0)
        _check_media_type(self.media_type)
        _check_storage_uri(self.storage_uri)
        _check_int("source_subnet_uid", self.source_subnet_uid, minimum=0, maximum=MAX_SUBNET_UID)
        _check_timestamp(self.created_at)
        if self.provenance_digest is not None:
            _check_digest("provenance_digest", self.provenance_digest)
        if self.ttl_seconds is not None:
            _check_int("ttl_seconds", self.ttl_seconds, minimum=1, maximum=MAX_TTL_SECONDS)

    def to_dict(self) -> dict[str, Any]:
        """Return the envelope as a plain JSON-compatible dict."""
        return asdict(self)


_FIELD_NAMES = frozenset(f.name for f in fields(ArtifactEnvelope))


def build_envelope_for_bytes(
    payload: bytes | bytearray | memoryview,
    *,
    media_type: str,
    storage_uri: str,
    source_subnet_uid: int,
    created_at: datetime | str,
    provenance: Mapping[str, Any] | None = None,
    ttl_seconds: int | None = None,
) -> ArtifactEnvelope:
    """Hash ``payload`` and wrap it in a validated :class:`ArtifactEnvelope`.

    ``created_at`` is required (rather than defaulting to "now") so the result
    is fully deterministic; pass a timezone-aware ``datetime`` or an already
    formatted ``YYYY-MM-DDTHH:MM:SSZ`` string. If ``provenance`` is given its
    canonical JSON is hashed into ``provenance_digest``; the mapping itself is
    not stored. ``media_type`` is lowercased before validation.

    Raises:
        EnvelopeError: If any input is malformed.
    """
    data = _as_bytes(payload)
    return ArtifactEnvelope(
        schema_version=SCHEMA_VERSION,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        media_type=media_type.lower() if isinstance(media_type, str) else media_type,
        storage_uri=storage_uri,
        source_subnet_uid=source_subnet_uid,
        created_at=_format_timestamp(created_at),
        provenance_digest=None if provenance is None else _provenance_digest(provenance),
        ttl_seconds=ttl_seconds,
    )


def validate_envelope(data: Mapping[str, Any] | str | bytes) -> ArtifactEnvelope:
    """Parse and strictly validate an envelope from a mapping or JSON text.

    All fields must be present and no unknown fields are allowed.

    Raises:
        EnvelopeError: If ``data`` is not valid JSON, not an object, has
            missing or unexpected fields, or any field value is invalid.
    """
    if isinstance(data, (str, bytes, bytearray)):
        try:
            data = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            raise EnvelopeError("envelope: invalid JSON") from None
    if not isinstance(data, Mapping):
        raise EnvelopeError("envelope: expected a JSON object")
    keys = set(data)
    missing = _FIELD_NAMES - keys
    if missing:
        raise EnvelopeError(f"envelope: missing fields {sorted(missing)}")
    unexpected = keys - _FIELD_NAMES
    if unexpected:
        # Unknown keys may be arbitrary attacker input; report only the count.
        raise EnvelopeError(f"envelope: {len(unexpected)} unexpected field(s)")
    return ArtifactEnvelope(**{name: data[name] for name in _FIELD_NAMES})


def verify_bytes(envelope: ArtifactEnvelope, payload: bytes | bytearray | memoryview) -> bool:
    """Return True if ``payload`` matches the envelope's size and SHA-256.

    The digest comparison is constant-time.

    Raises:
        EnvelopeError: If ``envelope`` is not an ArtifactEnvelope or
            ``payload`` is not bytes-like.
    """
    if not isinstance(envelope, ArtifactEnvelope):
        raise EnvelopeError("envelope: expected an ArtifactEnvelope")
    data = _as_bytes(payload)
    if len(data) != envelope.size_bytes:
        return False
    return hmac.compare_digest(hashlib.sha256(data).hexdigest(), envelope.sha256)


def canonical_json(envelope: ArtifactEnvelope) -> str:
    """Serialise ``envelope`` to canonical JSON (sorted keys, no whitespace, ASCII).

    Equal envelopes always produce byte-identical output, so the result is
    suitable for hashing or signing.

    Raises:
        EnvelopeError: If ``envelope`` is not an ArtifactEnvelope.
    """
    if not isinstance(envelope, ArtifactEnvelope):
        raise EnvelopeError("envelope: expected an ArtifactEnvelope")
    return _dumps_canonical(envelope.to_dict())


def _dumps_canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _as_bytes(payload: Any) -> bytes:
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise EnvelopeError("payload: expected bytes-like data")
    return bytes(payload)


def _provenance_digest(provenance: Any) -> str:
    if not isinstance(provenance, Mapping):
        raise EnvelopeError("provenance: expected a mapping")
    try:
        encoded = _dumps_canonical(dict(provenance)).encode("ascii")
    except (TypeError, ValueError):
        raise EnvelopeError("provenance: not JSON-serialisable") from None
    return hashlib.sha256(encoded).hexdigest()


def _format_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise EnvelopeError("created_at: datetime must be timezone-aware")
        return value.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)
    return value  # strings are validated by ArtifactEnvelope


def _check_int(name: str, value: Any, *, minimum: int, maximum: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise EnvelopeError(f"{name}: expected an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise EnvelopeError(f"{name}: must be {bounds}")


def _check_digest(name: str, value: Any) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise EnvelopeError(f"{name}: expected 64 lowercase hex characters")


def _check_media_type(value: Any) -> None:
    if not isinstance(value, str) or not _MEDIA_TYPE_RE.fullmatch(value):
        raise EnvelopeError("media_type: expected lowercase 'type/subtype'")


def _check_storage_uri(value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise EnvelopeError("storage_uri: expected a non-empty string")
    if len(value) > MAX_STORAGE_URI_LENGTH or any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise EnvelopeError("storage_uri: too long or contains whitespace/control characters")
    try:
        parts = urlsplit(value)
    except ValueError:
        raise EnvelopeError("storage_uri: not a valid URI") from None
    if not _URI_SCHEME_RE.fullmatch(parts.scheme):
        raise EnvelopeError("storage_uri: missing or invalid scheme")
    if "@" in parts.netloc:
        raise EnvelopeError("storage_uri: must not embed credentials")


def _check_timestamp(value: Any) -> None:
    if not isinstance(value, str):
        raise EnvelopeError("created_at: expected a 'YYYY-MM-DDTHH:MM:SSZ' string")
    try:
        parsed = datetime.strptime(value, _TIMESTAMP_FORMAT)
    except ValueError:
        raise EnvelopeError("created_at: expected a 'YYYY-MM-DDTHH:MM:SSZ' string") from None
    if parsed.strftime(_TIMESTAMP_FORMAT) != value:
        raise EnvelopeError("created_at: expected a 'YYYY-MM-DDTHH:MM:SSZ' string")
