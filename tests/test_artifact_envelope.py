import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.artifact_envelope import (
    MAX_TTL_SECONDS,
    SCHEMA_VERSION,
    ArtifactEnvelope,
    EnvelopeError,
    build_envelope_for_bytes,
    canonical_json,
    validate_envelope,
    verify_bytes,
)

PAYLOAD = b"subnet weights v2"
CREATED = datetime(2026, 12, 17, 8, 30, 0, tzinfo=timezone.utc)


def _build(payload=PAYLOAD, **overrides):
    kwargs = dict(
        media_type="application/octet-stream",
        storage_uri="s3://artifacts/sn18/weights.bin",
        source_subnet_uid=18,
        created_at=CREATED,
        provenance={"commit": "abc123", "hotkey": "5F..."},
        ttl_seconds=3600,
    )
    kwargs.update(overrides)
    return build_envelope_for_bytes(payload, **kwargs)


def test_build_envelope_fields():
    env = _build()
    assert env.schema_version == SCHEMA_VERSION
    assert env.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert env.size_bytes == len(PAYLOAD)
    assert env.media_type == "application/octet-stream"
    assert env.storage_uri == "s3://artifacts/sn18/weights.bin"
    assert env.source_subnet_uid == 18
    assert env.created_at == "2026-12-17T08:30:00Z"
    assert env.ttl_seconds == 3600
    expected_prov = hashlib.sha256(b'{"commit":"abc123","hotkey":"5F..."}').hexdigest()
    assert env.provenance_digest == expected_prov


def test_build_empty_payload_and_optional_fields():
    env = _build(b"", provenance=None, ttl_seconds=None)
    assert env.size_bytes == 0
    assert env.sha256 == hashlib.sha256(b"").hexdigest()
    assert env.provenance_digest is None
    assert env.ttl_seconds is None
    assert verify_bytes(env, b"")


def test_build_accepts_bytearray_memoryview_and_string_timestamp():
    a = _build(bytearray(PAYLOAD))
    b = _build(memoryview(PAYLOAD), created_at="2026-12-17T08:30:00Z")
    assert a == b == _build()


def test_build_normalizes_timezone_and_media_type_case():
    plus_two = CREATED.astimezone(timezone(timedelta(hours=2)))
    env = _build(created_at=plus_two, media_type="Application/JSON")
    assert env.created_at == "2026-12-17T08:30:00Z"
    assert env.media_type == "application/json"


def test_provenance_digest_independent_of_key_order():
    a = _build(provenance={"a": 1, "b": [1, 2]})
    b = _build(provenance={"b": [1, 2], "a": 1})
    assert a.provenance_digest == b.provenance_digest
    assert _build(provenance={"a": 2}).provenance_digest != a.provenance_digest


@pytest.mark.parametrize(
    "overrides",
    [
        {"media_type": "octet-stream"},
        {"media_type": "text/plain; charset=utf-8"},
        {"media_type": ""},
        {"media_type": None},
        {"storage_uri": ""},
        {"storage_uri": "no-scheme/path"},
        {"storage_uri": "s3://bucket/a b"},
        {"storage_uri": "s3://bucket/" + "x" * 3000},
        {"storage_uri": 42},
        {"source_subnet_uid": -1},
        {"source_subnet_uid": 65536},
        {"source_subnet_uid": True},
        {"source_subnet_uid": "18"},
        {"created_at": datetime(2026, 12, 17)},
        {"created_at": "2026-12-17 08:30:00"},
        {"created_at": "2026-12-17T8:30:00Z"},
        {"created_at": "2026-13-01T00:00:00Z"},
        {"created_at": 1766000000},
        {"ttl_seconds": 0},
        {"ttl_seconds": -5},
        {"ttl_seconds": 10**12},
        {"ttl_seconds": 1.5},
        {"provenance": ["not", "a", "mapping"]},
        {"provenance": {"x": object()}},
        {"provenance": {"x": float("nan")}},
    ],
)
def test_build_rejects_bad_inputs(overrides):
    with pytest.raises(EnvelopeError):
        _build(**overrides)


@pytest.mark.parametrize("payload", ["text", None, 123, [1, 2]])
def test_build_rejects_non_bytes_payload(payload):
    with pytest.raises(EnvelopeError):
        _build(payload)


def test_storage_uri_credentials_rejected_without_leaking():
    secret = "hunter2-very-secret"
    with pytest.raises(EnvelopeError) as excinfo:
        _build(storage_uri=f"https://user:{secret}@example.com/blob")
    assert secret not in str(excinfo.value)


def test_unexpected_field_names_not_echoed():
    data = _build().to_dict()
    data["api_key_sk-live-123"] = "x"
    with pytest.raises(EnvelopeError) as excinfo:
        validate_envelope(data)
    assert "sk-live-123" not in str(excinfo.value)


def test_verify_bytes():
    env = _build()
    assert verify_bytes(env, PAYLOAD) is True
    assert verify_bytes(env, bytearray(PAYLOAD)) is True
    assert verify_bytes(env, PAYLOAD + b"!") is False
    assert verify_bytes(env, b"x" * len(PAYLOAD)) is False
    assert verify_bytes(env, b"") is False


def test_verify_bytes_rejects_bad_arguments():
    with pytest.raises(EnvelopeError):
        verify_bytes(_build(), "subnet weights v2")
    with pytest.raises(EnvelopeError):
        verify_bytes(_build().to_dict(), PAYLOAD)


def test_canonical_json_is_deterministic_and_compact():
    env = _build()
    text = canonical_json(env)
    assert text == canonical_json(_build())
    assert " " not in text
    parsed = json.loads(text)
    assert list(parsed) == sorted(parsed)
    assert parsed == env.to_dict()
    assert text.startswith('{"created_at":"2026-12-17T08:30:00Z","media_type"')


def test_canonical_json_rejects_non_envelope():
    with pytest.raises(EnvelopeError):
        canonical_json({"sha256": "0" * 64})


def test_validate_roundtrip_from_mapping_str_and_bytes():
    env = _build()
    text = canonical_json(env)
    assert validate_envelope(env.to_dict()) == env
    assert validate_envelope(text) == env
    assert validate_envelope(text.encode()) == env


def test_validate_roundtrip_with_nulls():
    env = _build(provenance=None, ttl_seconds=None)
    assert validate_envelope(canonical_json(env)) == env


@pytest.mark.parametrize("raw", ["", "{", "not json", b"\xff\xfe", "[]", "null", "42", '"str"'])
def test_validate_rejects_malformed_json(raw):
    with pytest.raises(EnvelopeError):
        validate_envelope(raw)


@pytest.mark.parametrize("value", [None, 42, ["a"], object()])
def test_validate_rejects_non_mapping(value):
    with pytest.raises(EnvelopeError):
        validate_envelope(value)


def test_validate_rejects_missing_field():
    data = _build().to_dict()
    del data["sha256"]
    with pytest.raises(EnvelopeError, match="sha256"):
        validate_envelope(data)


@pytest.mark.parametrize(
    "field, value",
    [
        ("schema_version", "2"),
        ("schema_version", 1),
        ("sha256", "A" * 64),
        ("sha256", "0" * 63),
        ("sha256", None),
        ("size_bytes", -1),
        ("size_bytes", "17"),
        ("provenance_digest", "xyz"),
        ("ttl_seconds", "3600"),
        ("created_at", None),
    ],
)
def test_validate_rejects_bad_field_values(field, value):
    data = _build().to_dict()
    data[field] = value
    with pytest.raises(EnvelopeError, match=field):
        validate_envelope(data)


def test_envelope_is_immutable_and_validated_on_construction():
    env = _build()
    with pytest.raises(Exception):
        env.size_bytes = 1  # type: ignore[misc]
    with pytest.raises(EnvelopeError):
        replace(env, sha256="bad")


def test_boundary_values_accepted():
    low = _build(source_subnet_uid=0, ttl_seconds=1)
    high = _build(source_subnet_uid=65535, ttl_seconds=MAX_TTL_SECONDS)
    assert low.source_subnet_uid == 0 and low.ttl_seconds == 1
    assert high.source_subnet_uid == 65535 and high.ttl_seconds == MAX_TTL_SECONDS
    with pytest.raises(EnvelopeError, match="ttl_seconds"):
        _build(ttl_seconds=MAX_TTL_SECONDS + 1)
    assert isinstance(low, ArtifactEnvelope)
