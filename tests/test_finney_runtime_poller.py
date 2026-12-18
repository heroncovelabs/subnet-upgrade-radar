import hashlib
import json

import pytest

from subnet_upgrade_radar.finney_runtime_poller import (
    DEFAULT_FINNEY_URL,
    FinneyRuntimePoller,
    PollerError,
    RuntimeSnapshot,
    SnapshotChange,
    compare_snapshots,
    metadata_hash,
)

METADATA_HEX = "0x6d657461" + "0e" + "ab" * 16
BLOCK = "0x" + "11" * 32


class FakeNode:
    """Scripted JSON-RPC node recording every request it receives."""

    def __init__(self, spec_version=505, metadata=METADATA_HEX, overrides=None):
        self.spec_version = spec_version
        self.metadata = metadata
        self.overrides = overrides or {}
        self.requests = []

    def __call__(self, url, body, timeout):
        request = json.loads(body)
        self.requests.append((url, request, timeout))
        method = request["method"]
        if method in self.overrides:
            override = self.overrides[method]
            if isinstance(override, Exception):
                raise override
            return override(request) if callable(override) else override
        if method == "state_getRuntimeVersion":
            result = {
                "specName": "node-subtensor",
                "specVersion": self.spec_version,
                "implVersion": 1,
                "transactionVersion": 1,
            }
        else:
            result = self.metadata
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()


def reply(result=None, **extra):
    return lambda request: json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result, **extra}).encode()


def snapshot(**overrides):
    fields = {
        "endpoint": "https://node.example",
        "spec_name": "node-subtensor",
        "spec_version": 505,
        "impl_version": 1,
        "transaction_version": 1,
        "metadata_hash": "0x" + "aa" * 32,
        "metadata_size": 100,
    }
    fields.update(overrides)
    return RuntimeSnapshot(**fields)


def test_poll_returns_snapshot_with_blake2_metadata_hash():
    node = FakeNode()
    snap = FinneyRuntimePoller("https://node.example", transport=node).poll()
    raw = bytes.fromhex(METADATA_HEX[2:])
    assert snap == RuntimeSnapshot(
        endpoint="https://node.example",
        spec_name="node-subtensor",
        spec_version=505,
        impl_version=1,
        transaction_version=1,
        metadata_hash="0x" + hashlib.blake2b(raw, digest_size=32).hexdigest(),
        metadata_size=len(raw),
        block_hash=None,
    )


def test_poll_sends_only_read_only_methods_with_increasing_ids():
    node = FakeNode()
    FinneyRuntimePoller("https://node.example", transport=node, timeout_s=3).poll()
    assert [(r["method"], r["id"], r["params"]) for _, r, _ in node.requests] == [
        ("state_getRuntimeVersion", 1, []),
        ("state_getMetadata", 2, []),
    ]
    assert all(r["jsonrpc"] == "2.0" for _, r, _ in node.requests)
    assert all(timeout == 3.0 for _, _, timeout in node.requests)


def test_poll_pins_block_hash():
    node = FakeNode()
    snap = FinneyRuntimePoller("https://node.example", transport=node).poll(BLOCK)
    assert snap.block_hash == BLOCK
    assert all(r["params"] == [BLOCK] for _, r, _ in node.requests)


def test_poll_rejects_bad_block_hash():
    poller = FinneyRuntimePoller("https://node.example", transport=FakeNode())
    with pytest.raises(ValueError):
        poller.poll("1234")


def test_endpoint_is_redacted_everywhere():
    url = "https://user:hunter2@node.example:9944/rpc?apikey=hunter2"
    node = FakeNode(overrides={"state_getMetadata": OSError("connection to hunter2 refused")})
    poller = FinneyRuntimePoller(url, transport=node)
    assert poller.endpoint == "https://node.example:9944"
    assert "hunter2" not in repr(poller)
    with pytest.raises(PollerError) as excinfo:
        poller.poll()
    assert "hunter2" not in str(excinfo.value)
    assert node.requests[0][0] == url


def test_default_url_is_finney():
    poller = FinneyRuntimePoller(transport=FakeNode())
    assert poller.endpoint == DEFAULT_FINNEY_URL


@pytest.mark.parametrize("url", ["ws://node.example", "", "node.example", None])
def test_rejects_non_http_urls(url):
    with pytest.raises(ValueError):
        FinneyRuntimePoller(url, transport=FakeNode())


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "5"])
def test_rejects_bad_timeout(timeout):
    with pytest.raises(ValueError):
        FinneyRuntimePoller("https://node.example", transport=FakeNode(), timeout_s=timeout)


def test_refuses_non_read_only_method():
    poller = FinneyRuntimePoller("https://node.example", transport=FakeNode())
    with pytest.raises(ValueError):
        poller._call("author_submitExtrinsic", ["0x00"])


@pytest.mark.parametrize(
    "override",
    [
        b"not json",
        reply(None, id=999),
        lambda request: json.dumps({"jsonrpc": "2.0", "id": request["id"]}).encode(),
        lambda request: json.dumps(
            {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "Method not found"}}
        ).encode(),
        reply(["not", "an", "object"]),
        reply({"specVersion": 505, "implVersion": 1, "transactionVersion": 1}),
        reply({"specName": "node-subtensor", "specVersion": "505", "implVersion": 1, "transactionVersion": 1}),
        reply({"specName": "node-subtensor", "specVersion": True, "implVersion": 1, "transactionVersion": 1}),
        reply({"specName": "node-subtensor", "specVersion": -1, "implVersion": 1, "transactionVersion": 1}),
        TimeoutError("timed out"),
    ],
)
def test_malformed_runtime_version_responses_raise(override):
    node = FakeNode(overrides={"state_getRuntimeVersion": override})
    with pytest.raises(PollerError):
        FinneyRuntimePoller("https://node.example", transport=node).poll()


def test_json_rpc_error_message_is_reported():
    error = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "Method not found"}}
    node = FakeNode(overrides={"state_getRuntimeVersion": json.dumps(error).encode()})
    with pytest.raises(PollerError, match="Method not found"):
        FinneyRuntimePoller("https://node.example", transport=node).poll()


@pytest.mark.parametrize("metadata", [None, 42, "6d657461", "0x", "0xzz", "0xabc"])
def test_malformed_metadata_raises(metadata):
    node = FakeNode(metadata=metadata)
    with pytest.raises(PollerError):
        FinneyRuntimePoller("https://node.example", transport=node).poll()


def test_metadata_hash_is_case_insensitive_on_hex_input():
    assert metadata_hash("0xABCD") == metadata_hash("0xabcd")
    assert metadata_hash("0xabcd")[1] == 2


def test_compare_unchanged_ignores_endpoint_block_and_size():
    change = compare_snapshots(snapshot(), snapshot(endpoint="https://other", block_hash=BLOCK, metadata_size=7))
    assert change == SnapshotChange("unchanged", 505, 505, ())
    assert not change.changed


def test_compare_detects_upgrade():
    change = compare_snapshots(snapshot(), snapshot(spec_version=506, metadata_hash="0x" + "bb" * 32))
    assert change == SnapshotChange("upgrade", 505, 506, ("spec_version", "metadata_hash"))
    assert change.changed


def test_compare_detects_downgrade():
    change = compare_snapshots(snapshot(spec_version=506), snapshot())
    assert change.kind == "downgrade"
    assert change.changed_fields == ("spec_version",)


def test_compare_detects_metadata_only_change():
    change = compare_snapshots(snapshot(), snapshot(metadata_hash="0x" + "bb" * 32, transaction_version=2))
    assert change.kind == "metadata_only"
    assert change.changed_fields == ("transaction_version", "metadata_hash")


def test_compare_rejects_non_snapshots():
    with pytest.raises(TypeError):
        compare_snapshots(snapshot().to_dict(), snapshot())


def test_poll_for_change_detects_runtime_upgrade_between_polls():
    node = FakeNode()
    poller = FinneyRuntimePoller("https://node.example", transport=node)
    first, change = poller.poll_for_change(None)
    assert change is None
    second, change = poller.poll_for_change(first)
    assert change.kind == "unchanged"
    node.spec_version = 506
    node.metadata = METADATA_HEX + "ff"
    third, change = poller.poll_for_change(second)
    assert change == SnapshotChange("upgrade", 505, 506, ("spec_version", "metadata_hash"))
    assert third.metadata_size == second.metadata_size + 1


def test_snapshot_round_trips_through_json():
    snap = snapshot(block_hash=BLOCK)
    assert RuntimeSnapshot.from_dict(json.loads(json.dumps(snap.to_dict()))) == snap


@pytest.mark.parametrize(
    "overrides",
    [
        {"spec_version": "505"},
        {"spec_version": -1},
        {"metadata_size": True},
        {"metadata_hash": None},
        {"block_hash": 5},
    ],
)
def test_snapshot_from_dict_validates(overrides):
    data = {**snapshot().to_dict(), **overrides}
    with pytest.raises(ValueError):
        RuntimeSnapshot.from_dict(data)


def test_snapshot_from_dict_rejects_non_mapping():
    with pytest.raises(TypeError):
        RuntimeSnapshot.from_dict([("spec_version", 505)])
