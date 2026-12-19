import json
import math

import pytest

from subnet_upgrade_radar.webhook_alert_dedup import (
    DEFAULT_TTL_S,
    SCHEMA,
    AlertDedupStore,
    DedupStoreError,
    payload_fingerprint,
)

T0 = 1_700_000_000
HOUR = 3600


@pytest.fixture
def store_path(tmp_path):
    return tmp_path / "state" / "alert-dedup.json"


def test_first_claim_sends_then_repeat_is_suppressed(store_path):
    store = AlertDedupStore(store_path)
    assert store.claim("discord", "finney-505-506", now=T0) is True
    assert store.claim("discord", "finney-505-506", now=T0 + HOUR) is False
    assert store.is_duplicate("discord", "finney-505-506", now=T0 + HOUR) is True


def test_channels_are_tracked_independently(store_path):
    store = AlertDedupStore(store_path)
    assert store.claim("discord", "k", now=T0) is True
    assert store.claim("github_issue", "k", now=T0) is True
    assert store.keys("discord") == ["k"]
    assert store.keys("github_issue") == ["k"]


def test_dedup_survives_save_and_reload_across_cron_runs(store_path):
    first_run = AlertDedupStore.load(store_path)
    assert first_run.claim("github_issue", "advisory-1", now=T0) is True
    first_run.save()

    second_run = AlertDedupStore.load(store_path)
    assert second_run.claim("github_issue", "advisory-1", now=T0 + HOUR) is False
    assert second_run.claim("github_issue", "advisory-2", now=T0 + HOUR) is True


def test_load_missing_file_returns_empty_store(store_path):
    store = AlertDedupStore.load(store_path)
    assert store.keys("discord") == []
    assert store.keys("github_issue") == []
    assert not store_path.exists()


def test_alert_repeats_once_ttl_elapses(store_path):
    store = AlertDedupStore(store_path, ttl_s=HOUR)
    store.mark_sent("discord", "k", now=T0)
    assert store.is_duplicate("discord", "k", now=T0 + HOUR - 1) is True
    assert store.is_duplicate("discord", "k", now=T0 + HOUR) is False
    assert store.claim("discord", "k", now=T0 + HOUR) is True
    assert store.is_duplicate("discord", "k", now=T0 + 2 * HOUR - 1) is True


def test_ttl_none_never_expires(store_path):
    store = AlertDedupStore(store_path, ttl_s=None)
    store.mark_sent("discord", "k", now=0)
    assert store.is_duplicate("discord", "k", now=10**12) is True
    assert store.prune(now=10**12) == 0


def test_default_ttl_is_one_week(store_path):
    store = AlertDedupStore(store_path)
    assert store.ttl_s == DEFAULT_TTL_S == 7 * 24 * HOUR


def test_timestamp_in_future_counts_as_duplicate(store_path):
    store = AlertDedupStore(store_path, ttl_s=HOUR)
    store.mark_sent("discord", "k", now=T0 + 10 * HOUR)
    assert store.is_duplicate("discord", "k", now=T0) is True


def test_prune_removes_only_expired_entries(store_path):
    store = AlertDedupStore(store_path, ttl_s=HOUR)
    store.mark_sent("discord", "old", now=T0)
    store.mark_sent("github_issue", "old", now=T0)
    store.mark_sent("discord", "fresh", now=T0 + HOUR)
    assert store.prune(now=T0 + HOUR) == 2
    assert store.keys("discord") == ["fresh"]
    assert store.keys("github_issue") == []


def test_forget_allows_realert(store_path):
    store = AlertDedupStore(store_path)
    store.mark_sent("discord", "k", now=T0)
    assert store.forget("discord", "k") is True
    assert store.forget("discord", "k") is False
    assert store.claim("discord", "k", now=T0) is True


def test_save_writes_deterministic_json_document(store_path):
    store = AlertDedupStore(store_path)
    store.mark_sent("discord", "b", now=T0 + 1)
    store.mark_sent("discord", "a", now=T0)
    store.save()
    text = store_path.read_text(encoding="utf-8")
    assert json.loads(text) == {
        "schema": SCHEMA,
        "entries": {"discord": {"a": T0, "b": T0 + 1}, "github_issue": {}},
    }
    store.save()
    assert store_path.read_text(encoding="utf-8") == text
    assert sorted(p.name for p in store_path.parent.iterdir()) == [store_path.name]


def test_save_overwrites_previous_state(store_path):
    store = AlertDedupStore(store_path)
    store.mark_sent("discord", "k", now=T0)
    store.save()
    store.forget("discord", "k")
    store.save()
    assert AlertDedupStore.load(store_path).keys("discord") == []


def test_load_rejects_invalid_json(store_path):
    store_path.parent.mkdir(parents=True)
    store_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DedupStoreError, match="valid JSON"):
        AlertDedupStore.load(store_path)


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"entries": {}},
        {"schema": "other/v1", "entries": {}},
        {"schema": SCHEMA, "entries": []},
        {"schema": SCHEMA, "entries": {"slack": {}}},
        {"schema": SCHEMA, "entries": {"discord": []}},
        {"schema": SCHEMA, "entries": {"discord": {"": T0}}},
        {"schema": SCHEMA, "entries": {"discord": {"k": "yesterday"}}},
        {"schema": SCHEMA, "entries": {"discord": {"k": -1}}},
        {"schema": SCHEMA, "entries": {"discord": {"k": True}}},
    ],
)
def test_load_rejects_malformed_documents(store_path, document):
    store_path.parent.mkdir(parents=True)
    store_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DedupStoreError):
        AlertDedupStore.load(store_path)


def test_load_accepts_document_with_missing_channel(store_path):
    store_path.parent.mkdir(parents=True)
    store_path.write_text(json.dumps({"schema": SCHEMA, "entries": {"discord": {"k": T0}}}), encoding="utf-8")
    store = AlertDedupStore.load(store_path)
    assert store.keys("discord") == ["k"]
    assert store.claim("github_issue", "k", now=T0) is True


@pytest.mark.parametrize("channel", ["slack", "Discord", "", None])
def test_unknown_channel_is_rejected(store_path, channel):
    store = AlertDedupStore(store_path)
    with pytest.raises(DedupStoreError, match="channel"):
        store.claim(channel, "k", now=T0)


@pytest.mark.parametrize("key", ["", "   ", None, 42])
def test_invalid_key_is_rejected(store_path, key):
    store = AlertDedupStore(store_path)
    with pytest.raises(DedupStoreError, match="key"):
        store.mark_sent("discord", key, now=T0)


@pytest.mark.parametrize("now", [-1, math.nan, math.inf, True, "2024-01-01"])
def test_invalid_now_is_rejected(store_path, now):
    store = AlertDedupStore(store_path)
    with pytest.raises(DedupStoreError, match="now"):
        store.claim("discord", "k", now=now)


@pytest.mark.parametrize("ttl_s", [0, -5, math.inf, "1h", False])
def test_invalid_ttl_is_rejected(store_path, ttl_s):
    with pytest.raises(DedupStoreError, match="ttl_s"):
        AlertDedupStore(store_path, ttl_s=ttl_s)


def test_payload_fingerprint_ignores_key_order():
    a = {"network": "finney", "to_spec_version": 506, "changes": [{"kind": "call_removed"}]}
    b = {"changes": [{"kind": "call_removed"}], "to_spec_version": 506, "network": "finney"}
    assert payload_fingerprint(a) == payload_fingerprint(b)
    assert len(payload_fingerprint(a)) == 64


def test_payload_fingerprint_distinguishes_content():
    assert payload_fingerprint({"to_spec_version": 506}) != payload_fingerprint({"to_spec_version": 507})


def test_fingerprint_dedups_identical_payloads_across_runs(store_path):
    payload = {"content": "Finney runtime 505 -> 506: 2 breaking changes"}
    first = AlertDedupStore.load(store_path)
    assert first.claim("discord", payload_fingerprint(payload), now=T0) is True
    first.save()
    second = AlertDedupStore.load(store_path)
    assert second.claim("discord", payload_fingerprint(dict(payload)), now=T0 + 60) is False
