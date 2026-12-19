import json

import pytest

from subnet_upgrade_radar.diff import MetadataChange
from subnet_upgrade_radar.metadata_archive_store import (
    INDEX_FILENAME,
    SCHEMA_VERSION,
    ArchiveEntry,
    ArchiveError,
    MetadataArchiveStore,
    canonical_json,
    snapshot_digest,
)


def _snapshot(spec_version=505, calls=("sudo_set_subnet_emission_weights",), storage="Vec<u16>"):
    return {
        "spec_version": spec_version,
        "pallets": {
            "SubtensorModule": {
                "calls": list(calls),
                "storage": {"SubnetEmissionWeights": storage},
            }
        },
    }


@pytest.fixture()
def store(tmp_path):
    return MetadataArchiveStore(tmp_path / "archive")


def test_canonical_json_is_key_sorted_and_compact():
    assert canonical_json({"b": 1, "a": [2, 3]}) == '{"a":[2,3],"b":1}'


def test_canonical_json_rejects_non_serialisable():
    with pytest.raises(ArchiveError):
        canonical_json({"a": object()})


def test_snapshot_digest_is_stable_and_order_independent():
    first = {"spec_version": 505, "pallets": {"A": {"calls": ["x"]}}}
    second = {"pallets": {"A": {"calls": ["x"]}}, "spec_version": 505}
    assert snapshot_digest(first) == snapshot_digest(second)
    assert len(snapshot_digest(first)) == 64
    assert snapshot_digest(first) != snapshot_digest(_snapshot(506))


def test_snapshot_digest_rejects_non_mapping():
    with pytest.raises(ArchiveError):
        snapshot_digest(["not", "a", "mapping"])


def test_put_returns_entry_and_round_trips(store):
    snapshot = _snapshot()
    entry = store.put(snapshot)

    assert isinstance(entry, ArchiveEntry)
    assert entry.sha256 == snapshot_digest(snapshot)
    assert entry.spec_version == 505
    assert entry.size_bytes == len(canonical_json(snapshot))
    assert store.get(entry.sha256) == snapshot
    assert store.has(entry.sha256) is True


def test_put_is_idempotent(store):
    snapshot = _snapshot()
    first = store.put(snapshot)
    second = store.put(snapshot)

    assert first == second
    assert store.digests_for_spec_version(505) == [first.sha256]
    assert store.entries() == [first]


def test_put_creates_expected_layout(store):
    entry = store.put(_snapshot())

    assert (store.root / INDEX_FILENAME).is_file()
    assert (store.root / "blobs" / f"{entry.sha256}.json").is_file()
    index = json.loads((store.root / INDEX_FILENAME).read_text(encoding="ascii"))
    assert index == {
        "schema_version": SCHEMA_VERSION,
        "spec_versions": {"505": [entry.sha256]},
    }


def test_put_many_and_spec_versions(store):
    entries = store.put_many([_snapshot(505), _snapshot(506, storage="Vec<u64>"), _snapshot(505)])

    assert [entry.spec_version for entry in entries] == [505, 506, 505]
    assert store.spec_versions() == [505, 506]
    assert store.digests_for_spec_version(505) == [entries[0].sha256]
    assert store.digests_for_spec_version(506) == [entries[1].sha256]
    assert store.digests_for_spec_version(999) == []


def test_multiple_digests_per_spec_version_are_sorted(store):
    a = store.put(_snapshot(505, calls=("a",)))
    b = store.put(_snapshot(505, calls=("b",)))

    assert store.digests_for_spec_version(505) == sorted([a.sha256, b.sha256])
    assert store.latest_for_spec_version(505) == store.get(sorted([a.sha256, b.sha256])[-1])


def test_put_rejects_missing_or_invalid_spec_version(store):
    with pytest.raises(ArchiveError):
        store.put({"pallets": {}})
    with pytest.raises(ArchiveError):
        store.put({"spec_version": "505"})
    with pytest.raises(ArchiveError):
        store.put({"spec_version": True})
    with pytest.raises(ArchiveError):
        store.put({"spec_version": -1})
    with pytest.raises(ArchiveError):
        store.put({"spec_version": 2**32})
    with pytest.raises(ArchiveError):
        store.put(["not", "a", "mapping"])


def test_get_rejects_unknown_and_malformed_digests(store):
    with pytest.raises(ArchiveError):
        store.get("0" * 64)
    with pytest.raises(ArchiveError):
        store.get("not-a-digest")
    with pytest.raises(ArchiveError):
        store.get("A" * 64)
    with pytest.raises(ArchiveError):
        store.has("xyz")


def test_latest_for_unknown_spec_version_raises(store):
    with pytest.raises(ArchiveError):
        store.latest_for_spec_version(1234)


def test_diff_by_digest_matches_runtime_diff(store):
    before = store.put(_snapshot(505))
    after = store.put(_snapshot(506, calls=("sudo_set_subnet_emission_weights_v2",), storage="Vec<u64>"))

    assert store.diff(before.sha256, after.sha256) == [
        MetadataChange(
            kind="call_removed",
            pallet="SubtensorModule",
            item="sudo_set_subnet_emission_weights",
            severity="breaking",
            detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
        ),
        MetadataChange(
            kind="storage_type_changed",
            pallet="SubtensorModule",
            item="SubnetEmissionWeights",
            severity="breaking",
            detail="Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.",
        ),
    ]


def test_diff_spec_versions_and_identical_snapshots(store):
    store.put(_snapshot(505))
    store.put(_snapshot(506, calls=("sudo_set_subnet_emission_weights_v2",), storage="Vec<u64>"))

    assert store.diff_spec_versions(505, 505) == []
    assert len(store.diff_spec_versions(505, 506)) == 2
    with pytest.raises(ArchiveError):
        store.diff_spec_versions(505, 999)


def test_diff_rejects_unknown_digest(store):
    entry = store.put(_snapshot())
    with pytest.raises(ArchiveError):
        store.diff(entry.sha256, "f" * 64)


def test_verify_reports_tampered_and_missing_blobs(store):
    good = store.put(_snapshot(505))
    bad = store.put(_snapshot(506, storage="Vec<u64>"))
    assert store.verify() == []

    (store.root / "blobs" / f"{bad.sha256}.json").write_text('{"spec_version":506}', encoding="ascii")
    assert store.verify() == [bad.sha256]

    (store.root / "blobs" / f"{good.sha256}.json").unlink()
    assert store.verify() == sorted([good.sha256, bad.sha256])


def test_entries_are_ordered_by_spec_version_then_digest(store):
    store.put(_snapshot(506, storage="Vec<u64>"))
    store.put(_snapshot(505))
    store.put(_snapshot(505, calls=("other",)))

    entries = store.entries()
    assert [entry.spec_version for entry in entries] == [505, 505, 506]
    assert entries[:2] == sorted(entries[:2], key=lambda entry: entry.sha256)
    assert all(entry.size_bytes > 0 for entry in entries)


def test_empty_store_reads_are_safe(tmp_path):
    store = MetadataArchiveStore(tmp_path / "missing")

    assert store.spec_versions() == []
    assert store.entries() == []
    assert store.verify() == []
    assert store.digests_for_spec_version(505) == []
    assert not (tmp_path / "missing").exists()


def test_corrupt_index_raises(store):
    store.put(_snapshot())
    (store.root / INDEX_FILENAME).write_text("{not json", encoding="ascii")
    with pytest.raises(ArchiveError):
        store.spec_versions()


def test_index_with_unsupported_schema_version_raises(store):
    store.put(_snapshot())
    (store.root / INDEX_FILENAME).write_text(
        json.dumps({"schema_version": "999", "spec_versions": {}}), encoding="ascii"
    )
    with pytest.raises(ArchiveError):
        store.spec_versions()


def test_index_with_bad_digest_raises(store):
    store.put(_snapshot())
    (store.root / INDEX_FILENAME).write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "spec_versions": {"505": ["nope"]}}),
        encoding="ascii",
    )
    with pytest.raises(ArchiveError):
        store.spec_versions()


def test_archive_entry_to_dict():
    entry = ArchiveEntry(sha256="a" * 64, spec_version=505, size_bytes=12)
    assert entry.to_dict() == {"sha256": "a" * 64, "spec_version": 505, "size_bytes": 12}


def test_store_accepts_string_root(tmp_path):
    store = MetadataArchiveStore(str(tmp_path / "str-root"))
    entry = store.put(_snapshot())
    assert store.get(entry.sha256)["spec_version"] == 505
