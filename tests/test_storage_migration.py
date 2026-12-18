import pytest

from subnet_upgrade_radar.storage_migration import (
    BLOCK_WEIGHT_LIMIT,
    DEFAULT_READ_WEIGHT,
    DEFAULT_WRITE_WEIGHT,
    analyze_storage_migrations,
)


def _mig(name="m", **kw):
    base = {"name": name}
    base.update(kw)
    return base


def test_empty_input():
    out = analyze_storage_migrations([])
    assert out["migration_count"] == 0
    assert out["total_worst_case_weight"] == 0
    assert out["peak_migration"] is None
    assert out["peak_worst_case_weight"] == 0
    assert out["irreversible"] == []
    assert out["backup_required"] is False
    assert out["backup_prerequisites"] == []


def test_single_zero_item_migration_has_only_base_weight():
    out = analyze_storage_migrations([_mig("noop", items=0, base_weight=500)])
    r = out["results"][0]
    assert r["worst_case_weight"] == 500
    assert r["writes_storage"] is False
    assert r["irreversible"] is False
    assert out["backup_required"] is False


def test_default_weight_formula():
    out = analyze_storage_migrations([_mig("m", items=10)])
    per_item = 1 * DEFAULT_READ_WEIGHT + 1 * DEFAULT_WRITE_WEIGHT
    assert out["results"][0]["worst_case_weight"] == 10 * per_item


def test_custom_weight_formula():
    out = analyze_storage_migrations(
        [_mig("m", items=4, reads_per_item=2, writes_per_item=3,
              read_weight=10, write_weight=100, base_weight=7)]
    )
    assert out["results"][0]["worst_case_weight"] == 7 + 4 * (2 * 10 + 3 * 100)


def test_totals_and_peak_selection():
    out = analyze_storage_migrations([
        _mig("small", items=1, base_weight=1, read_weight=1, write_weight=1,
             reads_per_item=1, writes_per_item=1),
        _mig("big", items=5, base_weight=1, read_weight=1, write_weight=1,
             reads_per_item=1, writes_per_item=1),
    ])
    # small: 1 + 1*(1+1) = 3 ; big: 1 + 5*(1+1) = 11
    assert out["total_worst_case_weight"] == 3 + 11
    assert out["peak_migration"] == "big"
    assert out["peak_worst_case_weight"] == 11


def test_peak_tie_keeps_first_migration():
    out = analyze_storage_migrations([
        _mig("first", items=1, base_weight=5, read_weight=0, write_weight=0, reads_per_item=0, writes_per_item=0),
        _mig("second", items=1, base_weight=5, read_weight=0, write_weight=0, reads_per_item=0, writes_per_item=0),
    ])
    assert out["peak_migration"] == "first"


def test_input_order_preserved_in_results():
    out = analyze_storage_migrations([_mig("b"), _mig("a")])
    assert [r["name"] for r in out["results"]] == ["b", "a"]


def test_block_limit_flagged():
    out = analyze_storage_migrations([
        _mig("huge", items=BLOCK_WEIGHT_LIMIT, base_weight=0, read_weight=1, write_weight=1,
             reads_per_item=1, writes_per_item=1),
        _mig("ok", items=1, base_weight=1),
    ])
    assert out["exceeds_block_limit"] == ["huge"]
    assert out["block_weight_limit"] == BLOCK_WEIGHT_LIMIT
    assert any("Split migration huge" in s for s in out["backup_prerequisites"])


def test_exactly_at_limit_not_flagged():
    out = analyze_storage_migrations([_mig("edge", base_weight=BLOCK_WEIGHT_LIMIT)])
    assert out["results"][0]["exceeds_block_limit"] is False
    assert out["exceeds_block_limit"] == []


def test_irreversible_flag_from_reversible_false():
    out = analyze_storage_migrations([_mig("one-way", reversible=False)])
    assert out["irreversible"] == ["one-way"]
    assert out["results"][0]["irreversible"] is True


def test_irreversible_flag_from_drops_data():
    out = analyze_storage_migrations([_mig("drop", drops_data=True)])
    assert out["irreversible"] == ["drop"]


def test_reversible_migration_not_irreversible():
    out = analyze_storage_migrations([_mig("safe", items=3)])
    assert out["irreversible"] == []


def test_backup_prerequisites_for_irreversible_and_writing():
    out = analyze_storage_migrations([
        _mig("writer", items=2),
        _mig("dropper", items=2, drops_data=True),
    ])
    assert out["backup_required"] is True
    assert out["backup_prerequisites"] == [
        "Export a full state snapshot before irreversible migration dropper.",
        "Snapshot affected storage before migration writer.",
    ]


def test_read_only_migration_writes_storage_false():
    out = analyze_storage_migrations([_mig("ro", items=4, writes_per_item=0)])
    assert out["results"][0]["writes_storage"] is False
    assert out["backup_required"] is False


def test_output_is_deterministic():
    data = [_mig("a", items=3, drops_data=True), _mig("b", items=7, reversible=False)]
    assert analyze_storage_migrations(data) == analyze_storage_migrations(list(data))


def test_input_not_mutated():
    data = [_mig("a", items=3)]
    before = [dict(m) for m in data]
    analyze_storage_migrations(data)
    assert data == before


def test_tuple_input_accepted():
    out = analyze_storage_migrations(tuple([_mig("t")]))
    assert out["migration_count"] == 1


@pytest.mark.parametrize("bad", [
    [{"items": 1}],
    [{"name": ""}],
    [{"name": 3}],
    [_mig("x", items=-1)],
    [_mig("x", items=1.5)],
    [_mig("x", items=True)],
    [_mig("x", reversible="yes")],
    [_mig("x", drops_data=1)],
    [_mig("dup"), _mig("dup")],
    ["not a mapping"],
])
def test_invalid_input_raises(bad):
    with pytest.raises(ValueError):
        analyze_storage_migrations(bad)


def test_mapping_input_rejected():
    with pytest.raises(ValueError):
        analyze_storage_migrations({"name": "x"})
