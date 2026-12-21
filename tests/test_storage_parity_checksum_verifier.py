"""Deterministic tests for the SQLite/Turso to PostgreSQL storage parity verifier."""

import hashlib
from dataclasses import FrozenInstanceError

import pytest

from subnet_upgrade_radar.storage_parity_checksum_verifier import (
    CHECKSUM_MISMATCH,
    EMPTY_CHECKSUM,
    MATCH,
    MISSING_IN_SOURCE,
    MISSING_IN_TARGET,
    ROW_COUNT_MISMATCH,
    SIGNATURE,
    STATUSES,
    ParityReport,
    TableFingerprint,
    TableParity,
    encode_row,
    fingerprint_snapshot,
    fingerprint_table,
    render_report,
    verify_parity,
)


def _snapshot():
    return {
        "subnets": [(1, "apex", 0.5, True), (2, "text", 0.25, False)],
        "alerts": [(10, None, b"\x00\x01")],
        "empty": [],
    }


# --- encoding ---------------------------------------------------------------


def test_encode_row_layout_is_length_prefixed_and_tagged():
    assert encode_row((None, 7, "ab")) == (
        (3).to_bytes(8, "big")
        + b"N" + (0).to_bytes(8, "big")
        + b"I" + (1).to_bytes(8, "big") + b"7"
        + b"T" + (2).to_bytes(8, "big") + b"ab"
    )


def test_encode_row_normalizes_bool_to_int():
    assert encode_row((True, False)) == encode_row((1, 0))


def test_encode_row_folds_negative_zero():
    assert encode_row((-0.0,)) == encode_row((0.0,))


def test_encode_row_keeps_int_and_float_distinct():
    assert encode_row((1,)) != encode_row((1.0,))


def test_encode_row_keeps_text_and_blob_distinct():
    assert encode_row(("ab",)) != encode_row((b"ab",))


def test_encode_row_accepts_all_bytes_like_values():
    expected = encode_row((b"xyz",))
    assert encode_row((bytearray(b"xyz"),)) == expected
    assert encode_row((memoryview(b"xyz"),)) == expected


def test_encode_row_is_unambiguous_across_column_boundaries():
    assert encode_row(("a", "bc")) != encode_row(("ab", "c"))
    assert encode_row(("",)) != encode_row(())
    assert encode_row((None,)) != encode_row(("",))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_encode_row_rejects_non_finite_floats(value):
    with pytest.raises(ValueError):
        encode_row((value,))


@pytest.mark.parametrize("value", [object(), [1], {"a": 1}, 1j])
def test_encode_row_rejects_unsupported_values(value):
    with pytest.raises(TypeError):
        encode_row((value,))


@pytest.mark.parametrize("row", ["abc", b"abc", bytearray(b"abc"), 5, None, {1, 2}])
def test_encode_row_rejects_non_sequence_rows(row):
    with pytest.raises(TypeError):
        encode_row(row)


# --- fingerprint_table ------------------------------------------------------


def test_empty_table_has_zero_checksum():
    assert fingerprint_table("t", []) == TableFingerprint("t", 0, EMPTY_CHECKSUM)


def test_checksum_matches_rolling_sha256_definition():
    rows = [(2, "b"), (1, "a")]
    digest = bytes(32)
    for data in sorted(encode_row(row) for row in rows):
        digest = hashlib.sha256(digest + data).digest()
    assert fingerprint_table("t", rows) == TableFingerprint("t", 2, digest.hex())


def test_checksum_is_stable_known_value():
    fingerprint = fingerprint_table("t", [(1, "a")])
    expected = hashlib.sha256(bytes(32) + encode_row((1, "a"))).hexdigest()
    assert fingerprint.checksum == expected
    assert len(fingerprint.checksum) == 64


def test_default_checksum_ignores_row_order():
    rows = [(1, "a"), (2, "b"), (3, "c")]
    assert fingerprint_table("t", rows) == fingerprint_table("t", list(reversed(rows)))


def test_order_sensitive_checksum_depends_on_row_order():
    rows = [(1, "a"), (2, "b")]
    forward = fingerprint_table("t", rows, order_sensitive=True)
    backward = fingerprint_table("t", list(reversed(rows)), order_sensitive=True)
    assert forward.row_count == backward.row_count == 2
    assert forward.checksum != backward.checksum


def test_duplicate_rows_change_the_checksum():
    once = fingerprint_table("t", [(1,)])
    twice = fingerprint_table("t", [(1,), (1,)])
    assert twice.row_count == 2
    assert once.checksum != twice.checksum


def test_fingerprint_accepts_generators_and_lists_as_rows():
    from_gen = fingerprint_table("t", ((i, str(i)) for i in range(3)))
    from_lists = fingerprint_table("t", [[0, "0"], [1, "1"], [2, "2"]])
    assert from_gen == from_lists


def test_fingerprint_does_not_mutate_rows():
    rows = [(2, "b"), (1, "a")]
    fingerprint_table("t", rows)
    assert rows == [(2, "b"), (1, "a")]


def test_fingerprint_rejects_ragged_rows():
    with pytest.raises(ValueError, match="row 1 has 1 columns, expected 2"):
        fingerprint_table("t", [(1, 2), (3,)])


@pytest.mark.parametrize("name", ["", "   "])
def test_fingerprint_rejects_blank_table_name(name):
    with pytest.raises(ValueError):
        fingerprint_table(name, [])


@pytest.mark.parametrize("name", [None, 1, b"t"])
def test_fingerprint_rejects_non_str_table_name(name):
    with pytest.raises(TypeError):
        fingerprint_table(name, [])


@pytest.mark.parametrize("rows", [None, 5, "rows", b"rows"])
def test_fingerprint_rejects_non_iterable_rows(rows):
    with pytest.raises(TypeError):
        fingerprint_table("t", rows)


def test_table_fingerprint_is_frozen():
    fingerprint = fingerprint_table("t", [])
    with pytest.raises(FrozenInstanceError):
        fingerprint.row_count = 1


# --- fingerprint_snapshot ---------------------------------------------------


def test_fingerprint_snapshot_is_sorted_by_table_name():
    prints = fingerprint_snapshot(_snapshot())
    assert list(prints) == ["alerts", "empty", "subnets"]
    assert prints["subnets"].row_count == 2
    assert prints["empty"].checksum == EMPTY_CHECKSUM


def test_fingerprint_snapshot_rejects_non_mapping():
    with pytest.raises(TypeError):
        fingerprint_snapshot([("t", [])])


def test_fingerprint_snapshot_rejects_bad_table_name():
    with pytest.raises(TypeError):
        fingerprint_snapshot({1: []})


# --- verify_parity ----------------------------------------------------------


def test_identical_snapshots_match():
    report = verify_parity(_snapshot(), _snapshot())
    assert report.ok
    assert report.mismatches == ()
    assert [entry.table for entry in report.tables] == ["alerts", "empty", "subnets"]
    assert all(entry.status == MATCH for entry in report.tables)


def test_sqlite_bools_match_postgres_integers_and_reordered_rows():
    source = {"flags": [(1, True), (2, False)]}
    target = {"flags": [(2, 0), (1, 1)]}
    assert verify_parity(source, target).ok


def test_row_count_mismatch_is_reported():
    target = _snapshot()
    target["subnets"] = target["subnets"][:1]
    report = verify_parity(_snapshot(), target)
    assert not report.ok
    (entry,) = report.mismatches
    assert entry.table == "subnets"
    assert entry.status == ROW_COUNT_MISMATCH
    assert entry.source.row_count == 2
    assert entry.target.row_count == 1


def test_checksum_mismatch_is_reported_for_changed_value():
    target = _snapshot()
    target["alerts"] = [(10, None, b"\x00\x02")]
    (entry,) = verify_parity(_snapshot(), target).mismatches
    assert entry.table == "alerts"
    assert entry.status == CHECKSUM_MISMATCH
    assert entry.source.row_count == entry.target.row_count == 1


def test_float_precision_drift_is_a_checksum_mismatch():
    source = {"weights": [(0.1 + 0.2,)]}
    target = {"weights": [(0.3,)]}
    (entry,) = verify_parity(source, target).mismatches
    assert entry.status == CHECKSUM_MISMATCH


def test_missing_tables_are_reported_on_each_side():
    source = {"only_source": [(1,)], "shared": []}
    target = {"only_target": [(1,)], "shared": []}
    report = verify_parity(source, target)
    statuses = {entry.table: entry.status for entry in report.tables}
    assert statuses == {
        "only_source": MISSING_IN_TARGET,
        "only_target": MISSING_IN_SOURCE,
        "shared": MATCH,
    }
    by_name = {entry.table: entry for entry in report.tables}
    assert by_name["only_source"].target is None
    assert by_name["only_target"].source is None


def test_ignore_tables_skips_engine_bookkeeping():
    source = {"sqlite_sequence": [("subnets", 2)], "subnets": [(1,)]}
    target = {"subnets": [(1,)]}
    report = verify_parity(source, target, ignore_tables=["sqlite_sequence"])
    assert report.ok
    assert [entry.table for entry in report.tables] == ["subnets"]


def test_ignored_tables_are_not_validated():
    source = {"junk": "not rows", "t": []}
    assert verify_parity(source, {"t": []}, ignore_tables=("junk",)).ok


def test_ignore_tables_rejects_single_str():
    with pytest.raises(TypeError):
        verify_parity({}, {}, ignore_tables="sqlite_sequence")


def test_order_sensitive_parity_flags_reordered_rows():
    source = {"t": [(1,), (2,)]}
    target = {"t": [(2,), (1,)]}
    assert verify_parity(source, target).ok
    (entry,) = verify_parity(source, target, order_sensitive=True).mismatches
    assert entry.status == CHECKSUM_MISMATCH


def test_empty_snapshots_match():
    report = verify_parity({}, {})
    assert report == ParityReport(tables=())
    assert report.ok


@pytest.mark.parametrize("bad", [None, [], "snapshot"])
def test_verify_parity_rejects_non_mapping_snapshots(bad):
    with pytest.raises(TypeError):
        verify_parity(bad, {})
    with pytest.raises(TypeError):
        verify_parity({}, bad)


def test_verify_parity_propagates_invalid_values():
    with pytest.raises(ValueError):
        verify_parity({"t": [(float("nan"),)]}, {"t": []})


def test_verify_parity_is_deterministic():
    assert verify_parity(_snapshot(), _snapshot()) == verify_parity(_snapshot(), _snapshot())


def test_statuses_constant_lists_every_status():
    assert set(STATUSES) == {
        MATCH,
        MISSING_IN_TARGET,
        MISSING_IN_SOURCE,
        ROW_COUNT_MISMATCH,
        CHECKSUM_MISMATCH,
    }


def test_table_parity_ok_property():
    fingerprint = TableFingerprint("t", 0, EMPTY_CHECKSUM)
    assert TableParity("t", MATCH, fingerprint, fingerprint).ok
    assert not TableParity("t", MISSING_IN_TARGET, fingerprint, None).ok


# --- render_report ----------------------------------------------------------


def test_render_report_for_passing_public_repo_check():
    text = render_report(verify_parity({"t": []}, {"t": []}))
    assert text == (
        "## Graded storage parity check (public repo): PASS\n"
        "\n"
        "1 table(s) compared, 0 mismatch(es).\n"
        "\n"
        "| Table | Status | Source rows | Target rows | Source checksum | Target checksum |\n"
        "| --- | --- | ---: | ---: | --- | --- |\n"
        "| t | match | 0 | 0 | `000000000000` | `000000000000` |\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_report_for_failing_private_repo_check():
    report = verify_parity({"a": [(1,)]}, {"b": []})
    text = render_report(report, repo="private repo")
    assert text.startswith("## Graded storage parity check (private repo): FAIL\n")
    assert "2 table(s) compared, 2 mismatch(es)." in text
    short = fingerprint_table("a", [(1,)]).checksum[:12]
    assert f"| a | missing_in_target | 1 | - | `{short}` | - |" in text
    assert "| b | missing_in_source | - | 0 | - | `000000000000` |" in text
    assert text.endswith(f"-- {SIGNATURE}\n")


def test_render_report_rejects_unknown_repo():
    with pytest.raises(ValueError):
        render_report(ParityReport(tables=()), repo="github")
