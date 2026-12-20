"""Deterministic tests for the Bitts (SN114) dataset import validator."""

from dataclasses import FrozenInstanceError

import pytest

from subnet_upgrade_radar.bitts_dataset_import_validator import (
    BAD_TIMESTAMP,
    CODES,
    DEFAULT_LABEL,
    ISSUE_CODES,
    MISSING_FIELD,
    OUT_OF_RANGE,
    REQUIRED_FIELDS,
    WRONG_TYPE,
    DatasetRow,
    ImportIssue,
    ImportResult,
    normalize_rows,
    validate_import,
)


_OMIT = object()


def _row(**overrides):
    """Return a clean Bitts row; an override of ``_OMIT`` or ``None`` drops the key."""
    row = {
        "subnet_id": 114,
        "validators": 64,
        "miners": 256,
        "emission_rate": 0.42,
        "timestamp": "2026-12-18T12:00:00Z",
    }
    row.update(overrides)
    return {key: value for key, value in row.items() if value is not None and value is not _OMIT}


def _issues(rows):
    """Validate ``rows`` and return only the issues."""
    return validate_import(rows).issues


# ---------------------------------------------------------------------------
# Clean case
# ---------------------------------------------------------------------------


def test_clean_fixture_produces_valid_rows_and_no_issues():
    fixture = [
        _row(subnet_id=114, label="sn114-baseline"),
        _row(subnet_id=1, validators=0, miners=0, emission_rate=0, timestamp="2026-12-18T12:00:00+00:00"),
    ]
    result = validate_import(fixture)

    assert isinstance(result, ImportResult)
    assert result.issues == []
    assert result.valid_rows == [
        DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", "sn114-baseline"),
        DatasetRow(1, 0, 0, 0, "2026-12-18T12:00:00+00:00", ""),
    ]
    assert result.normalized == [result.valid_rows[1], result.valid_rows[0]]


def test_empty_fixture_is_clean():
    assert validate_import([]) == ImportResult(valid_rows=[], issues=[], normalized=[])


def test_issue_codes_are_the_four_documented_codes():
    assert set(CODES) == {MISSING_FIELD, WRONG_TYPE, OUT_OF_RANGE, BAD_TIMESTAMP}
    assert ISSUE_CODES == CODES
    assert REQUIRED_FIELDS == ("subnet_id", "validators", "miners", "emission_rate", "timestamp")


# ---------------------------------------------------------------------------
# missing_field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["subnet_id", "validators", "miners", "emission_rate", "timestamp"])
def test_absent_required_field_is_missing(field):
    row = _row()
    del row[field]

    assert _issues([row]) == [ImportIssue(code=MISSING_FIELD, row_index=0, field=field)]


@pytest.mark.parametrize("field", ["subnet_id", "validators", "miners", "emission_rate", "timestamp"])
def test_none_required_field_is_missing(field):
    row = _row(**{field: _OMIT})
    row[field] = None

    assert _issues([row]) == [ImportIssue(code=MISSING_FIELD, row_index=0, field=field)]


def test_empty_row_reports_every_required_field_in_order():
    assert _issues([{}]) == [
        ImportIssue(code=MISSING_FIELD, row_index=0, field="subnet_id"),
        ImportIssue(code=MISSING_FIELD, row_index=0, field="validators"),
        ImportIssue(code=MISSING_FIELD, row_index=0, field="miners"),
        ImportIssue(code=MISSING_FIELD, row_index=0, field="emission_rate"),
        ImportIssue(code=MISSING_FIELD, row_index=0, field="timestamp"),
    ]


# ---------------------------------------------------------------------------
# wrong_type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("subnet_id", "114"),
        ("subnet_id", 114.0),
        ("subnet_id", True),
        ("subnet_id", [114]),
        ("validators", "64"),
        ("validators", 64.0),
        ("validators", False),
        ("miners", "256"),
        ("miners", 256.5),
        ("miners", {"count": 256}),
        ("emission_rate", "0.42"),
        ("emission_rate", True),
        ("emission_rate", [0.42]),
        ("timestamp", 1734523200),
        ("timestamp", ["2026-12-18T12:00:00Z"]),
    ],
)
def test_wrong_type_values_are_reported(field, value):
    row = _row(**{field: _OMIT})
    row[field] = value

    assert _issues([row]) == [ImportIssue(code=WRONG_TYPE, row_index=0, field=field)]


def test_bool_is_rejected_for_integer_fields():
    for field in ("subnet_id", "validators", "miners"):
        assert _issues([_row(**{field: True})]) == [ImportIssue(code=WRONG_TYPE, row_index=0, field=field)]
        assert _issues([_row(**{field: False})]) == [ImportIssue(code=WRONG_TYPE, row_index=0, field=field)]


def test_non_mapping_row_is_reported_once_with_empty_field():
    issues = _issues(["not-a-row", None, 7, ["subnet_id", 114]])

    assert issues == [
        ImportIssue(code=WRONG_TYPE, row_index=0, field=""),
        ImportIssue(code=WRONG_TYPE, row_index=1, field=""),
        ImportIssue(code=WRONG_TYPE, row_index=2, field=""),
        ImportIssue(code=WRONG_TYPE, row_index=3, field=""),
    ]


def test_non_string_label_is_a_wrong_type():
    assert _issues([_row(label=114)]) == [ImportIssue(code=WRONG_TYPE, row_index=0, field="label")]


# ---------------------------------------------------------------------------
# out_of_range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["subnet_id", "validators", "miners"])
def test_negative_counts_are_out_of_range(field):
    assert _issues([_row(**{field: -1})]) == [ImportIssue(code=OUT_OF_RANGE, row_index=0, field=field)]


@pytest.mark.parametrize("rate", [-0.01, -1, 1.01, 2, 10**400, float("inf"), float("-inf"), float("nan")])
def test_emission_rate_outside_unit_interval_is_out_of_range(rate):
    assert _issues([_row(emission_rate=rate)]) == [
        ImportIssue(code=OUT_OF_RANGE, row_index=0, field="emission_rate")
    ]


@pytest.mark.parametrize("rate", [0, 1, 0.0, 1.0, 0.5, 0.25])
def test_emission_rate_bounds_are_inclusive(rate):
    result = validate_import([_row(emission_rate=rate)])

    assert result.issues == []
    assert result.valid_rows == [DatasetRow(114, 64, 256, rate, "2026-12-18T12:00:00Z", "")]


# ---------------------------------------------------------------------------
# bad_timestamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "timestamp",
    [
        "",
        "   ",
        "not-a-timestamp",
        "2026-12-18",
        "2026-12-18 12:00:00",
        "2026-12-18T12:00:00Z ",
        " 2026-12-18T12:00:00Z",
        "2026/12/18T12:00:00Z",
        "2026-12-18T12:00:00+01:00:00",
        "2026-12-18T12:00:00z",
        "2026-12-18T12:00.5Z",
        "1734523200",
    ],
)
def test_malformed_timestamp_is_reported(timestamp):
    assert _issues([_row(timestamp=timestamp)]) == [
        ImportIssue(code=BAD_TIMESTAMP, row_index=0, field="timestamp")
    ]


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-12-18T12:00:00Z",
        "2026-12-18t12:00:00Z",
        "2026-12-18T12:00:00+00:00",
        "2026-12-18T12:00:00-05:30",
        "2026-12-18T12:00:00+0100",
        "2026-12-18T12:00:00.123456Z",
        "2026-12-18T12:00:00",
        "2026-12-18T12:00",
    ],
)
def test_valid_iso_8601_variants_are_accepted(timestamp):
    result = validate_import([_row(timestamp=timestamp)])

    assert result.issues == []
    assert result.valid_rows[0].timestamp == timestamp


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-13-01T00:00:00Z",
        "2026-02-30T12:00:00Z",
        "2026-12-18T24:00:00Z",
        "2026-12-18T12:60:00Z",
        "2026-12-18T12:00:00+25:00",
    ],
)
def test_impossible_calendar_timestamp_is_out_of_range(timestamp):
    assert _issues([_row(timestamp=timestamp)]) == [
        ImportIssue(code=OUT_OF_RANGE, row_index=0, field="timestamp")
    ]


# ---------------------------------------------------------------------------
# Issue collection, ordering and result shape
# ---------------------------------------------------------------------------


def test_issues_from_many_rows_keep_row_index_and_field_order():
    fixture = [
        _row(),  # 0: clean
        _row(subnet_id="114", emission_rate=2),  # 1: wrong_type then out_of_range
        _row(timestamp="yesterday"),  # 2: bad_timestamp
        _row(validators=-3, label=7),  # 3: out_of_range then label wrong_type
        42,  # 4: whole row is mistyped
        {"miners": 10},  # 5: four missing fields
        _row(),  # 6: clean
    ]

    result = validate_import(fixture)

    assert result.issues == [
        ImportIssue(WRONG_TYPE, 1, "subnet_id"),
        ImportIssue(OUT_OF_RANGE, 1, "emission_rate"),
        ImportIssue(BAD_TIMESTAMP, 2, "timestamp"),
        ImportIssue(OUT_OF_RANGE, 3, "validators"),
        ImportIssue(WRONG_TYPE, 3, "label"),
        ImportIssue(WRONG_TYPE, 4, ""),
        ImportIssue(MISSING_FIELD, 5, "subnet_id"),
        ImportIssue(MISSING_FIELD, 5, "validators"),
        ImportIssue(MISSING_FIELD, 5, "emission_rate"),
        ImportIssue(MISSING_FIELD, 5, "timestamp"),
    ]
    assert result.valid_rows == [DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", "")] * 2
    assert result.normalized == [result.valid_rows[0]]
    assert {issue.code for issue in result.issues} == set(CODES)


def test_invalid_rows_never_reach_valid_rows_or_normalized():
    result = validate_import([_row(), _row(validators=-1), _row(miners=-1)])

    assert result.valid_rows == [DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", "")]
    assert result.normalized == result.valid_rows
    assert [issue.row_index for issue in result.issues] == [1, 2]


def test_every_issue_code_is_reachable():
    fixture = [
        {},
        _row(subnet_id="114"),
        _row(validators=-1),
        _row(timestamp="whenever"),
    ]
    assert {issue.code for issue in _issues(fixture)} == {
        MISSING_FIELD,
        WRONG_TYPE,
        OUT_OF_RANGE,
        BAD_TIMESTAMP,
    }


def test_issue_and_row_are_frozen_dataclasses():
    issue = ImportIssue(WRONG_TYPE, 0, "subnet_id")
    row = DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z")
    with pytest.raises(FrozenInstanceError):
        issue.code = "changed"
    with pytest.raises(FrozenInstanceError):
        row.subnet_id = 1


def test_validate_import_is_deterministic_and_does_not_mutate_input():
    fixture = [
        _row(subnet_id=9, label="b"),
        _row(subnet_id=9, label="a", emission_rate=0.1),
        _row(subnet_id=2, timestamp="bad"),
        _row(subnet_id=2, label=None),
    ]
    snapshot = [dict(row) for row in fixture]

    first = validate_import(fixture)
    second = validate_import(iter(fixture))

    assert first == second
    assert fixture == snapshot


def test_issue_records_carry_the_documented_attributes():
    issue = _issues([_row(subnet_id="114")])[0]

    assert (issue.code, issue.row_index, issue.field) == (WRONG_TYPE, 0, "subnet_id")
    assert issue == ImportIssue(code=WRONG_TYPE, row_index=0, field="subnet_id")


def test_issues_report_row_index_of_each_offending_row():
    result = validate_import(
        [
            _row(subnet_id=1),
            _row(subnet_id=2),
            _row(subnet_id=3, miners=-1),
            _row(subnet_id=4, timestamp="nope"),
            _row(subnet_id=5, validators="many"),
        ]
    )

    assert [(issue.row_index, issue.field) for issue in result.issues] == [
        (2, "miners"),
        (3, "timestamp"),
        (4, "validators"),
    ]
    assert [row.subnet_id for row in result.valid_rows] == [1, 2]
    assert [row.subnet_id for row in result.normalized] == [1, 2]


def test_validate_import_accepts_tuple_and_iterator_inputs():
    fixture = (_row(), _row(subnet_id=3))
    from_tuple = validate_import(fixture)
    from_iterator = validate_import(iter(fixture))

    assert from_tuple == from_iterator
    assert [row.subnet_id for row in from_tuple.valid_rows] == [114, 3]


@pytest.mark.parametrize("rows", ["not a fixture", b"bytes", {"subnet_id": 114}, 3])
def test_non_iterable_or_mapping_fixtures_raise_type_error(rows):
    with pytest.raises(TypeError):
        validate_import(rows)
    with pytest.raises(TypeError):
        normalize_rows(rows)


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_normalized_rows_are_sorted_by_subnet_id_then_timestamp():
    fixture = [
        _row(subnet_id=2, timestamp="2026-12-18T12:00:00Z"),
        _row(subnet_id=1, timestamp="2026-12-18T12:00:00Z"),
        _row(subnet_id=2, timestamp="2026-12-18T08:00:00Z"),
        _row(subnet_id=1, timestamp="2026-12-17T12:00:00Z"),
        _row(subnet_id=0, timestamp="2026-12-18T12:00:00Z"),
    ]

    result = validate_import(fixture)

    assert result.issues == []
    assert [(row.subnet_id, row.timestamp) for row in result.normalized] == [
        (0, "2026-12-18T12:00:00Z"),
        (1, "2026-12-17T12:00:00Z"),
        (1, "2026-12-18T12:00:00Z"),
        (2, "2026-12-18T08:00:00Z"),
        (2, "2026-12-18T12:00:00Z"),
    ]
    # valid_rows keeps the input order, normalized does not.
    assert [row.subnet_id for row in result.valid_rows] == [2, 1, 2, 1, 0]


def test_timestamps_sort_chronologically_across_offsets():
    fixture = [
        _row(subnet_id=114, timestamp="2026-12-18T12:00:00+02:00"),  # 10:00 UTC
        _row(subnet_id=114, timestamp="2026-12-18T09:30:00Z"),
        _row(subnet_id=114, timestamp="2026-12-18T11:00:00"),  # naive == 11:00 UTC
        _row(subnet_id=114, timestamp="2026-12-18T07:00:00-03:00"),  # 10:00 UTC
    ]

    rows = normalize_rows(fixture)

    assert [row.timestamp for row in rows] == [
        "2026-12-18T09:30:00Z",
        "2026-12-18T07:00:00-03:00",  # same moment as the next one; text breaks the tie
        "2026-12-18T12:00:00+02:00",
        "2026-12-18T11:00:00",
    ]


def test_dedup_key_is_the_raw_timestamp_string():
    fixture = [
        _row(subnet_id=114, timestamp="2026-12-18T12:00:00Z", label="utc"),
        _row(subnet_id=114, timestamp="2026-12-18T12:00:00+00:00", label="offset"),
    ]

    assert [(row.timestamp, row.label) for row in normalize_rows(fixture)] == [
        ("2026-12-18T12:00:00+00:00", "offset"),
        ("2026-12-18T12:00:00Z", "utc"),
    ]


def test_normalize_rows_sorts_dataset_rows_too():
    rows = [
        DatasetRow(5, 1, 1, 0.1, "2026-12-18T12:00:00Z"),
        DatasetRow(4, 1, 1, 0.1, "2026-12-19T12:00:00Z"),
        DatasetRow(4, 1, 1, 0.1, "2026-12-18T12:00:00Z"),
    ]

    assert normalize_rows(rows) == [
        DatasetRow(4, 1, 1, 0.1, "2026-12-18T12:00:00Z"),
        DatasetRow(4, 1, 1, 0.1, "2026-12-19T12:00:00Z"),
        DatasetRow(5, 1, 1, 0.1, "2026-12-18T12:00:00Z"),
    ]


# ---------------------------------------------------------------------------
# Dedup keeping the last
# ---------------------------------------------------------------------------


def test_duplicate_subnet_id_and_timestamp_keeps_last_row():
    fixture = [
        _row(subnet_id=114, validators=1, label="first"),
        _row(subnet_id=114, validators=2, label="second"),
        _row(subnet_id=114, validators=3, label="third"),
        _row(subnet_id=114, validators=4, label="other-time", timestamp="2026-12-18T13:00:00Z"),
        _row(subnet_id=115, validators=5, label="other-subnet"),
    ]

    result = validate_import(fixture)

    assert result.issues == []
    assert len(result.valid_rows) == 5  # validation itself keeps every valid row
    assert result.normalized == [
        DatasetRow(114, 3, 256, 0.42, "2026-12-18T12:00:00Z", "third"),
        DatasetRow(114, 4, 256, 0.42, "2026-12-18T13:00:00Z", "other-time"),
        DatasetRow(115, 5, 256, 0.42, "2026-12-18T12:00:00Z", "other-subnet"),
    ]


def test_last_row_wins_even_when_it_sorts_before_the_others_by_other_fields():
    fixture = [
        _row(subnet_id=114, validators=9, miners=9, emission_rate=0.9, label="earlier"),
        _row(subnet_id=114, validators=1, miners=1, emission_rate=0.1, label="later"),
    ]

    assert normalize_rows(fixture) == [
        DatasetRow(114, 1, 1, 0.1, "2026-12-18T12:00:00Z", "later"),
    ]


def test_dedup_does_not_change_the_order_of_the_survivors():
    fixture = [
        _row(subnet_id=3, label="3a"),
        _row(subnet_id=1, label="1a"),
        _row(subnet_id=3, label="3b"),
        _row(subnet_id=2, label="2a"),
    ]

    assert [(row.subnet_id, row.label) for row in normalize_rows(fixture)] == [
        (1, "1a"),
        (2, "2a"),
        (3, "3b"),
    ]


def test_normalize_rows_accepts_dataset_row_and_mapping_instances_mixed():
    rows = [
        DatasetRow(2, 1, 1, 0.5, "2026-12-18T12:00:00Z", "from-dataclass"),
        _row(subnet_id=1),
        _row(subnet_id=2, label="from-mapping"),
    ]

    assert normalize_rows(rows) == [
        DatasetRow(1, 64, 256, 0.42, "2026-12-18T12:00:00Z", ""),
        DatasetRow(2, 64, 256, 0.42, "2026-12-18T12:00:00Z", "from-mapping"),
    ]


def test_normalize_rows_ignores_extra_mapping_keys():
    rows = [_row(miner_note="ignored"), _row(subnet_id=1, extra={"nested": True})]

    assert normalize_rows(rows) == [
        DatasetRow(1, 64, 256, 0.42, "2026-12-18T12:00:00Z", ""),
        DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", ""),
    ]


def test_normalize_rows_handles_empty_and_single_row_inputs():
    assert normalize_rows([]) == []
    assert normalize_rows(iter([])) == []
    single = [_row(subnet_id=7)]
    assert normalize_rows(single) == normalize_rows(iter(single))


def test_normalize_rows_rejects_invalid_mapping():
    with pytest.raises(ValueError):
        normalize_rows([_row(subnet_id=-1)])
    with pytest.raises(ValueError):
        normalize_rows([_row(timestamp="soon")])


# ---------------------------------------------------------------------------
# Default label
# ---------------------------------------------------------------------------


def test_missing_label_defaults_to_empty_string():
    row = _row()

    assert "label" not in row
    result = validate_import([row])

    assert result.issues == []
    assert result.valid_rows == [DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", "")]
    assert result.valid_rows[0].label == DEFAULT_LABEL == ""
    assert result.normalized == result.valid_rows


def test_none_label_defaults_to_empty_string():
    result = validate_import([_row(label=None)])

    assert result.issues == []
    assert result.valid_rows[0].label == ""


def test_explicit_label_is_kept():
    result = validate_import([_row(label="sn114-baseline")])

    assert result.valid_rows[0].label == "sn114-baseline"


def test_dataset_row_default_label_is_empty_string():
    row = DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z")

    assert row.label == ""


def test_normalize_rows_fills_none_label_on_dataset_rows():
    rows = [DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", None)]

    assert normalize_rows(rows) == [DatasetRow(114, 64, 256, 0.42, "2026-12-18T12:00:00Z", "")]


def test_normalize_rows_does_not_mutate_input():
    rows = [
        {"subnet_id": 114, "validators": 1, "miners": 1, "emission_rate": 0.5, "timestamp": "2026-12-18T12:00:00Z"},
        _row(subnet_id=1),
    ]
    snapshot = [dict(row) for row in rows]

    normalize_rows(rows)

    assert rows == snapshot
