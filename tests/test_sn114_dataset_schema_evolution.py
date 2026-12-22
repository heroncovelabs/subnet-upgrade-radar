import pytest

from subnet_upgrade_radar.sn114_dataset_schema_evolution import (
    ADDITIVE,
    BREAKING,
    NONE,
    FieldSpec,
    SchemaDiff,
    SchemaSnapshot,
    diff_schemas,
    order_snapshots,
    parse_version,
    track_evolution,
)

BASE_FIELDS = (
    FieldSpec("subnet_id", "int"),
    FieldSpec("emission_rate", "float"),
    FieldSpec("label", "str", nullable=True),
)


def snapshot(version, *extra, fields=BASE_FIELDS):
    return SchemaSnapshot(version, fields + extra)


def test_unchanged_field_set_is_none():
    diff = diff_schemas(snapshot("1.0"), snapshot("1.1"))
    assert diff == SchemaDiff(
        before_version="1.0",
        after_version="1.1",
        added=(),
        removed=(),
        type_changed=(),
        nullability_changed=(),
        classification=NONE,
    )


def test_field_order_does_not_matter():
    reordered = SchemaSnapshot(2, tuple(reversed(BASE_FIELDS)))
    assert diff_schemas(snapshot(1), reordered).classification == NONE


def test_added_nullable_fields_are_additive():
    after = snapshot("1.1", FieldSpec("miners", "int", True), FieldSpec("hotkey", "str", True))
    diff = diff_schemas(snapshot("1.0"), after)
    assert diff.added == ("hotkey", "miners")
    assert diff.removed == ()
    assert diff.type_changed == ()
    assert diff.classification == ADDITIVE


def test_added_non_nullable_field_is_breaking():
    diff = diff_schemas(snapshot(1), snapshot(2, FieldSpec("miners", "int")))
    assert diff.added == ("miners",)
    assert diff.classification == BREAKING


def test_removed_field_is_breaking():
    after = SchemaSnapshot(2, BASE_FIELDS[:2])
    diff = diff_schemas(snapshot(1), after)
    assert diff.removed == ("label",)
    assert diff.classification == BREAKING


def test_type_changed_field_is_breaking_even_with_nullable_additions():
    after = SchemaSnapshot(
        2,
        (
            FieldSpec("subnet_id", "int"),
            FieldSpec("emission_rate", "decimal"),
            FieldSpec("label", "str", nullable=True),
            FieldSpec("miners", "int", nullable=True),
        ),
    )
    diff = diff_schemas(snapshot(1), after)
    assert diff.added == ("miners",)
    assert diff.type_changed == ("emission_rate",)
    assert diff.classification == BREAKING


def test_nullability_changes():
    required_label = SchemaSnapshot(2, BASE_FIELDS[:2] + (FieldSpec("label", "str"),))
    tightened = diff_schemas(snapshot(1), required_label)
    assert tightened.nullability_changed == ("label",)
    assert tightened.classification == BREAKING

    relaxed = diff_schemas(required_label, snapshot(3))
    assert relaxed.nullability_changed == ("label",)
    assert relaxed.classification == ADDITIVE


def test_versions_compare_numerically():
    assert parse_version("1.10") > parse_version("1.9")
    assert parse_version("2") == parse_version("2.0.0") == parse_version(2)
    diff = diff_schemas(snapshot("1.9"), snapshot("1.10", FieldSpec("x", "int", True)))
    assert diff.classification == ADDITIVE


def test_equal_versions_are_allowed():
    assert diff_schemas(snapshot("3"), snapshot("3.0")).classification == NONE


def test_older_after_version_is_rejected():
    with pytest.raises(ValueError, match="older"):
        diff_schemas(snapshot("1.10"), snapshot("1.9"))


def test_multi_version_ordering_and_evolution():
    v1 = snapshot("1.0")
    v2 = snapshot("1.2", FieldSpec("miners", "int", True))
    v10 = snapshot("1.10", fields=BASE_FIELDS[:2] + (FieldSpec("miners", "int", True),))
    v11 = SchemaSnapshot("2", v10.fields)

    assert order_snapshots([v10, v11, v1, v2]) == [v1, v2, v10, v11]

    diffs = track_evolution([v11, v2, v10, v1])
    assert [(d.before_version, d.after_version) for d in diffs] == [
        ("1.0", "1.2"),
        ("1.2", "1.10"),
        ("1.10", "2"),
    ]
    assert [d.classification for d in diffs] == [ADDITIVE, BREAKING, NONE]
    assert diffs[1].removed == ("label",)


def test_track_evolution_with_fewer_than_two_snapshots():
    assert track_evolution([]) == []
    assert track_evolution([snapshot(1)]) == []


def test_duplicate_versions_are_rejected():
    with pytest.raises(ValueError, match="duplicate schema version"):
        order_snapshots([snapshot("1"), snapshot("1.0")])


@pytest.mark.parametrize("version", [-1, "", "1..2", "v1", "1.-2", "1.a"])
def test_invalid_versions_raise_value_error(version):
    with pytest.raises(ValueError):
        parse_version(version)


@pytest.mark.parametrize("version", [True, 1.5, None])
def test_invalid_version_types_raise_type_error(version):
    with pytest.raises(TypeError):
        parse_version(version)


def test_snapshot_validation():
    with pytest.raises(ValueError, match="duplicate field name"):
        SchemaSnapshot(1, (FieldSpec("a", "int"), FieldSpec("a", "str")))
    with pytest.raises(TypeError):
        SchemaSnapshot(1, ("a",))
    with pytest.raises(ValueError):
        SchemaSnapshot("x", ())
    assert SchemaSnapshot(1, [FieldSpec("a", "int")]).fields == (FieldSpec("a", "int"),)


def test_field_spec_validation():
    with pytest.raises(ValueError):
        FieldSpec("", "int")
    with pytest.raises(ValueError):
        FieldSpec("a", "")
    with pytest.raises(TypeError):
        FieldSpec("a", "int", nullable="yes")


def test_diff_rejects_non_snapshots():
    with pytest.raises(TypeError):
        diff_schemas({"version": 1}, snapshot(2))
    with pytest.raises(TypeError):
        order_snapshots([snapshot(1), "2"])
