"""Track schema evolution of SN114 datasets across versions (stdlib only).

A :class:`SchemaSnapshot` pairs a version with the :class:`FieldSpec` columns
of a dataset at that version. Versions are non-negative ints or dotted
strings such as ``"1.10.0"`` and compare numerically component by component
(``"1.10" > "1.9"``; trailing zero components are ignored, so ``"2" ==
"2.0"``).

:func:`diff_schemas` compares an older snapshot with a newer one and returns a
:class:`SchemaDiff` listing ``added``, ``removed``, ``type_changed`` and
``nullability_changed`` field names (each sorted) plus a classification:

* ``breaking`` -- any field was removed, changed dtype, was added as
  non-nullable, or went from nullable to non-nullable;
* ``additive`` -- otherwise, when fields were only added as nullable or
  relaxed from non-nullable to nullable;
* ``none`` -- the field set is unchanged.

:func:`track_evolution` orders any number of snapshots by version and diffs
each consecutive pair. All functions are pure and never mutate their input.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ADDITIVE",
    "BREAKING",
    "NONE",
    "FieldSpec",
    "SchemaDiff",
    "SchemaSnapshot",
    "diff_schemas",
    "order_snapshots",
    "parse_version",
    "track_evolution",
]

ADDITIVE = "additive"
BREAKING = "breaking"
NONE = "none"


def parse_version(version: int | str) -> tuple[int, ...]:
    """Return the numeric sort key of ``version``.

    Raises:
        TypeError: If ``version`` is neither an ``int`` nor a ``str``.
        ValueError: If ``version`` is negative or not dotted non-negative ints.
    """
    if isinstance(version, bool) or not isinstance(version, (int, str)):
        raise TypeError(f"version must be an int or str, got {type(version).__name__}")
    if isinstance(version, int):
        if version < 0:
            raise ValueError(f"version must be non-negative, got {version}")
        parts = [version]
    else:
        pieces = version.split(".")
        if not all(piece.isascii() and piece.isdigit() for piece in pieces):
            raise ValueError(f"version must be dotted non-negative integers, got {version!r}")
        parts = [int(piece) for piece in pieces]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


@dataclass(frozen=True)
class FieldSpec:
    """One dataset column: its ``name``, ``dtype`` and whether it is ``nullable``."""

    name: str
    dtype: str
    nullable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("field name must be a non-empty str")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError(f"dtype of field {self.name!r} must be a non-empty str")
        if not isinstance(self.nullable, bool):
            raise TypeError(f"nullable of field {self.name!r} must be a bool")


@dataclass(frozen=True)
class SchemaSnapshot:
    """The fields of a dataset at ``version``; ``fields`` is stored as a tuple.

    Raises:
        TypeError: If ``version`` is invalid or a field is not a :class:`FieldSpec`.
        ValueError: If ``version`` is invalid or two fields share a name.
    """

    version: int | str
    fields: tuple[FieldSpec, ...]

    def __post_init__(self) -> None:
        parse_version(self.version)
        fields = tuple(self.fields)
        seen: set[str] = set()
        for field in fields:
            if not isinstance(field, FieldSpec):
                raise TypeError(f"fields must be FieldSpec objects, got {type(field).__name__}")
            if field.name in seen:
                raise ValueError(f"duplicate field name {field.name!r} in version {self.version!r}")
            seen.add(field.name)
        object.__setattr__(self, "fields", fields)

    @property
    def version_key(self) -> tuple[int, ...]:
        """Numeric sort key of :attr:`version`."""
        return parse_version(self.version)


@dataclass(frozen=True)
class SchemaDiff:
    """Field-level changes from ``before_version`` to ``after_version``."""

    before_version: int | str
    after_version: int | str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    type_changed: tuple[str, ...]
    nullability_changed: tuple[str, ...]
    classification: str


def diff_schemas(before: SchemaSnapshot, after: SchemaSnapshot) -> SchemaDiff:
    """Diff ``before`` against the same-or-later snapshot ``after``.

    Raises:
        TypeError: If either argument is not a :class:`SchemaSnapshot`.
        ValueError: If ``after`` has an older version than ``before``.
    """
    if not isinstance(before, SchemaSnapshot) or not isinstance(after, SchemaSnapshot):
        raise TypeError("before and after must be SchemaSnapshot objects")
    if after.version_key < before.version_key:
        raise ValueError(
            f"after version {after.version!r} is older than before version {before.version!r}"
        )

    old = {field.name: field for field in before.fields}
    new = {field.name: field for field in after.fields}
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    common = sorted(old.keys() & new.keys())
    type_changed = [name for name in common if old[name].dtype != new[name].dtype]
    nullability_changed = [
        name for name in common if old[name].nullable != new[name].nullable
    ]

    if (
        removed
        or type_changed
        or any(not new[name].nullable for name in added)
        or any(not new[name].nullable for name in nullability_changed)
    ):
        classification = BREAKING
    elif added or nullability_changed:
        classification = ADDITIVE
    else:
        classification = NONE

    return SchemaDiff(
        before_version=before.version,
        after_version=after.version,
        added=tuple(added),
        removed=tuple(removed),
        type_changed=tuple(type_changed),
        nullability_changed=tuple(nullability_changed),
        classification=classification,
    )


def order_snapshots(snapshots: Iterable[SchemaSnapshot]) -> list[SchemaSnapshot]:
    """Return ``snapshots`` sorted by numeric version.

    Raises:
        TypeError: If an item is not a :class:`SchemaSnapshot`.
        ValueError: If two snapshots have numerically equal versions.
    """
    materialized = list(snapshots)
    for snapshot in materialized:
        if not isinstance(snapshot, SchemaSnapshot):
            raise TypeError(f"snapshots must be SchemaSnapshot objects, got {type(snapshot).__name__}")
    ordered = sorted(materialized, key=lambda snapshot: snapshot.version_key)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.version_key == current.version_key:
            raise ValueError(
                f"duplicate schema version: {previous.version!r} and {current.version!r}"
            )
    return ordered


def track_evolution(snapshots: Iterable[SchemaSnapshot]) -> list[SchemaDiff]:
    """Order ``snapshots`` by version and diff each consecutive pair."""
    ordered = order_snapshots(snapshots)
    return [diff_schemas(before, after) for before, after in zip(ordered, ordered[1:])]
