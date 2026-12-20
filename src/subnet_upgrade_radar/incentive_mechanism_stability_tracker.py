"""Track parameter stability across subnet incentive mechanism snapshots.

A *snapshot* is one observation of a subnet's incentive mechanism: an ordered
mapping (or any iterable of ``(name, value)`` pairs) of parameter names to
values, e.g. ``{"emission_split": 50, "kappa": "0.5"}``.  Parameter names are
stripped, case-folded strings.  Values are normalized with :class:`Decimal`
(``int``, ``Decimal``, decimal ``str`` or ``float``; ``bool`` is rejected) so
two spellings of the same number -- ``0.50`` and ``"0.5"`` -- compare equal and
``2`` compares equal to ``2.0``.  A snapshot may be an envelope that carries
the parameter mapping under ``"parameters"``, ``"params"``,
``"hyperparameters"`` or ``"mechanism"``; any other mapping is the parameter
map itself.  A ``(label, mapping)`` tuple with a string label is read as that
mapping.

:func:`trackIncentiveStability` walks the snapshots in the order given -- that
order is the timeline and is never re-sorted -- and compares each snapshot
with the one before it.  For every parameter it reports:

* ``change_count`` -- adjacent transitions in which the parameter's value
  differed by more than the tolerance (which is ``0`` by default, so any
  distinct value counts; a parameter present in every snapshot has
  ``len(snapshots) - 1`` transitions, so ``change_count`` lies in
  ``[0, len(snapshots) - 1]``);
* ``added_count`` / ``removed_count`` -- adjacent transitions in which the
  parameter appeared or disappeared;
* ``absent_count`` -- snapshots that do not define the parameter (so
  ``a -> absent -> b`` is two transitions -- one removal, one addition -- and
  never a value change between the two values);
* ``net_drift`` -- ``last value - first value`` over the range in which the
  parameter is defined, quantized to the drift quantum (the tolerance when it
  is positive, else :data:`DEFAULT_QUANTUM`);
* ``stability_score`` -- a deterministic score in ``[0, 1]``: ``1`` minus the
  instability events (``change_count + absent_count``) divided by the slots
  they can occur in (``transition_count + snapshot_count``), clamped to
  ``[0, 1]`` and quantized to :data:`SCORE_QUANTUM`.  A parameter that never
  changes and is never absent scores ``1``; one that changes on every
  transition scores ``1 - (n - 1) / (2n - 1)``, approaching ``0.5`` from
  above.  When there are no snapshots the score is ``1``.

The :class:`StabilityReport` also carries the snapshot count, every transition
in order (``added`` / ``removed`` / ``changed`` / ``unchanged`` parameter
names), the parameter statistics (ordered by ascending parameter name), the
report status and a deterministic ``report_digest`` -- the BLAKE2b-256 hex
digest of the canonical JSON of every other report field.  When any parameter
has a non-zero ``change_count`` or ``absent_count`` -- equivalently, when the
snapshots disagree on parameter names or values beyond the tolerance -- the
status is ``"unstable"`` and ``unstable_parameters`` lists the offenders in
ascending order; otherwise the status is ``"stable"``.  An empty or single
snapshot sequence has no transitions, so every parameter scores ``1`` and the
status is ``"stable"``.

Everything here is pure: standard library only, no I/O, no clocks, no
randomness.  Decimal arithmetic runs inside the module's own high-precision
context, so the caller's active Decimal context cannot change a result.  Equal
inputs always produce equal reports.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Any

__all__ = [
    "DEFAULT_DECIMALS",
    "DEFAULT_QUANTUM",
    "DEFAULT_TOLERANCE",
    "SCORE_DECIMALS",
    "SCORE_QUANTUM",
    "STATUS_STABLE",
    "STATUS_UNSTABLE",
    "TRANSITION_ADDED",
    "TRANSITION_CHANGED",
    "TRANSITION_REMOVED",
    "TRANSITION_UNCHANGED",
    "ParameterStability",
    "StabilityReport",
    "StabilityTransition",
    "trackIncentiveStability",
    "track_incentive_stability",
]

STATUS_STABLE = "stable"
STATUS_UNSTABLE = "unstable"

TRANSITION_ADDED = "added"
TRANSITION_REMOVED = "removed"
TRANSITION_CHANGED = "changed"
TRANSITION_UNCHANGED = "unchanged"

#: Decimal places kept on ``net_drift`` and on ``StabilityReport.tolerance``.
DEFAULT_DECIMALS = 6

#: Drift quantum used when the tolerance is zero (the default).
DEFAULT_QUANTUM = Decimal(1).scaleb(-DEFAULT_DECIMALS)

#: Default comparison tolerance: exact, so any differing value is a change.
DEFAULT_TOLERANCE = Decimal(0)

#: Decimal places kept on ``ParameterStability.stability_score``.
SCORE_DECIMALS = 6
SCORE_QUANTUM = Decimal(1).scaleb(-SCORE_DECIMALS)

_ZERO = Decimal(0)
_ONE = Decimal(1)
_ENVELOPE_ALIASES = ("parameters", "params", "hyperparameters", "mechanism")
_TOLERANCE_ALIASES = ("tolerance", "epsilon", "tol")
_MISSING = object()

# Caller context precision and exponent limits (for example a low Emax) must
# not make valid inputs fail or change results, so every Decimal is built and
# evaluated under the module's own wide, permissive context.  Values whose
# adjusted exponent falls outside the supported range are rejected as
# ValueError; the broad Emin/Emax keep intermediate products exact.
_MAX_EXPONENT = 999_999
_WIDE = Context(
    prec=60,
    rounding=ROUND_HALF_EVEN,
    Emin=-2 * _MAX_EXPONENT,
    Emax=2 * _MAX_EXPONENT,
    traps=[],
)
# Decimal signals caught and re-reported as ValueError; they are raised by the
# operations above when a trap is enabled, never by the module's own contexts.
_DECIMAL_ERRORS = (InvalidOperation, DivisionByZero, Overflow)


def _fits(value: Decimal) -> bool:
    """Return whether a finite Decimal's exponent is within the supported range."""
    return -_MAX_EXPONENT <= value.adjusted() <= _MAX_EXPONENT


def _decimal(value: Any, field: str) -> Decimal:
    """Coerce ``int``, ``Decimal``, decimal ``str`` or ``float`` to a finite Decimal.

    ``float`` is read through its shortest decimal spelling, so ``0.1`` reads
    as ``Decimal("0.1")``.  Creation runs under a wide, permissive local
    context so a caller's precision, traps or exponent limits cannot change
    how inputs are read.
    """
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a number, got bool")
    if isinstance(value, Decimal):
        source: str | None = str(value)
        result = _ZERO
    elif isinstance(value, int):
        result = Decimal(value)
        source = None
    elif isinstance(value, (float, str)):
        source = repr(value) if isinstance(value, float) else value.strip()
    else:
        raise TypeError(
            f"{field} must be an int, Decimal, float or str, got {type(value).__name__}"
        )
    if source is not None:
        with localcontext(_WIDE):
            try:
                result = Decimal(source)
            except _DECIMAL_ERRORS:
                raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result != 0 and not _fits(result):
        raise ValueError(f"{field} is out of the supported range: {value!r}")
    return result


def _non_negative(value: Any, field: str) -> Decimal:
    """Coerce ``value`` to a finite non-negative Decimal (no negative zero)."""
    result = _decimal(value, field)
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    if result == 0:
        result = _ZERO
    return result


def _quantize(value: Decimal, quantum: Decimal) -> Decimal:
    """Round ``value`` to ``quantum`` half-to-even without context dependence.

    The working precision is sized to cover the whole integer part of
    ``value`` plus the fractional digits of ``quantum``, so values with very
    large or very small exponents quantize exactly like ordinary ones.
    """
    adjusted = value.adjusted() if value != 0 else 0
    quantum_exp = quantum.as_tuple().exponent
    precision = max(1, adjusted - quantum_exp + 4)
    context = Context(
        prec=min(precision, 2 * _MAX_EXPONENT + 20),
        rounding=ROUND_HALF_EVEN,
        Emin=_WIDE.Emin,
        Emax=_WIDE.Emax,
        traps=[],
    )
    with localcontext(context):
        return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def _parameter_name(key: Any) -> str:
    """Return ``key`` as a non-empty, stripped, case-folded parameter name."""
    if not isinstance(key, str):
        raise TypeError(f"parameter names must be strings, got {type(key).__name__}")
    name = key.strip().casefold()
    if not name:
        raise ValueError("parameter names must not be empty")
    return name


def _coalesce_snapshot(snapshot: Any) -> Mapping[Any, Any]:
    """Return the parameter mapping held by one raw snapshot.

    A mapping that carries a mapping under ``"parameters"``, ``"params"``,
    ``"hyperparameters"`` or ``"mechanism"`` is treated as an envelope and
    that inner mapping is the parameter map; any other mapping is the
    parameter map itself.  A ``(label, mapping)`` tuple with a string label
    is read as that mapping; any other iterable of ``(name, value)`` pairs is
    collected into a dict.
    """
    if isinstance(snapshot, Mapping):
        for alias in _ENVELOPE_ALIASES:
            inner = snapshot.get(alias)
            if isinstance(inner, Mapping):
                return inner
        return snapshot
    if isinstance(snapshot, tuple) and len(snapshot) == 2:
        # A ``(label, mapping)`` pair labels a snapshot; the mapping is the
        # parameter map.
        label, body = snapshot
        if isinstance(label, str) and isinstance(body, Mapping):
            return _coalesce_snapshot(body)
    items = list(snapshot)
    result: dict[Any, Any] = {}
    for item in items:
        if isinstance(item, (str, bytes, bytearray)):
            raise TypeError("each snapshot item must be a (name, value) pair")
        try:
            key, value = item
        except (TypeError, ValueError):
            raise TypeError("each snapshot item must be a (name, value) pair") from None
        result[key] = value
    return result


def _normalize_snapshot(snapshot: Any, index: int) -> dict[str, Decimal]:
    """Return ``{parameter name: Decimal value}`` for one raw snapshot."""
    if isinstance(snapshot, (str, bytes, bytearray, int, float, Decimal, bool)) or snapshot is None:
        raise TypeError(
            f"snapshot {index} must be a mapping or an iterable of (name, value) pairs"
        )
    try:
        raw = _coalesce_snapshot(snapshot)
    except TypeError as exc:
        raise TypeError(f"snapshot {index}: {exc}") from None
    result: dict[str, Decimal] = {}
    for key, value in raw.items():
        name = _parameter_name(key)
        if name in result:
            raise ValueError(f"snapshot {index} defines parameter {name!r} more than once")
        result[name] = _decimal(value, f"snapshot {index} parameter {name!r}")
    return result


def _subtract(before: Decimal, after: Decimal) -> Decimal:
    """Return the exact ``after - before`` for validated in-range operands.

    Parsed exponents are capped at :data:`_MAX_EXPONENT`, so the working
    context spans twice that bound (plus the operands' digit counts) and
    aligning the two numbers never overflows or rounds.
    """
    before_exp = before.adjusted() if before != 0 else 0
    after_exp = after.adjusted() if after != 0 else 0
    precision = max(before_exp, after_exp) - min(before_exp, after_exp)
    precision += max(len(before.as_tuple().digits), len(after.as_tuple().digits)) + 2
    context = Context(
        prec=min(precision, 2 * _MAX_EXPONENT + 20),
        rounding=ROUND_HALF_EVEN,
        Emin=_WIDE.Emin,
        Emax=_WIDE.Emax,
        traps=[],
    )
    with localcontext(context):
        result = after - before
    if result.is_nan() or result.is_infinite():
        raise ValueError(f"cannot subtract {before!r} from {after!r}")
    return result


def _same_value(before: Decimal, after: Decimal, tolerance: Decimal) -> bool:
    """Return whether ``before`` and ``after`` differ by at most ``tolerance``."""
    difference = _subtract(before, after)
    if difference < 0:
        difference = -difference
    return difference <= tolerance


@dataclass(frozen=True)
class StabilityTransition:
    """Comparison of one snapshot with the snapshot before it.

    ``index`` is the position of the newer snapshot in the input sequence.
    ``added``, ``removed``, ``changed`` and ``unchanged`` hold parameter names
    in ascending lexical order; a parameter whose value moved within the
    comparison tolerance is ``unchanged``.
    """

    index: int
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]
    unchanged: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary view of the transition."""
        return {
            "index": self.index,
            "added": list(self.added),
            "removed": list(self.removed),
            "changed": list(self.changed),
            "unchanged": list(self.unchanged),
        }


@dataclass(frozen=True)
class ParameterStability:
    """Stability statistics for one parameter across all snapshots.

    Attributes:
        name: Case-folded parameter name.
        first_value: Value in the earliest snapshot that defines the parameter.
        last_value: Value in the latest snapshot that defines the parameter.
        change_count: Adjacent transitions in which the value differed beyond
            the tolerance.
        added_count: Adjacent transitions in which the parameter appeared
            after being absent.
        removed_count: Adjacent transitions in which the parameter went absent.
        absent_count: Snapshots that do not define the parameter.
        net_drift: ``last_value - first_value`` quantized to the drift
            quantum; zero when the parameter never changes value.
        stability_score: Deterministic score in ``[0, 1]``, quantized to
            :data:`SCORE_QUANTUM`: ``1`` minus ``change_count + absent_count``
            over ``transition_count + snapshot_count``.  ``1`` when the
            parameter never changes and is never absent.
    """

    name: str
    first_value: Decimal
    last_value: Decimal
    change_count: int
    added_count: int
    removed_count: int
    absent_count: int
    net_drift: Decimal
    stability_score: Decimal

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary view of the parameter."""
        return {
            "name": self.name,
            "first_value": str(self.first_value),
            "last_value": str(self.last_value),
            "change_count": self.change_count,
            "added_count": self.added_count,
            "removed_count": self.removed_count,
            "absent_count": self.absent_count,
            "net_drift": str(self.net_drift),
            "stability_score": str(self.stability_score),
        }


@dataclass(frozen=True)
class StabilityReport:
    """Result of :func:`trackIncentiveStability`.

    Attributes:
        snapshot_count: Number of snapshots that were compared.
        transition_count: Number of adjacent transitions, ``snapshot_count - 1``.
        parameter_count: Number of distinct parameters seen in any snapshot.
        tolerance: Comparison tolerance the report was computed with.
        parameters: One :class:`ParameterStability` per parameter, ordered by
            ascending parameter name.
        transitions: One :class:`StabilityTransition` per adjacent snapshot
            pair, in timeline order.
        parameter_names: The parameter names in the order of ``parameters``.
        report_digest: Deterministic hex digest of the canonical report body
            (all fields except ``report_digest``).
        status: ``"stable"`` when no parameter is unstable, else ``"unstable"``.
        unstable_parameters: Names of parameters with a non-zero
            ``change_count`` or ``absent_count``, in ascending order.

    Convenience views: :meth:`parameter` looks one entry up by name;
    :attr:`stable_parameters`, :attr:`change_counts`, :attr:`net_drifts`,
    :attr:`stability_scores` and :attr:`total_changes` summarize the report.
    """

    snapshot_count: int
    transition_count: int
    parameter_count: int
    tolerance: Decimal
    parameters: tuple[ParameterStability, ...]
    transitions: tuple[StabilityTransition, ...]
    parameter_names: tuple[str, ...] = field(default=())
    report_digest: str = field(default="")
    status: str = field(default=STATUS_STABLE)
    unstable_parameters: tuple[str, ...] = field(default=())

    def parameter(self, name: str) -> ParameterStability | None:
        """Return the statistics for ``name`` (case-folded), or ``None``."""
        wanted = name.strip().casefold()
        for entry in self.parameters:
            if entry.name == wanted:
                return entry
        return None

    @property
    def stable_parameters(self) -> tuple[str, ...]:
        """Names of parameters with a full stability score and no absence."""
        return tuple(
            entry.name
            for entry in self.parameters
            if entry.change_count == 0 and entry.absent_count == 0
        )

    @property
    def total_changes(self) -> int:
        """Sum of ``change_count`` over every parameter in the report."""
        return sum(entry.change_count for entry in self.parameters)

    @property
    def change_counts(self) -> dict[str, int]:
        """``{parameter name: change_count}`` in parameter-name order."""
        return {entry.name: entry.change_count for entry in self.parameters}

    @property
    def net_drifts(self) -> dict[str, Decimal]:
        """``{parameter name: net_drift}`` in parameter-name order."""
        return {entry.name: entry.net_drift for entry in self.parameters}

    @property
    def stability_scores(self) -> dict[str, Decimal]:
        """``{parameter name: stability_score}`` in parameter-name order."""
        return {entry.name: entry.stability_score for entry in self.parameters}

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical, JSON-friendly dictionary view of the report."""
        body = _body_dict(
            snapshot_count=self.snapshot_count,
            transition_count=self.transition_count,
            parameter_count=self.parameter_count,
            tolerance=self.tolerance,
            parameters=self.parameters,
            transitions=self.transitions,
            parameter_names=self.parameter_names,
            status=self.status,
            unstable_parameters=self.unstable_parameters,
        )
        body["report_digest"] = self.report_digest
        return body


def _transition(index: int, before: Mapping[str, Decimal], after: Mapping[str, Decimal],
                tolerance: Decimal) -> StabilityTransition:
    """Compare two normalized snapshots into a :class:`StabilityTransition`."""
    added: list[str] = []
    removed: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            added.append(name)
        elif name not in after:
            removed.append(name)
        elif _same_value(before[name], after[name], tolerance):
            unchanged.append(name)
        else:
            changed.append(name)
    return StabilityTransition(
        index=index,
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
        unchanged=tuple(unchanged),
    )


def _parameter_statistics(
    names: Iterable[str],
    snapshots: list[dict[str, Decimal]],
    tolerance: Decimal,
    drift_quantum: Decimal,
) -> list[ParameterStability]:
    """Compute ordered :class:`ParameterStability` entries for ``names``."""
    total = len(snapshots)
    transitions = total - 1
    entries: list[ParameterStability] = []
    zero_drift = _quantize(_ZERO, drift_quantum)
    for name in sorted(names):
        values = [snapshot[name] for snapshot in snapshots if name in snapshot]
        first, last = values[0], values[-1]
        change_count = 0
        added_count = 0
        removed_count = 0
        absent_count = 0
        for index, snapshot in enumerate(snapshots):
            present = name in snapshot
            if not present:
                absent_count += 1
            if index == 0:
                continue
            was_present = name in snapshots[index - 1]
            if present and not was_present:
                added_count += 1
            elif was_present and not present:
                removed_count += 1
            elif present and not _same_value(snapshots[index - 1][name], snapshot[name], tolerance):
                change_count += 1
        if last == first:
            drift = zero_drift
        else:
            exact = _subtract(first, last)
            drift = _quantize(exact, drift_quantum)
        score = _ONE
        slots = transitions + total
        with localcontext(_WIDE):
            if slots:
                events = Decimal(change_count + absent_count)
                score = _ONE - events / Decimal(slots)
        if score < _ZERO:
            score = _ZERO
        elif score > _ONE:
            score = _ONE
        entries.append(
            ParameterStability(
                name=name,
                first_value=first,
                last_value=last,
                change_count=change_count,
                added_count=added_count,
                removed_count=removed_count,
                absent_count=absent_count,
                net_drift=drift,
                stability_score=_quantize(score, SCORE_QUANTUM),
            )
        )
    return entries


def _canonical_json(value: Any) -> str:
    """Return ``value`` as canonical, ASCII JSON with sorted keys."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _body_dict(
    snapshot_count: int,
    transition_count: int,
    parameter_count: int,
    tolerance: Decimal,
    parameters: tuple[ParameterStability, ...],
    transitions: tuple[StabilityTransition, ...],
    parameter_names: tuple[str, ...],
    status: str,
    unstable_parameters: tuple[str, ...],
) -> dict[str, Any]:
    """Return the canonical report body used for equality and the digest."""
    return {
        "snapshot_count": snapshot_count,
        "transition_count": transition_count,
        "parameter_count": parameter_count,
        "tolerance": str(tolerance),
        "parameters": [entry.to_dict() for entry in parameters],
        "transitions": [entry.to_dict() for entry in transitions],
        "parameter_names": list(parameter_names),
        "status": status,
        "unstable_parameters": list(unstable_parameters),
    }


def trackIncentiveStability(snapshots: Iterable[Any], **options: Any) -> StabilityReport:
    """Track parameter stability across an ordered sequence of snapshots.

    ``snapshots`` is an iterable of snapshots in timeline order (see the module
    docstring for accepted snapshot shapes); strings, bytes and numbers are
    rejected.  A mapping is also accepted as ``{snapshot id: snapshot}`` and
    its values are compared in insertion order.  The keyword-only option
    ``tolerance`` (alias ``epsilon``) sets the absolute comparison tolerance
    used for change detection and the ``net_drift`` quantum (when positive);
    it defaults to :data:`DEFAULT_TOLERANCE` (zero, i.e. exact comparison)
    and must be non-negative.

    Returns:
        A :class:`StabilityReport` with per-parameter change counts, net drift,
        stability scores, the ordered transitions, the status and the
        deterministic ``report_digest``.

    Raises:
        TypeError: if ``snapshots`` is not an iterable of snapshots, a snapshot
            is malformed, a parameter name is not a string, or a value is a
            ``bool`` or an unsupported type.
        ValueError: if the tolerance is negative or non-finite, a parameter
            name is empty, a snapshot defines the same parameter twice, or a
            value is not a finite Decimal.
    """
    tolerance_raw = _MISSING
    for alias in _TOLERANCE_ALIASES:
        if alias in options:
            tolerance_raw = options.pop(alias)
            break
    if options:
        unknown = ", ".join(sorted(options))
        raise TypeError(f"trackIncentiveStability got unexpected keyword argument(s): {unknown}")
    tolerance = DEFAULT_TOLERANCE if tolerance_raw is _MISSING else _non_negative(
        tolerance_raw, "tolerance"
    )
    # A zero tolerance cannot double as a drift quantum, so the default
    # quantum is used for reported drifts and the echoed tolerance.
    drift_quantum = tolerance if tolerance > _ZERO else DEFAULT_QUANTUM
    reported_tolerance = _quantize(tolerance, drift_quantum)

    if isinstance(snapshots, (str, bytes, bytearray, int, float, Decimal, bool)) or snapshots is None:
        raise TypeError("snapshots must be an iterable of snapshots")
    if isinstance(snapshots, Mapping):
        # A mapping of snapshot id -> snapshot mapping is accepted; insertion
        # order is the timeline.
        raw_snapshots = list(snapshots.values())
    else:
        try:
            raw_snapshots = list(snapshots)
        except TypeError:
            raise TypeError(
                f"snapshots must be an iterable of snapshots, got {type(snapshots).__name__}"
            ) from None

    normalized = [_normalize_snapshot(snapshot, index) for index, snapshot in enumerate(raw_snapshots)]
    names = sorted({name for snapshot in normalized for name in snapshot})

    transitions = tuple(
        _transition(index, normalized[index - 1], normalized[index], tolerance)
        for index in range(1, len(normalized))
    )
    entries = tuple(_parameter_statistics(names, normalized, tolerance, drift_quantum))
    unstable = tuple(
        entry.name
        for entry in entries
        if entry.change_count != 0 or entry.absent_count != 0
    )
    status = STATUS_UNSTABLE if unstable else STATUS_STABLE
    parameter_names = tuple(entry.name for entry in entries)

    body = _body_dict(
        snapshot_count=len(normalized),
        transition_count=len(transitions),
        parameter_count=len(entries),
        tolerance=reported_tolerance,
        parameters=entries,
        transitions=transitions,
        parameter_names=parameter_names,
        status=status,
        unstable_parameters=unstable,
    )
    digest = hashlib.blake2b(_canonical_json(body).encode("utf-8"), digest_size=32).hexdigest()

    return StabilityReport(
        snapshot_count=len(normalized),
        transition_count=len(transitions),
        parameter_count=len(entries),
        tolerance=reported_tolerance,
        parameters=entries,
        transitions=transitions,
        parameter_names=parameter_names,
        report_digest=digest,
        status=status,
        unstable_parameters=unstable,
    )


#: Snake-case alias for :func:`trackIncentiveStability`.
track_incentive_stability = trackIncentiveStability
