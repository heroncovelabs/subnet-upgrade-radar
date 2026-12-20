"""Pairwise Pearson correlation matrix of validator weight series (stdlib only).

A validator weight series is a sequence of finite non-negative numbers: the
weight each validator assigns to one subnet, observed over successive epochs.
:func:`computeWeightCorrelationMatrix` takes a mapping of ``{subnet_key:
weight_series}`` and returns a :class:`WeightCorrelationMatrix` that holds

* ``subnet_keys`` -- the subnets in the report's stable order (ascending
  lexical order of their stripped keys);
* ``matrix`` -- the full, symmetric ``n x n`` correlation matrix aligned with
  ``subnet_keys``.  Diagonal entries are ``1.0`` for every subnet that has a
  well-defined correlation (a series of at least two observations that is not
  constant) and ``None`` otherwise.  Off-diagonal entries are the Pearson
  correlation coefficient ``cov(x, y) / (stdev(x) * stdev(y))`` rounded to
  :data:`CORRELATION_DECIMALS` places, or ``None`` when the pair is
  undefined;
* ``pairwise`` -- one :class:`SubnetWeightCorrelation` per unordered pair of
  subnets, in ``(subnet_a, subnet_b)`` lexicographic order.

Deterministic tie handling
--------------------------
* Subnets are ordered lexically by key, so the row order, the column order
  and the pair order never depend on the insertion order of the input.
* Any pair whose correlation cannot be computed -- the series are of
  different lengths, either series has fewer than two observations, or either
  series is constant (zero variance) -- is recorded as ``None`` (never
  ``nan`` or ``inf``).  A ``None`` entry always means "undefined", so the
  outcome is identical whatever order the series are compared in and a
  perfect negative correlation is reported as ``-1.0``, never conflated with
  a missing value.
* Summary statistics are accumulated with :func:`math.fsum`, deviations are
  rescaled before squaring so extreme finite weights neither overflow nor
  underflow, and every coefficient is clamped to ``[-1.0, 1.0]`` and rounded
  without producing ``-0.0``.

Malformed input raises ``TypeError`` (wrong container or value type) or
``ValueError`` (blank or colliding subnet keys, negative or non-finite
weights).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CORRELATION_DECIMALS",
    "UNDEFINED_CORRELATION",
    "SubnetWeightCorrelation",
    "WeightCorrelationMatrix",
    "computeWeightCorrelationMatrix",
    "compute_weight_correlation_matrix",
    "pearson_correlation",
]

#: Decimal places kept on every reported correlation coefficient.
CORRELATION_DECIMALS = 6

#: Value used for every correlation that cannot be computed.
UNDEFINED_CORRELATION = None


def _round(value: float) -> float:
    """Round ``value`` to :data:`CORRELATION_DECIMALS`, never returning ``-0.0``."""
    return round(value, CORRELATION_DECIMALS) + 0.0


def _subnet_key(value: Any) -> Any:
    """Return ``value`` as a non-blank subnet key, preserving its type.

    ``str`` keys are stripped of surrounding whitespace; non-``str`` scalar
    keys (``int`` netuids, etc.) are returned unchanged.  ``bool``, ``bytes``
    and non-scalar keys are rejected so that the ordering of keys is always
    well defined.
    """
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("subnet key must be a non-empty string")
        return cleaned
    if isinstance(value, bool) or isinstance(value, (bytes, bytearray)):
        raise TypeError(f"subnet key must be a str or int, got {type(value).__name__}")
    if isinstance(value, int):
        return value
    raise TypeError(f"subnet key must be a str or int, got {type(value).__name__}")


def _subnet_key_sort_key(key: Any) -> tuple[str, str]:
    """Total order key so mixed ``str``/numeric subnet keys still sort stably."""
    return (type(key).__name__, str(key))


def _weight(value: Any, subnet: str, position: int) -> float:
    """Return ``value`` as a finite non-negative weight or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"subnet {subnet}: weight at index {position} must be a number, "
            f"got {type(value).__name__}"
        )
    weight = float(value)
    if not math.isfinite(weight):
        raise ValueError(
            f"subnet {subnet}: weight at index {position} must be finite, got {value!r}"
        )
    if weight < 0:
        raise ValueError(
            f"subnet {subnet}: weight at index {position} must be non-negative, got {value!r}"
        )
    return weight


def _parse_series(subnet: str, series: Any) -> tuple[float, ...]:
    """Validate one weight series and return it as a tuple of floats."""
    if isinstance(series, (str, bytes, bytearray)) or isinstance(series, Mapping):
        raise TypeError(f"subnet {subnet}: weight series must be a sequence of numbers")
    if not isinstance(series, Iterable):
        raise TypeError(f"subnet {subnet}: weight series must be an iterable of numbers")
    return tuple(_weight(value, subnet, index) for index, value in enumerate(series))


def _moments(values: tuple[float, ...]) -> tuple[float, list[float], float] | None:
    """Return ``(mean, deviations, rms_spread)`` or ``None`` when unusable.

    A series is unusable when it holds fewer than two observations, all of
    its observations are identical (zero spread), or its spread is too small
    to be represented as a deviation from the mean: no correlation involving
    it can be defined then.

    Deviations are rescaled by the largest one before squaring, so that very
    large or very small finite weights cannot overflow or underflow the float
    arithmetic used to measure the spread.
    """
    count = len(values)
    if count < 2:
        return None
    mean = math.fsum(values) / count
    if all(value == values[0] for value in values):
        return None
    deviations = [value - mean for value in values]
    scale = max(abs(deviation) for deviation in deviations)
    if scale == 0.0 or not math.isfinite(scale):
        return None
    squared = math.fsum((deviation / scale) ** 2 for deviation in deviations) / count
    if squared <= 0.0:
        return None
    spread = scale * math.sqrt(squared)
    if spread <= 0.0 or not math.isfinite(spread):
        return None
    return mean, deviations, spread


def pearson_correlation(left: Iterable[float], right: Iterable[float]) -> float | None:
    """Return the Pearson correlation of two equal-length weight series.

    The result is rounded to :data:`CORRELATION_DECIMALS` places and clamped
    to ``[-1.0, 1.0]``.  ``None`` is returned when the correlation is
    undefined: the series have different lengths, either has fewer than two
    observations, or either is constant.  Both series are validated the same
    way as in :func:`computeWeightCorrelationMatrix`.
    """
    left_values = _parse_series("left", left)
    right_values = _parse_series("right", right)
    return _pairwise_correlation(left_values, right_values)


def _pairwise_correlation(
    left_values: tuple[float, ...], right_values: tuple[float, ...]
) -> float | None:
    if len(left_values) != len(right_values):
        return UNDEFINED_CORRELATION
    left_moments = _moments(left_values)
    right_moments = _moments(right_values)
    if left_moments is None or right_moments is None:
        return UNDEFINED_CORRELATION
    _, left_deviations, left_spread = left_moments
    _, right_deviations, right_spread = right_moments
    # Each deviation is divided by its own root-mean-square spread, so the
    # normalised vectors have unit variance and their mean product (the
    # correlation) lies in [-1, 1]: extreme finite weights can neither
    # overflow nor underflow the arithmetic.
    correlation = math.fsum(
        (a / left_spread) * (b / right_spread)
        for a, b in zip(left_deviations, right_deviations)
    ) / len(left_values)
    if not math.isfinite(correlation):
        return UNDEFINED_CORRELATION
    return _round(max(-1.0, min(1.0, correlation)))


@dataclass(frozen=True)
class SubnetWeightCorrelation:
    """Correlation between the weight series of two subnets.

    Attributes:
        subnet_a: Lower subnet key of the pair, in stable order.
        subnet_b: Higher subnet key of the pair, in stable order.
        correlation: Pearson correlation coefficient rounded to
            :data:`CORRELATION_DECIMALS` places, or ``None`` when the two
            series cannot be correlated (unequal lengths, fewer than two
            observations, or a constant series).
        observations: Number of observations that were compared.
        defined: ``True`` when ``correlation`` is a number.
    """

    subnet_a: str | int
    subnet_b: str | int
    correlation: float | None
    observations: int
    defined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "subnet_a": self.subnet_a,
            "subnet_b": self.subnet_b,
            "correlation": self.correlation,
            "observations": self.observations,
            "defined": self.defined,
        }


@dataclass(frozen=True)
class WeightCorrelationMatrix:
    """Deterministic Pearson correlation matrix across subnet weight series.

    Attributes:
        subnet_keys: Subnet keys in stable (ascending lexical) order.
        matrix: ``n x n`` tuple of tuples; ``matrix[i][j]`` is the correlation
            between ``subnet_keys[i]`` and ``subnet_keys[j]`` (``None`` when
            undefined).  The matrix is symmetric with diagonal ``1.0`` for every
            subnet with a defined correlation and ``None`` otherwise.
        pairwise: One :class:`SubnetWeightCorrelation` per unordered pair of
            subnets, ordered by ``(subnet_a, subnet_b)``.
    """

    subnet_keys: tuple[str | int, ...] = ()
    matrix: tuple[tuple[float | None, ...], ...] = ()
    pairwise: tuple[SubnetWeightCorrelation, ...] = ()

    def __len__(self) -> int:
        return len(self.subnet_keys)

    def correlation(self, subnet_a: Any, subnet_b: Any) -> float | None:
        """Return the correlation of two subnets by key.

        Keys are normalised the same way as the input keys.  Raises
        ``KeyError`` when a key is not part of the matrix.
        """
        first = _subnet_key(subnet_a)
        second = _subnet_key(subnet_b)
        try:
            row = self.subnet_keys.index(first)
        except ValueError:
            raise KeyError(subnet_a) from None
        try:
            column = self.subnet_keys.index(second)
        except ValueError:
            raise KeyError(subnet_b) from None
        return self.matrix[row][column]

    def row(self, subnet: Any) -> dict[str | int, float | None]:
        """Return ``{other_subnet: correlation}`` for one subnet's row."""
        key = _subnet_key(subnet)
        try:
            index = self.subnet_keys.index(key)
        except ValueError:
            raise KeyError(subnet) from None
        return dict(zip(self.subnet_keys, self.matrix[index]))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping with stringified subnet keys."""
        return {
            "subnet_keys": [str(key) for key in self.subnet_keys],
            "matrix": {
                str(row_key): {
                    str(column_key): self.matrix[row][column]
                    for column, column_key in enumerate(self.subnet_keys)
                }
                for row, row_key in enumerate(self.subnet_keys)
            },
            "pairwise": [pair.to_dict() for pair in self.pairwise],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _normalize(series_by_subnet: Any) -> dict[str | int, tuple[float, ...]]:
    """Validate the mapping of subnet keys to weight series."""
    if not isinstance(series_by_subnet, Mapping):
        raise TypeError(
            "series_by_subnet must be a mapping of subnet key to weight series, "
            f"got {type(series_by_subnet).__name__}"
        )
    normalized: dict[str | int, tuple[float, ...]] = {}
    for raw_key, series in series_by_subnet.items():
        key = _subnet_key(raw_key)
        if key in normalized:
            raise ValueError(f"duplicate subnet key {key!r} after normalisation")
        normalized[key] = _parse_series(str(key), series)
    return normalized


def computeWeightCorrelationMatrix(series_by_subnet: Mapping[Any, Iterable[Any]]) -> WeightCorrelationMatrix:
    """Compute the pairwise Pearson correlation matrix of subnet weight series.

    ``series_by_subnet`` maps each subnet key (a non-blank ``str`` or an
    ``int`` netuid) to its weight series -- an iterable of finite non-negative
    numbers.  The mapping may be empty, in which case an empty
    :class:`WeightCorrelationMatrix` is returned.

    The subnets are ordered lexically by their (stripped) keys, so the result
    is identical regardless of the input order.  Correlations that cannot be
    computed are reported as ``None`` (see the module docstring for the exact
    tie rules).  Raises ``TypeError`` for a non-mapping input, a malformed
    subnet key or a non-numeric weight, and ``ValueError`` for blank or
    colliding subnet keys, and negative or non-finite weights.
    """
    series = _normalize(series_by_subnet)
    keys = tuple(sorted(series, key=_subnet_key_sort_key))
    values = [series[key] for key in keys]
    moments = [_moments(item) for item in values]
    count = len(keys)

    matrix: list[list[float | None]] = [[UNDEFINED_CORRELATION] * count for _ in range(count)]
    for index in range(count):
        if moments[index] is not None:
            matrix[index][index] = 1.0

    pairwise: list[SubnetWeightCorrelation] = []
    for first in range(count):
        for second in range(first + 1, count):
            coefficient = _pairwise_correlation(values[first], values[second])
            matrix[first][second] = coefficient
            matrix[second][first] = coefficient
            pairwise.append(
                SubnetWeightCorrelation(
                    subnet_a=keys[first],
                    subnet_b=keys[second],
                    correlation=coefficient,
                    observations=min(len(values[first]), len(values[second])),
                    defined=coefficient is not None,
                )
            )

    return WeightCorrelationMatrix(
        subnet_keys=keys,
        matrix=tuple(tuple(row) for row in matrix),
        pairwise=tuple(pairwise),
    )


compute_weight_correlation_matrix = computeWeightCorrelationMatrix
"""Snake-case alias of :func:`computeWeightCorrelationMatrix` (same function object)."""
