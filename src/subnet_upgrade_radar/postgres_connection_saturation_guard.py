"""PgBouncer pool saturation and wait-queue alerts (pure stdlib, deterministic).

A PgBouncer (or PgBouncer-protocol) pool is described by a
:class:`PoolSnapshot` holding the counters an operator reads from the
``SHOW POOLS`` and ``SHOW STATS`` admin views for one database:

* ``active_clients`` -- client connections currently checked out of the pool,
* ``waiting_clients`` -- client connections queued for a server connection,
* ``idle_servers`` / ``used_servers`` -- server connections in the pool,
* ``max_client_conn`` -- hard cap on simultaneous client connections,
* ``pool_size`` -- configured server connections for the pool,
* ``reserve_pool`` -- extra server connections made available once the pool
  is saturated,
* ``max_wait_ms`` / ``avg_wait_ms`` -- worst and mean queue wait of the
  clients still waiting.

The monitor turns those counters into :class:`PoolAlert` records:

* ``active_ratio`` -- ``active_clients / max_client_conn``.  The signal is
  silent when no ``max_client_conn`` cap was stated (or the cap is ``0``),
  so a caller without a cap simply gets no ratio-based alert.
* ``server_utilisation`` -- ``active_clients / server_conn_limit`` with
  ``server_conn_limit = pool_size`` when supplied, else ``reserve_pool``
  when a reserve is known.  Silent when neither is stated.
* ``waiting_clients`` -- queued client connections: any non-zero queue is at
  least a ``warning``.
* ``max_wait_ms`` / ``avg_wait_ms`` -- client wait latency in milliseconds:
  any non-zero wait at or above the warning threshold is reported.

Alert tiers share one shape across every signal so callers can sort and
deduplicate uniformly:

* ``warning`` -- a metric reached its warning threshold,
* ``critical`` -- a metric reached its critical threshold.

Thresholds are inclusive: a reading exactly at a threshold reaches that
tier.  The defaults are :data:`DEFAULT_MAX_ACTIVE_RATIO` (``0.80`` warning,
``0.90`` critical), :data:`DEFAULT_POOL_SATURATION` (``0.85`` / ``0.95``),
:data:`DEFAULT_WAITING_CLIENTS` (``1`` / ``10``), :data:`DEFAULT_MAX_WAIT_MS`
(``1_000`` / ``5_000`` ms) and :data:`DEFAULT_AVG_WAIT_MS` (``500`` /
``2_000`` ms).  Every group can be overridden per call through
:class:`PoolThresholds`.

A pool that is over capacity -- ``active_clients > max_client_conn`` -- is
always ``critical`` on its ``active_ratio`` alert (the reported threshold is
then the cap itself, a ratio of ``1``) and any ``waiting_clients`` alert, so
a saturated pool never depends on threshold tuning to be flagged.  Alerts
are emitted in a fixed signal order -- ``active_ratio``,
``server_utilisation``, ``waiting_clients``, ``max_wait_ms``, ``avg_wait_ms``
-- and a pool's alerts keep that order in the returned list.  Results are
sorted by pool name (case-insensitive, unnamed pools first) and then by
signal, so the order in which snapshots are supplied never changes the
output.

Every snapshot may also carry a ``name`` (the pool or database name, a
non-empty string after stripping) and a ``timestamp`` (a string or numeric
observation marker).  Neither is used for arithmetic; both are echoed on
every alert so a caller can group by pool and de-duplicate per observation.

Everything here is pure Python: no I/O, no clocks, no randomness, no
external packages.  Invalid input raises ``TypeError`` (wrong type) or
``ValueError`` (out-of-range or malformed value) before any alert is built;
caller inputs are never mutated.

Example::

    guard = PostgresConnectionSaturationGuard()
    alerts = guard.check(pool_snapshot)
    report = guard.report(pool_snapshot)
    assert report["severity"] == "critical"
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

__all__ = [
    "DEFAULT_AVG_WAIT_MS",
    "DEFAULT_MAX_ACTIVE_RATIO",
    "DEFAULT_MAX_WAIT_MS",
    "DEFAULT_POOL_SATURATION",
    "DEFAULT_WAITING_CLIENTS",
    "SIGNAL_ACTIVE_RATIO",
    "SIGNAL_AVG_WAIT_MS",
    "SIGNAL_MAX_WAIT_MS",
    "SIGNAL_SERVER_UTILISATION",
    "SIGNAL_WAITING_CLIENTS",
    "SIGNALS",
    "SEVERITIES",
    "SEVERITY_CRITICAL",
    "SEVERITY_OK",
    "SEVERITY_WARNING",
    "PoolAlert",
    "PoolSnapshot",
    "PoolThresholds",
    "PostgresConnectionSaturationGuard",
    "build_pool_alerts",
    "summarise_pool_alerts",
]

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

SEVERITY_OK = "ok"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

SEVERITIES: tuple[str, ...] = (SEVERITY_WARNING, SEVERITY_CRITICAL)
"""Alert tiers from least to most severe (``ok`` is never emitted as an alert)."""

_SEVERITY_RANK = {SEVERITY_OK: 0, SEVERITY_WARNING: 1, SEVERITY_CRITICAL: 2}

SIGNAL_ACTIVE_RATIO = "active_ratio"
SIGNAL_SERVER_UTILISATION = "server_utilisation"
SIGNAL_WAITING_CLIENTS = "waiting_clients"
SIGNAL_MAX_WAIT_MS = "max_wait_ms"
SIGNAL_AVG_WAIT_MS = "avg_wait_ms"

SIGNALS: tuple[str, ...] = (
    SIGNAL_ACTIVE_RATIO,
    SIGNAL_SERVER_UTILISATION,
    SIGNAL_WAITING_CLIENTS,
    SIGNAL_MAX_WAIT_MS,
    SIGNAL_AVG_WAIT_MS,
)
"""Signals in the fixed emission order."""

DEFAULT_MAX_ACTIVE_RATIO: tuple[Decimal, Decimal] = (Decimal("0.80"), Decimal("0.90"))
"""``(warning, critical)`` thresholds for ``active_clients / max_client_conn``."""

DEFAULT_POOL_SATURATION: tuple[Decimal, Decimal] = (Decimal("0.85"), Decimal("0.95"))
"""``(warning, critical)`` thresholds for server connection utilisation."""

DEFAULT_WAITING_CLIENTS: tuple[int, int] = (1, 10)
"""``(warning, critical)`` thresholds for queued client connections."""

DEFAULT_MAX_WAIT_MS: tuple[int, int] = (1_000, 5_000)
"""``(warning, critical)`` thresholds for the worst client wait, in milliseconds."""

DEFAULT_AVG_WAIT_MS: tuple[int, int] = (500, 2_000)
"""``(warning, critical)`` thresholds for the mean client wait, in milliseconds."""

# Quotients are evaluated with far more digits than are ever displayed so the
# caller's Decimal context cannot move a value across a threshold.
_QUOTIENT_PREC = 60
_UNIT = Decimal(1)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_THOUSAND = Decimal(1000)

# Mapping keys are matched case-insensitively after stripping.  Keys listed
# for a field are its accepted spellings; the first spelling is canonical.
# No key is listed for two fields: ``reserve`` is the boolean flag and
# ``reserve_pool`` is the int pool size, so neither key can be misread.
_KEY_TO_FIELD: dict[str, tuple[str, ...]] = {
    "name": ("name", "pool", "database", "db"),
    "timestamp": ("timestamp", "observed_at", "collected_at"),
    "active_clients": ("active_clients", "cl_active", "active"),
    "waiting_clients": ("waiting_clients", "cl_waiting", "waiting"),
    "idle_servers": ("idle_servers", "sv_idle", "idle"),
    "used_servers": ("used_servers", "sv_used", "used"),
    "max_client_conn": ("max_client_conn", "client_conn_limit"),
    "pool_size": ("pool_size", "default_pool_size", "server_conn_limit"),
    "reserve_pool": ("reserve_pool", "reserve_pool_size"),
    "max_wait_ms": ("max_wait_ms", "max_wait"),
    "avg_wait_ms": ("avg_wait_ms", "avg_wait"),
    "reserve": ("reserve",),
}
_ALIAS_TO_FIELD: dict[str, str] = {
    alias: field for field, aliases in _KEY_TO_FIELD.items() for alias in aliases
}
if len(_ALIAS_TO_FIELD) != sum(len(names) for names in _KEY_TO_FIELD.values()):
    raise AssertionError("pool snapshot key aliases must be unique per field")

_SNAPSHOT_FIELDS: tuple[str, ...] = (
    "name",
    "active_clients",
    "waiting_clients",
    "idle_servers",
    "used_servers",
    "max_client_conn",
    "pool_size",
    "reserve_pool",
    "max_wait_ms",
    "avg_wait_ms",
    "reserve",
    "timestamp",
)
_OPTIONAL_COUNTER_FIELDS: tuple[str, ...] = (
    "idle_servers",
    "used_servers",
    "max_client_conn",
    "pool_size",
    "reserve_pool",
    "max_wait_ms",
    "avg_wait_ms",
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _non_negative_int(value: Any, field: str) -> int:
    """Return ``value`` as a non-negative ``int`` or raise ``TypeError``/``ValueError``."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an int, got bool")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field} must be an integer, got {value!r}")
        value = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or not text.isascii() or not text.isdigit():
            raise ValueError(f"{field} must be a non-negative integer, got {value!r}")
        value = int(text)
    if not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    return value


def _optional_counter(value: Any, field: str) -> int | None:
    """Return ``None`` for an unstated counter, else a validated non-negative int."""
    if value is None:
        return None
    return _non_negative_int(value, field)


def _positive_int(value: Any, field: str) -> int:
    """Return ``value`` as an ``int`` >= 1."""
    number = _non_negative_int(value, field)
    if number < 1:
        raise ValueError(f"{field} must be >= 1, got {number}")
    return number


def _ratio(value: Any, field: str) -> Decimal:
    """Return ``value`` as a finite ``Decimal`` in ``[0, 1]``."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a number, got bool")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, float, str)):
        try:
            result = Decimal(str(value).strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid number, got {value!r}") from None
    else:
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    if not result.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result < _ZERO or result > _UNIT:
        raise ValueError(f"{field} must be in [0, 1], got {value!r}")
    return result


def _name(value: Any, field: str = "name") -> str | None:
    """Return a stripped non-empty string, or ``None`` when the name is absent."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    return text


def _timestamp(value: Any) -> str | None:
    """Return the observation marker as text, or ``None`` when absent."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("timestamp must be a string or number, got bool")
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value == value:  # NaN
            raise ValueError("timestamp must be finite")
        return str(value)
    raise TypeError(f"timestamp must be a string or number, got {type(value).__name__}")


def _ratio_quotient(numerator: int, denominator: int) -> Decimal:
    """Return ``numerator / denominator`` under the module's wide precision."""
    with localcontext() as ctx:
        ctx.prec = _QUOTIENT_PREC
        return +Decimal(numerator) / Decimal(denominator)


def _percent_text(ratio: Decimal) -> str:
    """Render a ratio in ``[0, 1]`` as a percentage (``Decimal('0.80') -> '80'``)."""
    with localcontext() as ctx:
        ctx.prec = _QUOTIENT_PREC
        value = (ratio * _HUNDRED).normalize()
    return format(value, "f")


def _seconds_text(ms: int) -> str:
    """Render milliseconds as seconds without float noise (``1500 -> '1.5'``)."""
    with localcontext() as ctx:
        ctx.prec = _QUOTIENT_PREC
        value = (Decimal(ms) / _THOUSAND).normalize()
    return format(value, "f")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolSnapshot:
    """Counters for one PgBouncer pool at one observation point.

    Attributes:
        active_clients: Client connections currently checked out of the pool.
        waiting_clients: Client connections queued for a server connection.
        name: Pool (database) name used to order and label alerts.
        idle_servers: Idle server connections in the pool, when known.
        used_servers: In-use server connections, when known.
        max_client_conn: Hard cap on simultaneous client connections.
        pool_size: Configured server connections for the pool.
        reserve_pool: Extra server connections available when the pool is
            saturated; stands in as the server connection limit when
            ``pool_size`` is absent.
        max_wait_ms: Worst client wait observed for the sample, in ms.
        avg_wait_ms: Mean client wait observed for the sample, in ms.
        reserve: Whether the pool has touched its reserve pool.
        timestamp: Free-form observation marker echoed onto alerts.
    """

    active_clients: int = 0
    waiting_clients: int = 0
    name: str | None = None
    idle_servers: int | None = None
    used_servers: int | None = None
    max_client_conn: int | None = None
    pool_size: int | None = None
    reserve_pool: int | None = None
    max_wait_ms: int | None = None
    avg_wait_ms: int | None = None
    reserve: bool | None = None
    timestamp: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "active_clients", _non_negative_int(self.active_clients, "active_clients")
        )
        object.__setattr__(
            self, "waiting_clients", _non_negative_int(self.waiting_clients, "waiting_clients")
        )
        object.__setattr__(self, "name", _name(self.name))
        for field in _OPTIONAL_COUNTER_FIELDS:
            object.__setattr__(
                self, field, _optional_counter(getattr(self, field), field)
            )
        if self.reserve is not None and not isinstance(self.reserve, bool):
            raise TypeError(f"reserve must be a bool, got {type(self.reserve).__name__}")
        object.__setattr__(self, "timestamp", _timestamp(self.timestamp))

    # -- derived values -----------------------------------------------------

    @property
    def total_servers(self) -> int | None:
        """``idle_servers + used_servers`` when both are known, else ``None``."""
        if self.idle_servers is None or self.used_servers is None:
            return None
        return self.idle_servers + self.used_servers

    @property
    def active_ratio(self) -> Decimal | None:
        """``active_clients / max_client_conn``; ``None`` when the cap is unstated."""
        if self.max_client_conn is None or self.max_client_conn == 0:
            return None
        return _ratio_quotient(self.active_clients, self.max_client_conn)

    @property
    def server_conn_limit(self) -> int | None:
        """Server connections available: ``pool_size``, else ``reserve_pool``."""
        if self.pool_size is not None:
            return self.pool_size
        return self.reserve_pool

    @property
    def server_utilisation(self) -> Decimal | None:
        """``active_clients / server_conn_limit``; ``None`` when the limit is unstated."""
        limit = self.server_conn_limit
        if limit is None or limit == 0:
            return None
        return _ratio_quotient(self.active_clients, limit)

    @property
    def over_capacity(self) -> bool:
        """Whether a ``max_client_conn`` cap is stated and exceeded by active clients."""
        return self.max_client_conn is not None and self.active_clients > self.max_client_conn

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PoolSnapshot:
        """Build a snapshot from a ``SHOW POOLS``-style mapping.

        Keys are matched case-insensitively against the documented field
        names and their ``SHOW POOLS`` spellings (``cl_active``,
        ``cl_waiting``, ``sv_idle``, ``sv_used``, ``default_pool_size``,
        ``reserve_pool_size`` and so on).  Unknown keys raise ``ValueError``
        so a typo cannot read as zero.  A field supplied twice with
        conflicting values raises ``ValueError``; the same value twice is
        accepted.
        """
        if not isinstance(raw, Mapping):
            raise TypeError(f"snapshot must be a mapping, got {type(raw).__name__}")
        values: dict[str, Any] = {}
        for key, value in raw.items():
            if not isinstance(key, str):
                raise TypeError(f"snapshot keys must be strings, got {type(key).__name__}")
            field = _ALIAS_TO_FIELD.get(key.strip().lower())
            if field is None:
                raise ValueError(f"unknown pool snapshot field {key!r}")
            if field in values and values[field] != value:
                raise ValueError(f"snapshot gives {field!r} more than once with different values")
            values[field] = value
        return cls(**{field: values[field] for field in _SNAPSHOT_FIELDS if field in values})

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serialisable view of the counters."""
        return {field: getattr(self, field) for field in _SNAPSHOT_FIELDS}


def _threshold_pair(value: Any, field: str) -> tuple[Any, Any]:
    """Return a two-item ``(warning, critical)`` pair from any iterable."""
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{field} must be a (warning, critical) pair")
    items = tuple(value)
    if len(items) != 2:
        raise ValueError(f"{field} must contain exactly two thresholds")
    return items[0], items[1]


@dataclass(frozen=True)
class PoolThresholds:
    """Warning and critical thresholds for the pool saturation signals.

    Each tuple is ``(warning, critical)`` and must strictly increase, in the
    unit the signal is measured in: ratios in ``(0, 1]``, queue counts and
    millisecond waits at least ``1``.  Ratios accept ``Decimal``, ``int``,
    ``float`` or numeric strings and are kept as ``Decimal``; counts accept
    non-negative integers.

    Attributes:
        max_active_ratio: Thresholds for ``active_clients / max_client_conn``.
        pool_saturation: Thresholds for ``active_clients / server_conn_limit``.
        waiting_clients: Thresholds for queued client connections.
        max_wait_ms: Thresholds for the worst client wait, in milliseconds.
        avg_wait_ms: Thresholds for the mean client wait, in milliseconds.
    """

    max_active_ratio: tuple[Any, Any] = DEFAULT_MAX_ACTIVE_RATIO
    pool_saturation: tuple[Any, Any] = DEFAULT_POOL_SATURATION
    waiting_clients: tuple[Any, Any] = DEFAULT_WAITING_CLIENTS
    max_wait_ms: tuple[Any, Any] = DEFAULT_MAX_WAIT_MS
    avg_wait_ms: tuple[Any, Any] = DEFAULT_AVG_WAIT_MS

    def __post_init__(self) -> None:
        for field in ("max_active_ratio", "pool_saturation"):
            warning, critical = _threshold_pair(getattr(self, field), field)
            object.__setattr__(
                self,
                field,
                (
                    _ratio(warning, f"{field} warning"),
                    _ratio(critical, f"{field} critical"),
                ),
            )
        for field in ("waiting_clients", "max_wait_ms", "avg_wait_ms"):
            warning, critical = _threshold_pair(getattr(self, field), field)
            object.__setattr__(
                self,
                field,
                (
                    _positive_int(warning, f"{field} warning"),
                    _positive_int(critical, f"{field} critical"),
                ),
            )
        for field in (
            "max_active_ratio",
            "pool_saturation",
            "waiting_clients",
            "max_wait_ms",
            "avg_wait_ms",
        ):
            warning, critical = getattr(self, field)
            if critical <= warning:
                raise ValueError(
                    f"{field} critical threshold must be greater than its warning threshold"
                )

    def to_dict(self) -> dict[str, list[str]]:
        """Return the thresholds as JSON-serialisable ``[warning, critical]`` lists."""
        return {
            "max_active_ratio": [str(v) for v in self.max_active_ratio],
            "pool_saturation": [str(v) for v in self.pool_saturation],
            "waiting_clients": [str(v) for v in self.waiting_clients],
            "max_wait_ms": [str(v) for v in self.max_wait_ms],
            "avg_wait_ms": [str(v) for v in self.avg_wait_ms],
        }


@dataclass(frozen=True)
class PoolAlert:
    """One threshold breach on a PgBouncer pool.

    Attributes:
        pool: Pool name, or ``None`` when the snapshot was unnamed.
        severity: ``warning`` or ``critical``.
        signal: One of :data:`SIGNALS`.
        value: The measured value (a ratio for the ratio signals, a count or
            millisecond value otherwise).
        threshold: The threshold the tier was reached at, in ``value``'s unit.
            For a ratio alert raised by exceeding the client cap this is the
            cap itself (``1``); for a ``waiting_clients`` warning it is the
            zero-queue boundary (``0``) and for its critical tier it is the
            configured critical queue size.
        detail: One-line human-readable explanation.
        timestamp: Observation marker echoed from the snapshot.
    """

    pool: str | None
    severity: str
    signal: str
    value: Any
    threshold: Any
    detail: str
    timestamp: str | None = None

    @property
    def dedup_key(self) -> str:
        """Stable identifier for the (pool, signal, tier) breach."""
        pool = "*" if self.pool is None else self.pool
        return f"{pool}:{self.signal}:{self.severity}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the alert."""
        return {
            "pool": self.pool,
            "severity": self.severity,
            "signal": self.signal,
            "value": str(self.value),
            "threshold": str(self.threshold),
            "detail": self.detail,
            "timestamp": self.timestamp,
            "dedup_key": self.dedup_key,
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _pool_label(pool: str | None) -> str:
    return "<unnamed pool>" if pool is None else pool


def _tier(value: Any, thresholds: tuple[Any, Any]) -> str | None:
    """Return the most severe tier ``value`` reaches, or ``None``."""
    warning, critical = thresholds
    if value >= critical:
        return SEVERITY_CRITICAL
    if value >= warning:
        return SEVERITY_WARNING
    return None


def _alerts_for_snapshot(snapshot: PoolSnapshot, thresholds: PoolThresholds) -> list[PoolAlert]:
    """Return the alerts for one snapshot in :data:`SIGNALS` order."""
    pool = snapshot.name
    label = _pool_label(pool)
    timestamp = snapshot.timestamp
    alerts: list[PoolAlert] = []

    def add(signal: str, severity: str, value: Any, threshold: Any, detail: str) -> None:
        alerts.append(
            PoolAlert(
                pool=pool,
                severity=severity,
                signal=signal,
                value=value,
                threshold=threshold,
                detail=detail,
                timestamp=timestamp,
            )
        )

    # 1. Active client ratio against the hard client cap.  Exceeding the cap
    #    is critical on its own, whatever the thresholds say; the reported
    #    threshold is then the cap itself (a ratio of 1).
    ratio = snapshot.active_ratio
    if ratio is not None:
        tier = _tier(ratio, thresholds.max_active_ratio)
        if snapshot.over_capacity:
            tier = SEVERITY_CRITICAL
            threshold: Any = _UNIT
        elif tier is not None:
            threshold = thresholds.max_active_ratio[0 if tier == SEVERITY_WARNING else 1]
        if tier is not None:
            add(
                SIGNAL_ACTIVE_RATIO,
                tier,
                ratio,
                threshold,
                f"Pool {label} has {snapshot.active_clients} of "
                f"{snapshot.max_client_conn} client connection slots active "
                f"({_percent_text(ratio)}% of the cap; {tier} threshold "
                f"{_percent_text(threshold)}%).",
            )

    # 2. Server connection utilisation.
    utilisation = snapshot.server_utilisation
    if utilisation is not None:
        tier = _tier(utilisation, thresholds.pool_saturation)
        if tier is not None:
            threshold = thresholds.pool_saturation[0 if tier == SEVERITY_WARNING else 1]
            add(
                SIGNAL_SERVER_UTILISATION,
                tier,
                utilisation,
                threshold,
                f"Pool {label} has {snapshot.active_clients} active clients for "
                f"{snapshot.server_conn_limit} server connections "
                f"({_percent_text(utilisation)}% utilisation; {tier} threshold "
                f"{_percent_text(threshold)}%).",
            )

    # 3. Waiting client connections: any non-zero queue is at least a warning.
    #    The thresholds only set where the alert becomes critical, so the
    #    warning tier always reports the zero-queue boundary (zero waiting
    #    clients) as its threshold, and a queue on an over-capacity pool is
    #    critical regardless of its size.
    if snapshot.waiting_clients > 0:
        if snapshot.over_capacity or snapshot.waiting_clients >= thresholds.waiting_clients[1]:
            tier = SEVERITY_CRITICAL
        else:
            tier = SEVERITY_WARNING
        threshold = 0 if tier == SEVERITY_WARNING else thresholds.waiting_clients[1]
        noun = "client" if snapshot.waiting_clients == 1 else "clients"
        add(
            SIGNAL_WAITING_CLIENTS,
            tier,
            snapshot.waiting_clients,
            threshold,
            f"Pool {label} has {snapshot.waiting_clients} waiting {noun} "
            f"queued for a server connection ({tier} threshold {threshold}; "
            f"any queue warns, {thresholds.waiting_clients[1]} waiting "
            f"clients is critical).",
        )

    # 4. Worst client wait latency.
    if snapshot.max_wait_ms is not None and snapshot.max_wait_ms > 0:
        tier = _tier(snapshot.max_wait_ms, thresholds.max_wait_ms)
        if tier is not None:
            threshold = thresholds.max_wait_ms[0 if tier == SEVERITY_WARNING else 1]
            add(
                SIGNAL_MAX_WAIT_MS,
                tier,
                snapshot.max_wait_ms,
                threshold,
                f"Pool {label} clients waited up to {snapshot.max_wait_ms} ms "
                f"({_seconds_text(snapshot.max_wait_ms)} s); {tier} threshold "
                f"{threshold} ms.",
            )

    # 5. Mean client wait latency.
    if snapshot.avg_wait_ms is not None and snapshot.avg_wait_ms > 0:
        tier = _tier(snapshot.avg_wait_ms, thresholds.avg_wait_ms)
        if tier is not None:
            threshold = thresholds.avg_wait_ms[0 if tier == SEVERITY_WARNING else 1]
            add(
                SIGNAL_AVG_WAIT_MS,
                tier,
                snapshot.avg_wait_ms,
                threshold,
                f"Pool {label} clients waited {snapshot.avg_wait_ms} ms on average "
                f"({_seconds_text(snapshot.avg_wait_ms)} s); {tier} threshold "
                f"{threshold} ms.",
            )

    return alerts


def _coerce_snapshot(item: Any) -> PoolSnapshot:
    """Accept a :class:`PoolSnapshot`, a mapping, or an object with snapshot attributes."""
    if isinstance(item, PoolSnapshot):
        return item
    if isinstance(item, Mapping):
        return PoolSnapshot.from_mapping(item)
    if isinstance(item, (str, bytes, bytearray)):
        raise TypeError(
            f"a pool snapshot must be a PoolSnapshot or mapping, got {type(item).__name__}"
        )
    values = {field: getattr(item, field) for field in _SNAPSHOT_FIELDS if hasattr(item, field)}
    if not values:
        raise TypeError(
            "a pool snapshot must be a PoolSnapshot, a mapping, or an object exposing "
            f"snapshot fields, got {type(item).__name__}"
        )
    return PoolSnapshot(**values)


def _snapshots(items: Any) -> list[PoolSnapshot]:
    """Normalise one snapshot or an iterable of snapshots, rejecting duplicates."""
    if isinstance(items, PoolSnapshot):
        return [items]
    if isinstance(items, Mapping):
        return [PoolSnapshot.from_mapping(items)]
    if isinstance(items, (str, bytes, bytearray)):
        raise TypeError("snapshots must be a PoolSnapshot, a mapping, or an iterable of them")
    if not isinstance(items, Iterable):
        # A single object exposing snapshot attributes (but not an iterable).
        return [_coerce_snapshot(items)]
    raw_items = list(items)
    snapshots = [_coerce_snapshot(item) for item in raw_items]
    seen: set[tuple[str | None, str | None]] = set()
    for snapshot in snapshots:
        key = (snapshot.name, snapshot.timestamp)
        if snapshot.name is not None and key in seen:
            raise ValueError(
                f"duplicate snapshot for pool {snapshot.name!r} at "
                f"timestamp {snapshot.timestamp!r}"
            )
        seen.add(key)
    return snapshots


def build_pool_alerts(
    snapshots: Any,
    *,
    thresholds: PoolThresholds | None = None,
) -> list[PoolAlert]:
    """Return the saturation and wait-queue alerts for one or more pools.

    ``snapshots`` is a :class:`PoolSnapshot`, a ``SHOW POOLS``-style mapping,
    an object with the same attributes, or an iterable of any of those.
    ``thresholds`` defaults to :class:`PoolThresholds` with the documented
    defaults and must be a :class:`PoolThresholds` instance.

    Alerts are ordered by pool name (case-insensitive; unnamed pools first)
    and then by signal in :data:`SIGNALS` order, so the result is
    independent of input order.  An empty input yields an empty list; a pool
    below every threshold yields no alerts for that pool.

    Raises:
        TypeError: for a non-snapshot input, bools where numbers are
            expected, non-string names, or malformed thresholds.
        ValueError: for negative counters, unknown mapping fields, duplicate
            pool/timestamp pairs, malformed digit strings, or thresholds that
            are out of range or do not increase from warning to critical.
    """
    tier_thresholds = thresholds if thresholds is not None else PoolThresholds()
    if not isinstance(tier_thresholds, PoolThresholds):
        raise TypeError("thresholds must be a PoolThresholds instance")
    alerts: list[PoolAlert] = []
    for snapshot in _snapshots(snapshots):
        alerts.extend(_alerts_for_snapshot(snapshot, tier_thresholds))
    alerts.sort(
        key=lambda alert: (
            alert.pool is not None,
            (alert.pool or "").casefold(),
            alert.pool or "",
            SIGNALS.index(alert.signal),
        )
    )
    return alerts


def _worst(severities: Iterable[str]) -> str:
    """Return the most severe value seen in ``severities`` (``ok`` when empty)."""
    worst = SEVERITY_OK
    for severity in severities:
        if _SEVERITY_RANK[severity] > _SEVERITY_RANK[worst]:
            worst = severity
    return worst


def summarise_pool_alerts(alerts: Iterable[PoolAlert]) -> dict[str, Any]:
    """Return a deterministic summary of a list of :class:`PoolAlert` records.

    The summary carries the worst severity across all alerts (``ok`` when
    there are none), per-severity counts, the named pools with at least one
    alert (sorted), and the sorted unique ``dedup_key`` values.  Alerts are
    validated so an unknown severity or signal is rejected rather than
    counted.
    """
    if isinstance(alerts, (str, bytes, bytearray, Mapping)):
        raise TypeError("alerts must be an iterable of PoolAlert records")
    try:
        items = list(alerts)
    except TypeError:
        raise TypeError("alerts must be an iterable of PoolAlert records") from None
    counts = {severity: 0 for severity in SEVERITIES}
    pools: set[str] = set()
    keys: set[str] = set()
    for alert in items:
        if not isinstance(alert, PoolAlert):
            raise TypeError(f"alerts must contain PoolAlert records, got {type(alert).__name__}")
        if alert.severity not in counts:
            raise ValueError(f"unknown alert severity {alert.severity!r}")
        if alert.signal not in SIGNALS:
            raise ValueError(f"unknown alert signal {alert.signal!r}")
        counts[alert.severity] += 1
        if alert.pool is not None:
            pools.add(alert.pool)
        keys.add(alert.dedup_key)
    return {
        "severity": _worst(alert.severity for alert in items),
        "total": len(items),
        "counts": counts,
        "pools": sorted(pools),
        "dedup_keys": sorted(keys),
    }


class PostgresConnectionSaturationGuard:
    """Stateful facade that checks pool snapshots against saturation thresholds.

    The guard carries a :class:`PoolThresholds` policy so callers can
    evaluate many snapshots without restating it.  It keeps no mutable state:
    equal snapshots always produce equal alerts, and the ordering of results
    never depends on call history.
    """

    def __init__(self, thresholds: PoolThresholds | None = None) -> None:
        if thresholds is not None and not isinstance(thresholds, PoolThresholds):
            raise TypeError("thresholds must be a PoolThresholds instance")
        self.thresholds: PoolThresholds = thresholds if thresholds is not None else PoolThresholds()

    def check(self, snapshots: Any) -> list[PoolAlert]:
        """Return the alerts for ``snapshots`` under this guard's thresholds."""
        return build_pool_alerts(snapshots, thresholds=self.thresholds)

    def report(self, snapshots: Any) -> dict[str, Any]:
        """Return :func:`summarise_pool_alerts` for this guard's alerts."""
        return summarise_pool_alerts(self.check(snapshots))
