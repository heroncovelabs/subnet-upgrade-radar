from decimal import Decimal, localcontext
from types import SimpleNamespace

import pytest

from subnet_upgrade_radar.postgres_connection_saturation_guard import (
    DEFAULT_AVG_WAIT_MS,
    DEFAULT_MAX_ACTIVE_RATIO,
    DEFAULT_MAX_WAIT_MS,
    DEFAULT_POOL_SATURATION,
    DEFAULT_WAITING_CLIENTS,
    SIGNAL_ACTIVE_RATIO,
    SIGNAL_AVG_WAIT_MS,
    SIGNAL_MAX_WAIT_MS,
    SIGNAL_SERVER_UTILISATION,
    SIGNAL_WAITING_CLIENTS,
    SIGNALS,
    SEVERITIES,
    SEVERITY_CRITICAL,
    SEVERITY_OK,
    SEVERITY_WARNING,
    PoolAlert,
    PoolSnapshot,
    PoolThresholds,
    PostgresConnectionSaturationGuard,
    build_pool_alerts,
    summarise_pool_alerts,
)


def snapshot(alerts):
    return [(a.pool, a.signal, a.severity) for a in alerts]


def by_signal(alerts):
    return {a.signal: a for a in alerts}


# --------------------------------------------------------------------------
# Constants and public surface
# --------------------------------------------------------------------------


def test_public_constants():
    assert SEVERITIES == ("warning", "critical")
    assert SEVERITY_OK == "ok"
    assert SIGNALS == (
        "active_ratio",
        "server_utilisation",
        "waiting_clients",
        "max_wait_ms",
        "avg_wait_ms",
    )
    assert DEFAULT_MAX_ACTIVE_RATIO == (Decimal("0.80"), Decimal("0.90"))
    assert DEFAULT_POOL_SATURATION == (Decimal("0.85"), Decimal("0.95"))
    assert DEFAULT_WAITING_CLIENTS == (1, 10)
    assert DEFAULT_MAX_WAIT_MS == (1_000, 5_000)
    assert DEFAULT_AVG_WAIT_MS == (500, 2_000)


def test_public_names_are_exported():
    import subnet_upgrade_radar.postgres_connection_saturation_guard as module

    for name in module.__all__:
        assert hasattr(module, name), name


# --------------------------------------------------------------------------
# PoolSnapshot basics
# --------------------------------------------------------------------------


def test_snapshot_defaults_are_quiet_and_unnamed():
    snap = PoolSnapshot()
    assert snap.active_clients == 0
    assert snap.waiting_clients == 0
    assert snap.name is None
    assert snap.active_ratio is None
    assert snap.server_conn_limit is None
    assert snap.server_utilisation is None
    assert snap.over_capacity is False
    assert build_pool_alerts(snap) == []


def test_snapshot_is_frozen_and_keeps_stripped_name():
    snap = PoolSnapshot(active_clients=1, name="  appdb  ")
    assert snap.name == "appdb"
    with pytest.raises(AttributeError):
        snap.active_clients = 5  # type: ignore[misc]


def test_snapshot_coerces_integral_float_and_digit_string_counters():
    snap = PoolSnapshot(
        active_clients="7",
        waiting_clients=2.0,
        max_client_conn=" 10 ",
        pool_size=4,
        idle_servers=3,
        used_servers="1",
    )
    assert snap.active_clients == 7
    assert snap.waiting_clients == 2
    assert snap.max_client_conn == 10
    assert snap.total_servers == 4


@pytest.mark.parametrize("field", ["active_clients", "waiting_clients"])
def test_snapshot_rejects_negative_counters(field):
    with pytest.raises(ValueError, match=">= 0"):
        PoolSnapshot(**{field: -1})


@pytest.mark.parametrize("field", ["idle_servers", "used_servers", "max_client_conn", "pool_size"])
def test_snapshot_rejects_negative_optional_counters(field):
    with pytest.raises(ValueError, match=">= 0"):
        PoolSnapshot(**{field: -3})


def test_snapshot_rejects_bools_as_counters():
    with pytest.raises(TypeError, match="bool"):
        PoolSnapshot(active_clients=True)
    with pytest.raises(TypeError, match="bool"):
        PoolSnapshot(max_client_conn=True)


def test_snapshot_rejects_non_integral_floats_and_bad_strings():
    with pytest.raises(ValueError, match="integer"):
        PoolSnapshot(active_clients=1.5)
    with pytest.raises(ValueError):
        PoolSnapshot(active_clients="ten")
    with pytest.raises(ValueError):
        PoolSnapshot(active_clients="")
    with pytest.raises(ValueError):
        PoolSnapshot(active_clients="-2")


def test_snapshot_rejects_wrong_types():
    with pytest.raises(TypeError):
        PoolSnapshot(active_clients=[1])
    with pytest.raises(TypeError, match="string"):
        PoolSnapshot(name=123)
    with pytest.raises(ValueError, match="empty"):
        PoolSnapshot(name="   ")
    with pytest.raises(TypeError, match="bool"):
        PoolSnapshot(reserve="yes")


def test_snapshot_timestamp_markers():
    assert PoolSnapshot().timestamp is None
    assert PoolSnapshot(timestamp=" 2026-12-21T00:00:00Z ").timestamp == "2026-12-21T00:00:00Z"
    assert PoolSnapshot(timestamp=17).timestamp == "17"
    with pytest.raises(ValueError, match="finite"):
        PoolSnapshot(timestamp=float("nan"))
    with pytest.raises(TypeError):
        PoolSnapshot(timestamp=True)
    with pytest.raises(TypeError):
        PoolSnapshot(timestamp=[1])


def test_snapshot_to_dict_round_trips():
    snap = PoolSnapshot(
        active_clients=3,
        waiting_clients=1,
        name="appdb",
        idle_servers=2,
        used_servers=3,
        max_client_conn=50,
        pool_size=10,
        reserve_pool=2,
        max_wait_ms=250,
        avg_wait_ms=100,
        reserve=False,
        timestamp="t0",
    )
    data = snap.to_dict()
    assert data == {
        "name": "appdb",
        "active_clients": 3,
        "waiting_clients": 1,
        "idle_servers": 2,
        "used_servers": 3,
        "max_client_conn": 50,
        "pool_size": 10,
        "reserve_pool": 2,
        "max_wait_ms": 250,
        "avg_wait_ms": 100,
        "reserve": False,
        "timestamp": "t0",
    }
    assert PoolSnapshot(**data) == snap


# --------------------------------------------------------------------------
# Derived ratios
# --------------------------------------------------------------------------


def test_active_ratio_is_exact_decimal():
    snap = PoolSnapshot(active_clients=85, max_client_conn=100)
    assert snap.active_ratio == Decimal("0.85")


def test_active_ratio_is_none_without_usable_cap():
    assert PoolSnapshot(active_clients=5).active_ratio is None
    assert PoolSnapshot(active_clients=5, max_client_conn=0).active_ratio is None


def test_server_conn_limit_prefers_pool_size_then_reserve_pool():
    assert PoolSnapshot(pool_size=20, reserve_pool=5).server_conn_limit == 20
    assert PoolSnapshot(reserve_pool=5).server_conn_limit == 5
    assert PoolSnapshot().server_conn_limit is None
    assert PoolSnapshot(active_clients=10, pool_size=20).server_utilisation == Decimal("0.5")
    assert PoolSnapshot(active_clients=10, pool_size=0).server_utilisation is None


def test_total_servers_needs_both_halves():
    assert PoolSnapshot(idle_servers=3).total_servers is None
    assert PoolSnapshot(used_servers=3).total_servers is None
    assert PoolSnapshot(idle_servers=3, used_servers=4).total_servers == 7


def test_over_capacity_only_with_a_stated_cap():
    assert PoolSnapshot(active_clients=11, max_client_conn=10).over_capacity is True
    assert PoolSnapshot(active_clients=10, max_client_conn=10).over_capacity is False
    assert PoolSnapshot(active_clients=11).over_capacity is False


# --------------------------------------------------------------------------
# Mapping input
# --------------------------------------------------------------------------


def test_from_mapping_accepts_show_pools_column_names():
    snap = PoolSnapshot.from_mapping(
        {
            "database": "appdb",
            "cl_active": 8,
            "cl_waiting": 2,
            "sv_idle": 1,
            "sv_used": 7,
            "default_pool_size": 10,
            "max_client_conn": 20,
        }
    )
    assert snap.name == "appdb"
    assert snap.active_clients == 8
    assert snap.waiting_clients == 2
    assert snap.total_servers == 8
    assert snap.pool_size == 10
    assert snap.max_client_conn == 20


def test_from_mapping_is_case_and_whitespace_insensitive():
    snap = PoolSnapshot.from_mapping({"  Pool ": " p1 ", " CL_ACTIVE ": 1, "cl_waiting": 0})
    assert snap.name == "p1"
    assert snap.active_clients == 1


def test_from_mapping_accepts_canonical_names_and_reserve_flags():
    snap = PoolSnapshot.from_mapping(
        {"name": "p", "active_clients": 1, "waiting_clients": 0, "reserve": True, "reserve_pool": 3}
    )
    assert snap.reserve is True
    assert snap.reserve_pool == 3
    # The boolean flag and the pool size are distinct aliases.
    assert PoolSnapshot.from_mapping({"reserve": False}).reserve is False
    assert PoolSnapshot.from_mapping({"reserve": False}).reserve_pool is None


def test_from_mapping_rejects_unknown_fields():
    with pytest.raises(ValueError, match="unknown pool snapshot field"):
        PoolSnapshot.from_mapping({"cl_active": 1, "cl_waitng": 2})
    with pytest.raises(ValueError, match="unknown pool snapshot field"):
        PoolSnapshot.from_mapping({"a_brand_new_field": 0})


def test_from_mapping_rejects_non_mapping_and_non_string_keys():
    with pytest.raises(TypeError):
        PoolSnapshot.from_mapping([("cl_active", 1)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strings"):
        PoolSnapshot.from_mapping({1: 2})


def test_from_mapping_rejects_conflicting_duplicate_field():
    with pytest.raises(ValueError, match="more than once"):
        PoolSnapshot.from_mapping({"cl_active": 1, "active_clients": 2})
    # The same value twice is accepted.
    snap = PoolSnapshot.from_mapping({"cl_active": 1, "active_clients": 1})
    assert snap.active_clients == 1


# --------------------------------------------------------------------------
# PoolThresholds
# --------------------------------------------------------------------------


def test_threshold_defaults_and_to_dict():
    t = PoolThresholds()
    assert t.max_active_ratio == DEFAULT_MAX_ACTIVE_RATIO
    assert t.to_dict() == {
        "max_active_ratio": ["0.80", "0.90"],
        "pool_saturation": ["0.85", "0.95"],
        "waiting_clients": ["1", "10"],
        "max_wait_ms": ["1000", "5000"],
        "avg_wait_ms": ["500", "2000"],
    }


def test_threshold_accepts_ints_floats_and_strings():
    t = PoolThresholds(
        max_active_ratio=(0.5, "0.75"),
        pool_saturation=(0.6, 1),
        waiting_clients=(2.0, 4),
        max_wait_ms=("100", 200),
        avg_wait_ms=(50, 100.0),
    )
    assert t.max_active_ratio == (Decimal("0.5"), Decimal("0.75"))
    assert t.pool_saturation == (Decimal("0.6"), Decimal("1"))
    assert t.waiting_clients == (2, 4)
    assert t.max_wait_ms == (100, 200)
    assert t.avg_wait_ms == (50, 100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_active_ratio": (0.9, 0.9)},
        {"max_active_ratio": (0.9, 0.8)},
        {"pool_saturation": (0.95, 0.9)},
        {"waiting_clients": (5, 5)},
        {"max_wait_ms": (5000, 1000)},
        {"avg_wait_ms": (2000, 500)},
    ],
)
def test_threshold_requires_strictly_increasing_pair(kwargs):
    with pytest.raises(ValueError, match="critical threshold must be greater"):
        PoolThresholds(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_active_ratio": (-0.1, 0.5)},
        {"max_active_ratio": (0.5, 1.1)},
        {"pool_saturation": (0.5, "nan")},
    ],
)
def test_ratio_thresholds_must_be_in_unit_interval(kwargs):
    with pytest.raises(ValueError):
        PoolThresholds(**kwargs)


def test_zero_warning_ratio_is_allowed_when_critical_is_greater():
    # A ratio threshold of 0 is inside [0, 1] and warns on any non-zero use.
    t = PoolThresholds(max_active_ratio=(0, 0.5))
    assert t.max_active_ratio == (Decimal(0), Decimal("0.5"))
    alerts = build_pool_alerts(
        PoolSnapshot(active_clients=1, waiting_clients=0, name="p", max_client_conn=100),
        thresholds=t,
    )
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_WARNING)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"waiting_clients": (0, 5)},
        {"max_wait_ms": (0, 5)},
        {"avg_wait_ms": (1, 0)},
    ],
)
def test_count_thresholds_must_be_positive(kwargs):
    with pytest.raises(ValueError, match=">= 1"):
        PoolThresholds(**kwargs)


def test_threshold_rejects_bools_and_wrong_shapes():
    with pytest.raises(TypeError, match="bool"):
        PoolThresholds(max_wait_ms=(True, 10))
    with pytest.raises(TypeError, match="pair"):
        PoolThresholds(max_active_ratio=0.8)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pair"):
        PoolThresholds(max_active_ratio="abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly two"):
        PoolThresholds(waiting_clients=(1, 2, 3))


# --------------------------------------------------------------------------
# Happy-path alerting
# --------------------------------------------------------------------------


def test_healthy_pool_produces_no_alerts():
    snap = PoolSnapshot(
        active_clients=4,
        waiting_clients=0,
        name="appdb",
        max_client_conn=100,
        pool_size=20,
        max_wait_ms=0,
        avg_wait_ms=0,
    )
    assert build_pool_alerts(snap) == []


def test_active_ratio_warning_and_critical_at_exact_boundaries():
    warn = PoolSnapshot(active_clients=80, waiting_clients=0, name="p", max_client_conn=100)
    alerts = build_pool_alerts(warn)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_WARNING)]
    alert = alerts[0]
    assert isinstance(alert, PoolAlert)
    assert alert.value == Decimal("0.8")
    assert alert.threshold == Decimal("0.80")
    assert alert.detail == (
        "Pool p has 80 of 100 client connection slots active "
        "(80% of the cap; warning threshold 80%)."
    )

    crit = PoolSnapshot(active_clients=90, waiting_clients=0, name="p", max_client_conn=100)
    alerts = build_pool_alerts(crit)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == Decimal("0.90")


def test_just_below_the_ratio_warning_is_quiet():
    snap = PoolSnapshot(active_clients=79, waiting_clients=0, name="p", max_client_conn=100)
    assert build_pool_alerts(snap) == []


def test_over_capacity_is_critical_and_reports_the_cap_as_threshold():
    snap = PoolSnapshot(active_clients=12, waiting_clients=0, name="p", max_client_conn=10)
    alerts = build_pool_alerts(snap)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]
    assert alerts[0].value == Decimal("1.2")
    assert alerts[0].threshold == Decimal(1)
    assert "12 of 10 client connection slots active" in alerts[0].detail


def test_over_capacity_is_critical_even_under_slack_thresholds():
    # Slack thresholds that the 110% reading would not reach on its own.
    thresholds = PoolThresholds(max_active_ratio=(0.95, 1.0))
    snap = PoolSnapshot(active_clients=11, waiting_clients=0, name="p", max_client_conn=10)
    alerts = build_pool_alerts(snap, thresholds=thresholds)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == Decimal(1)


def test_server_utilisation_warning_and_critical():
    warn = PoolSnapshot(active_clients=85, waiting_clients=0, name="p", pool_size=100)
    alerts = build_pool_alerts(warn)
    assert snapshot(alerts) == [("p", SIGNAL_SERVER_UTILISATION, SEVERITY_WARNING)]
    assert alerts[0].value == Decimal("0.85")
    assert alerts[0].detail == (
        "Pool p has 85 active clients for 100 server connections "
        "(85% utilisation; warning threshold 85%)."
    )

    crit = PoolSnapshot(active_clients=95, waiting_clients=0, name="p", pool_size=100)
    alerts = build_pool_alerts(crit)
    assert snapshot(alerts) == [("p", SIGNAL_SERVER_UTILISATION, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == Decimal("0.95")


def test_reserve_pool_stands_in_for_pool_size():
    snap = PoolSnapshot(active_clients=9, waiting_clients=0, name="p", reserve_pool=10)
    alerts = build_pool_alerts(snap)
    assert snapshot(alerts) == [("p", SIGNAL_SERVER_UTILISATION, SEVERITY_WARNING)]
    assert "9 active clients for 10 server connections" in alerts[0].detail


def test_waiting_clients_warn_from_one_and_are_critical_at_ten():
    one = PoolSnapshot(active_clients=1, waiting_clients=1, name="p", max_client_conn=100)
    alerts = build_pool_alerts(one)
    assert snapshot(alerts) == [("p", SIGNAL_WAITING_CLIENTS, SEVERITY_WARNING)]
    assert alerts[0].value == 1
    assert alerts[0].threshold == 0
    assert alerts[0].detail == (
        "Pool p has 1 waiting client queued for a server connection "
        "(warning threshold 0; any queue warns, 10 waiting clients is critical)."
    )

    nine = PoolSnapshot(active_clients=1, waiting_clients=9, name="p", max_client_conn=100)
    assert snapshot(build_pool_alerts(nine)) == [("p", SIGNAL_WAITING_CLIENTS, SEVERITY_WARNING)]

    ten = PoolSnapshot(active_clients=1, waiting_clients=10, name="p", max_client_conn=100)
    alerts = build_pool_alerts(ten)
    assert snapshot(alerts) == [("p", SIGNAL_WAITING_CLIENTS, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == 10
    assert alerts[0].detail == (
        "Pool p has 10 waiting clients queued for a server connection "
        "(critical threshold 10; any queue warns, 10 waiting clients is critical)."
    )


def test_waiting_clients_at_over_capacity_pool_is_critical():
    snap = PoolSnapshot(active_clients=11, waiting_clients=1, name="p", max_client_conn=10)
    alerts = build_pool_alerts(snap)
    assert snapshot(alerts) == [
        ("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL),
        ("p", SIGNAL_WAITING_CLIENTS, SEVERITY_CRITICAL),
    ]


def test_waiting_threshold_override_sets_the_critical_point():
    thresholds = PoolThresholds(waiting_clients=(2, 4))
    three = PoolSnapshot(active_clients=0, waiting_clients=3, name="p", max_client_conn=10)
    assert snapshot(build_pool_alerts(three, thresholds=thresholds)) == [
        ("p", SIGNAL_WAITING_CLIENTS, SEVERITY_WARNING)
    ]
    four = PoolSnapshot(active_clients=0, waiting_clients=4, name="p", max_client_conn=10)
    alerts = build_pool_alerts(four, thresholds=thresholds)
    assert snapshot(alerts) == [("p", SIGNAL_WAITING_CLIENTS, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == 4


def test_max_wait_ms_warning_and_critical():
    warn = PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=1500)
    alerts = build_pool_alerts(warn)
    assert snapshot(alerts) == [("p", SIGNAL_MAX_WAIT_MS, SEVERITY_WARNING)]
    assert alerts[0].value == 1500
    assert alerts[0].threshold == 1000
    assert alerts[0].detail == (
        "Pool p clients waited up to 1500 ms (1.5 s); warning threshold 1000 ms."
    )

    crit = PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=5000)
    alerts = build_pool_alerts(crit)
    assert snapshot(alerts) == [("p", SIGNAL_MAX_WAIT_MS, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == 5000
    assert alerts[0].detail == (
        "Pool p clients waited up to 5000 ms (5 s); critical threshold 5000 ms."
    )


def test_zero_wait_is_quiet_and_missing_wait_is_quiet():
    assert build_pool_alerts(PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=0)) == []
    assert build_pool_alerts(PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=None)) == []
    assert build_pool_alerts(PoolSnapshot(waiting_clients=0, name="p", avg_wait_ms=0)) == []


def test_avg_wait_ms_warning_and_critical():
    warn = PoolSnapshot(waiting_clients=0, name="p", avg_wait_ms=500)
    alerts = build_pool_alerts(warn)
    assert snapshot(alerts) == [("p", SIGNAL_AVG_WAIT_MS, SEVERITY_WARNING)]
    assert alerts[0].detail == (
        "Pool p clients waited 500 ms on average (0.5 s); warning threshold 500 ms."
    )

    crit = PoolSnapshot(waiting_clients=0, name="p", avg_wait_ms=2000)
    alerts = build_pool_alerts(crit)
    assert snapshot(alerts) == [("p", SIGNAL_AVG_WAIT_MS, SEVERITY_CRITICAL)]
    assert alerts[0].threshold == 2000


def test_wait_seconds_rendering_has_no_float_noise():
    alert = build_pool_alerts(PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=1000))[0]
    assert "(1 s)" in alert.detail
    alert = build_pool_alerts(PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=1250))[0]
    assert "(1.25 s)" in alert.detail


def test_all_five_signals_in_their_fixed_order():
    snap = PoolSnapshot(
        active_clients=90,
        waiting_clients=1,
        name="appdb",
        max_client_conn=100,
        pool_size=100,
        max_wait_ms=1000,
        avg_wait_ms=500,
    )
    alerts = build_pool_alerts(snap)
    assert [a.signal for a in alerts] == list(SIGNALS)
    assert [a.severity for a in alerts] == [SEVERITY_CRITICAL, SEVERITY_WARNING, SEVERITY_WARNING, SEVERITY_WARNING, SEVERITY_WARNING]
    assert all(a.pool == "appdb" for a in alerts)


# --------------------------------------------------------------------------
# Custom thresholds
# --------------------------------------------------------------------------


def test_custom_ratio_thresholds_shift_the_boundaries():
    thresholds = PoolThresholds(max_active_ratio=(0.5, 0.7), pool_saturation=(0.6, 0.8))
    quiet = PoolSnapshot(active_clients=4, waiting_clients=0, name="p", max_client_conn=10, pool_size=10)
    assert build_pool_alerts(quiet, thresholds=thresholds) == []

    warn = PoolSnapshot(active_clients=6, waiting_clients=0, name="p", max_client_conn=10, pool_size=10)
    assert snapshot(build_pool_alerts(warn, thresholds=thresholds)) == [
        ("p", SIGNAL_ACTIVE_RATIO, SEVERITY_WARNING),
        ("p", SIGNAL_SERVER_UTILISATION, SEVERITY_WARNING),
    ]

    # At 5/10 the active ratio exactly meets its 50% warning but stays below
    # the 60% utilisation warning.
    ratio_only = PoolSnapshot(active_clients=5, waiting_clients=0, name="p", max_client_conn=10, pool_size=10)
    assert snapshot(build_pool_alerts(ratio_only, thresholds=thresholds)) == [
        ("p", SIGNAL_ACTIVE_RATIO, SEVERITY_WARNING)
    ]

    crit = PoolSnapshot(active_clients=8, waiting_clients=0, name="p", max_client_conn=10, pool_size=10)
    assert snapshot(build_pool_alerts(crit, thresholds=thresholds)) == [
        ("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL),
        ("p", SIGNAL_SERVER_UTILISATION, SEVERITY_CRITICAL),
    ]


def test_custom_wait_thresholds():
    thresholds = PoolThresholds(max_wait_ms=(100, 200), avg_wait_ms=(50, 100))
    snap = PoolSnapshot(waiting_clients=0, name="p", max_wait_ms=199, avg_wait_ms=100)
    assert snapshot(build_pool_alerts(snap, thresholds=thresholds)) == [
        ("p", SIGNAL_MAX_WAIT_MS, SEVERITY_WARNING),
        ("p", SIGNAL_AVG_WAIT_MS, SEVERITY_CRITICAL),
    ]


def test_thresholds_must_be_pool_thresholds_instance():
    with pytest.raises(TypeError, match="PoolThresholds"):
        build_pool_alerts(PoolSnapshot(), thresholds={"max_wait_ms": (1, 2)})  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Ordering, determinism and multiple pools
# --------------------------------------------------------------------------


def test_alerts_sorted_by_pool_name_then_signal_regardless_of_input_order():
    pools = [
        PoolSnapshot(active_clients=10, waiting_clients=2, name="zeta", max_client_conn=10),
        PoolSnapshot(active_clients=10, waiting_clients=2, name="alpha", max_client_conn=10),
        PoolSnapshot(active_clients=10, waiting_clients=2, max_client_conn=10),
    ]
    forward = build_pool_alerts(pools)
    backward = build_pool_alerts(list(reversed(pools)))
    assert forward == backward
    assert [(a.pool, a.signal) for a in forward] == [
        (None, SIGNAL_ACTIVE_RATIO),
        (None, SIGNAL_WAITING_CLIENTS),
        ("alpha", SIGNAL_ACTIVE_RATIO),
        ("alpha", SIGNAL_WAITING_CLIENTS),
        ("zeta", SIGNAL_ACTIVE_RATIO),
        ("zeta", SIGNAL_WAITING_CLIENTS),
    ]


def test_pool_names_sort_case_insensitively():
    pools = [
        PoolSnapshot(active_clients=10, name="beta", max_client_conn=10),
        PoolSnapshot(active_clients=10, name="Alpha", max_client_conn=10),
    ]
    assert [a.pool for a in build_pool_alerts(pools)] == ["Alpha", "beta"]


def test_empty_iterable_yields_no_alerts():
    assert build_pool_alerts([]) == []
    assert build_pool_alerts(()) == []


def test_a_mapping_is_accepted_directly_as_one_snapshot():
    alerts = build_pool_alerts(
        {"name": "appdb", "cl_active": 90, "cl_waiting": 0, "max_client_conn": 100}
    )
    assert snapshot(alerts) == [("appdb", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]


def test_iterable_of_mappings_is_accepted():
    alerts = build_pool_alerts(
        [
            {"name": "b", "cl_active": 10, "cl_waiting": 0, "max_client_conn": 10},
            {"name": "a", "cl_active": 10, "cl_waiting": 0, "max_client_conn": 10},
        ]
    )
    assert [a.pool for a in alerts] == ["a", "b"]


def test_object_with_snapshot_attributes_is_accepted():
    obj = SimpleNamespace(active_clients=90, waiting_clients=0, name="p", max_client_conn=100)
    alerts = build_pool_alerts(obj)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]


def test_duplicate_named_pool_at_same_timestamp_is_rejected():
    first = PoolSnapshot(active_clients=1, name="p", max_client_conn=10, timestamp="t1")
    second = PoolSnapshot(active_clients=2, name="p", max_client_conn=10, timestamp="t1")
    with pytest.raises(ValueError, match="duplicate snapshot"):
        build_pool_alerts([first, second])
    # Different timestamps or duplicate unnamed snapshots are fine.
    other = PoolSnapshot(active_clients=2, name="p", max_client_conn=10, timestamp="t2")
    assert build_pool_alerts([first, other]) == []
    unnamed = [PoolSnapshot(active_clients=1), PoolSnapshot(active_clients=1)]
    assert build_pool_alerts(unnamed) == []


def test_input_is_never_mutated():
    raw = {"name": "appdb", "cl_active": 90, "cl_waiting": 0, "max_client_conn": 100}
    original = dict(raw)
    snap = PoolSnapshot(active_clients=90, max_client_conn=100, name="appdb")
    build_pool_alerts(raw)
    build_pool_alerts(snap)
    # Distinct names let the mapping and the snapshot be evaluated together.
    other = {"name": "otherdb", "cl_active": 90, "cl_waiting": 0, "max_client_conn": 100}
    snap_other = PoolSnapshot(active_clients=90, max_client_conn=100, name="snapshotdb")
    build_pool_alerts([raw, other, snap_other])
    assert raw == original
    assert other == {
        "name": "otherdb",
        "cl_active": 90,
        "cl_waiting": 0,
        "max_client_conn": 100,
    }
    assert snap.active_clients == 90
    assert snap_other.active_clients == 90


def test_results_are_deterministic_across_repeated_calls():
    snap = PoolSnapshot(
        active_clients=90,
        waiting_clients=3,
        name="appdb",
        max_client_conn=100,
        pool_size=100,
        max_wait_ms=1500,
        avg_wait_ms=600,
    )
    first = build_pool_alerts(snap)
    second = build_pool_alerts(snap)
    assert first == second
    assert [a.to_dict() for a in first] == [a.to_dict() for a in second]


def test_rejects_unusable_snapshot_inputs():
    with pytest.raises(TypeError):
        build_pool_alerts(None)
    with pytest.raises(TypeError):
        build_pool_alerts(17)
    with pytest.raises(TypeError):
        build_pool_alerts("appdb")
    with pytest.raises(TypeError):
        build_pool_alerts(SnapshotLikeLess())
    with pytest.raises(TypeError):
        build_pool_alerts([object()])


class SnapshotLikeLess:
    """An object with none of the snapshot fields."""


# --------------------------------------------------------------------------
# PoolAlert
# --------------------------------------------------------------------------


def test_alert_dedup_key_and_to_dict():
    alerts = build_pool_alerts(
        PoolSnapshot(
            active_clients=90,
            waiting_clients=0,
            name="appdb",
            max_client_conn=100,
            timestamp="2026-12-21T00:00:00Z",
        )
    )
    alert = alerts[0]
    assert alert.dedup_key == "appdb:active_ratio:critical"
    assert alert.timestamp == "2026-12-21T00:00:00Z"
    assert alert.to_dict() == {
        "pool": "appdb",
        "severity": "critical",
        "signal": "active_ratio",
        "value": "0.9",
        "threshold": "0.90",
        "detail": alert.detail,
        "timestamp": "2026-12-21T00:00:00Z",
        "dedup_key": "appdb:active_ratio:critical",
    }


def test_unnamed_pool_alert_uses_placeholder_label_and_star_key():
    alert = build_pool_alerts(PoolSnapshot(active_clients=10, max_client_conn=10))[0]
    assert alert.pool is None
    assert alert.dedup_key == "*:active_ratio:critical"
    assert alert.detail.startswith("Pool <unnamed pool> has 10 of 10")


def test_alert_timestamp_comes_from_the_snapshot():
    alert = build_pool_alerts(PoolSnapshot(active_clients=10, max_client_conn=10, timestamp=7))[0]
    assert alert.timestamp == "7"


# --------------------------------------------------------------------------
# summarise_pool_alerts
# --------------------------------------------------------------------------


def test_summary_of_no_alerts_is_ok():
    assert summarise_pool_alerts([]) == {
        "severity": "ok",
        "total": 0,
        "counts": {"warning": 0, "critical": 0},
        "pools": [],
        "dedup_keys": [],
    }


def test_summary_counts_pools_and_dedup_keys():
    alerts = build_pool_alerts(
        [
            PoolSnapshot(active_clients=90, waiting_clients=0, name="b", max_client_conn=100),
            PoolSnapshot(active_clients=80, waiting_clients=1, name="a", max_client_conn=100),
            PoolSnapshot(active_clients=80, waiting_clients=1, name="a", max_client_conn=100, timestamp="t1"),
        ]
    )
    summary = summarise_pool_alerts(alerts)
    assert summary["severity"] == SEVERITY_CRITICAL
    assert summary["total"] == len(alerts) == 5
    assert summary["counts"] == {"warning": 4, "critical": 1}
    assert summary["pools"] == ["a", "b"]
    assert summary["dedup_keys"] == [
        "a:active_ratio:warning",
        "a:waiting_clients:warning",
        "b:active_ratio:critical",
    ]


def test_summary_rejects_non_pool_alert_items():
    with pytest.raises(TypeError):
        summarise_pool_alerts(["not an alert"])
    with pytest.raises(TypeError):
        summarise_pool_alerts("appdb")


def test_summary_rejects_unknown_severity_or_signal():
    bad_severity = PoolAlert(
        pool="p", severity="panic", signal=SIGNAL_ACTIVE_RATIO, value=Decimal(1), threshold=Decimal(1), detail="x"
    )
    with pytest.raises(ValueError, match="unknown alert severity"):
        summarise_pool_alerts([bad_severity])
    bad_signal = PoolAlert(
        pool="p", severity=SEVERITY_WARNING, signal="mystery", value=1, threshold=1, detail="x"
    )
    with pytest.raises(ValueError, match="unknown alert signal"):
        summarise_pool_alerts([bad_signal])


# --------------------------------------------------------------------------
# PostgresConnectionSaturationGuard
# --------------------------------------------------------------------------


def test_guard_defaults_and_check_match_function():
    guard = PostgresConnectionSaturationGuard()
    assert guard.thresholds == PoolThresholds()
    snap = PoolSnapshot(active_clients=90, waiting_clients=0, name="p", max_client_conn=100)
    assert guard.check(snap) == build_pool_alerts(snap)


def test_guard_carries_custom_thresholds():
    thresholds = PoolThresholds(max_active_ratio=(0.5, 0.7))
    guard = PostgresConnectionSaturationGuard(thresholds)
    assert guard.thresholds is thresholds
    snap = PoolSnapshot(active_clients=6, waiting_clients=0, name="p", max_client_conn=10)
    assert snapshot(guard.check(snap)) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_WARNING)]


def test_guard_report_summarises_its_checks():
    guard = PostgresConnectionSaturationGuard()
    snap = PoolSnapshot(active_clients=90, waiting_clients=0, name="p", max_client_conn=100)
    report = guard.report(snap)
    assert report["severity"] == SEVERITY_CRITICAL
    assert report["pools"] == ["p"]
    assert report["dedup_keys"] == ["p:active_ratio:critical"]
    assert guard.report([])["severity"] == SEVERITY_OK


def test_guard_rejects_non_thresholds_policy():
    with pytest.raises(TypeError, match="PoolThresholds"):
        PostgresConnectionSaturationGuard("loose")  # type: ignore[arg-type]


def test_guard_keeps_no_state_between_checks():
    guard = PostgresConnectionSaturationGuard()
    hot = PoolSnapshot(active_clients=10, waiting_clients=0, name="p", max_client_conn=10)
    calm = PoolSnapshot(active_clients=1, waiting_clients=0, name="p", max_client_conn=10)
    assert guard.check(hot) != []
    assert guard.check(calm) == []
    assert guard.check(hot) == guard.check(hot)


# --------------------------------------------------------------------------
# Caller Decimal context independence
# --------------------------------------------------------------------------


def test_caller_decimal_context_cannot_change_ratios_or_tiers():
    snap = PoolSnapshot(active_clients=80, waiting_clients=0, name="p", max_client_conn=100)
    baseline = build_pool_alerts(snap)
    with localcontext() as ctx:
        ctx.prec = 2
        tight = build_pool_alerts(snap)
    assert tight == baseline
    assert tight[0].value == Decimal("0.8")


def test_caller_rounding_mode_cannot_move_a_ratio_across_a_threshold():
    # 90 of 100 is exactly 0.90; under ROUND_DOWN with tiny precision it must
    # still be reported as critical.
    from decimal import ROUND_DOWN

    snap = PoolSnapshot(active_clients=90, waiting_clients=0, name="p", max_client_conn=100)
    with localcontext() as ctx:
        ctx.prec = 1
        ctx.rounding = ROUND_DOWN
        alerts = build_pool_alerts(snap)
    assert snapshot(alerts) == [("p", SIGNAL_ACTIVE_RATIO, SEVERITY_CRITICAL)]
