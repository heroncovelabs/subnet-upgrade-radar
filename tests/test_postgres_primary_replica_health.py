import math

import pytest

from subnet_upgrade_radar.postgres_primary_replica_health import (
    DEFAULT_MAX_LAG_BYTES,
    RECOMMEND_PRIMARY_FALLBACK,
    RECOMMEND_REPLICA,
    RECOMMEND_UNAVAILABLE,
    STATUS_DEGRADED,
    STATUS_DOWN,
    STATUS_FALLBACK,
    STATUS_HEALTHY,
    NodeSample,
    ReplicaHealth,
    evaluate_cluster,
    parse_lsn,
    render_report,
)

PRIMARY_LSN = 100 * 1024 * 1024


def primary(**overrides):
    values = dict(name="pg-primary", role="primary", reachable=True, in_recovery=False, wal_lsn=PRIMARY_LSN)
    values.update(overrides)
    return NodeSample(**values)


def replica(name, lag_bytes=0, **overrides):
    values = dict(
        name=name,
        role="replica",
        reachable=True,
        in_recovery=True,
        wal_lsn=PRIMARY_LSN - lag_bytes,
        replay_lag_seconds=0.5,
    )
    values.update(overrides)
    return NodeSample(**values)


# --- parse_lsn ---------------------------------------------------------------------------------


def test_parse_lsn_combines_high_and_low_words():
    assert parse_lsn("0/0") == 0
    assert parse_lsn("16/B374D848") == (0x16 << 32) | 0xB374D848
    assert parse_lsn(" ffffffff/FFFFFFFF ") == 2**64 - 1


@pytest.mark.parametrize("text", ["", "16", "16/", "/1", "G/0", "1/2/3", "123456789/0", "-1/0"])
def test_parse_lsn_rejects_malformed_values(text):
    with pytest.raises(ValueError):
        parse_lsn(text)


def test_parse_lsn_rejects_non_strings():
    with pytest.raises(TypeError):
        parse_lsn(0x16)


# --- NodeSample validation ---------------------------------------------------------------------


def test_node_sample_accepts_lsn_string_and_normalizes_lag_seconds():
    node = replica("r1", wal_lsn="1/0", replay_lag_seconds=3)
    assert node.wal_lsn == 1 << 32
    assert node.replay_lag_seconds == 3.0
    assert isinstance(node.replay_lag_seconds, float)


@pytest.mark.parametrize(
    "overrides, error",
    [
        (dict(name=""), ValueError),
        (dict(name="   "), ValueError),
        (dict(name=None), ValueError),
        (dict(role="standby"), ValueError),
        (dict(reachable=1), TypeError),
        (dict(in_recovery="yes"), TypeError),
        (dict(wal_lsn=-1), ValueError),
        (dict(wal_lsn=True), ValueError),
        (dict(wal_lsn=1.5), ValueError),
        (dict(wal_lsn="not-an-lsn"), ValueError),
        (dict(replay_lag_seconds=-0.1), ValueError),
        (dict(replay_lag_seconds=math.nan), ValueError),
        (dict(replay_lag_seconds=math.inf), ValueError),
        (dict(replay_lag_seconds=False), ValueError),
    ],
)
def test_node_sample_rejects_invalid_fields(overrides, error):
    with pytest.raises(error):
        replica(overrides.pop("name", "r1"), **overrides)


def test_primary_cannot_report_replay_lag():
    with pytest.raises(ValueError, match="only applies to replicas"):
        primary(replay_lag_seconds=1.0)


# --- evaluate_cluster input validation ---------------------------------------------------------


def test_requires_exactly_one_primary():
    with pytest.raises(ValueError, match="exactly one primary"):
        evaluate_cluster([replica("r1")])
    with pytest.raises(ValueError, match="exactly one primary"):
        evaluate_cluster([primary(), primary(name="pg-primary-2"), replica("r1")])


def test_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        evaluate_cluster([primary(), replica("r1"), replica("r1")])


def test_rejects_non_sample_items():
    with pytest.raises(TypeError):
        evaluate_cluster([primary(), {"name": "r1"}])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_lag_bytes=-1),
        dict(max_lag_bytes=1.5),
        dict(max_lag_bytes=True),
        dict(max_lag_seconds=-1),
        dict(max_lag_seconds=math.nan),
        dict(max_lag_seconds="30"),
    ],
)
def test_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        evaluate_cluster([primary(), replica("r1")], **kwargs)


# --- evaluate_cluster verdicts -----------------------------------------------------------------


def test_all_healthy_routes_reads_to_least_lagged_replica():
    health = evaluate_cluster([primary(), replica("r-b", lag_bytes=4096), replica("r-a", lag_bytes=8192)])
    assert health.status == STATUS_HEALTHY
    assert health.recommendation == RECOMMEND_REPLICA
    assert health.read_target == "r-b"
    assert health.primary_healthy
    assert [r.name for r in health.replicas] == ["r-b", "r-a"]
    assert health.replicas[0] == ReplicaHealth("r-b", 4096, 0.5, ())
    assert health.stale_replicas == ()


def test_stale_replica_by_bytes_is_flagged_and_skipped():
    health = evaluate_cluster(
        [primary(), replica("r-stale", lag_bytes=DEFAULT_MAX_LAG_BYTES + 1), replica("r-fresh", lag_bytes=10)]
    )
    assert health.status == STATUS_DEGRADED
    assert health.read_target == "r-fresh"
    assert health.stale_replicas == ("r-stale",)
    stale = health.replicas[1]
    assert stale.reasons == ("lag_bytes_exceeded",)
    assert stale.stale and not stale.healthy


def test_byte_threshold_is_inclusive():
    health = evaluate_cluster([primary(), replica("r1", lag_bytes=1000)], max_lag_bytes=1000)
    assert health.replicas[0].healthy


def test_stale_replica_by_seconds_is_flagged():
    health = evaluate_cluster([primary(), replica("r1", lag_bytes=1, replay_lag_seconds=120)])
    assert health.replicas[0].reasons == ("lag_seconds_exceeded",)
    assert health.stale_replicas == ("r1",)


def test_seconds_lag_ignored_when_fully_caught_up_on_idle_primary():
    health = evaluate_cluster([primary(), replica("r1", lag_bytes=0, replay_lag_seconds=3600)])
    assert health.replicas[0].healthy
    assert health.read_target == "r1"


def test_replica_ahead_of_primary_is_clamped_to_zero_lag():
    health = evaluate_cluster([primary(), replica("r1", lag_bytes=-512)])
    assert health.replicas[0].lag_bytes == 0
    assert health.replicas[0].healthy


def test_all_replicas_stale_recommends_primary_fallback():
    health = evaluate_cluster(
        [
            primary(),
            replica("r1", lag_bytes=DEFAULT_MAX_LAG_BYTES * 2),
            replica("r2", reachable=False),
        ]
    )
    assert health.status == STATUS_FALLBACK
    assert health.recommendation == RECOMMEND_PRIMARY_FALLBACK
    assert health.read_target == "pg-primary"
    assert health.stale_replicas == ("r1",)
    assert health.replicas[1] == ReplicaHealth("r2", None, None, ("unreachable",))


def test_primary_only_cluster_falls_back_to_primary():
    health = evaluate_cluster([primary()])
    assert health.replicas == ()
    assert health.recommendation == RECOMMEND_PRIMARY_FALLBACK
    assert health.read_target == "pg-primary"


def test_promoted_replica_is_not_used_for_reads():
    health = evaluate_cluster([primary(), replica("r1", in_recovery=False)])
    assert health.replicas[0].reasons == ("not_in_recovery",)
    assert health.recommendation == RECOMMEND_PRIMARY_FALLBACK


def test_replica_without_replay_lsn_is_unhealthy():
    health = evaluate_cluster([primary(), replica("r1", wal_lsn=None, replay_lag_seconds=None)])
    assert health.replicas[0] == ReplicaHealth("r1", None, None, ("no_replay_lsn",))


def test_unreachable_primary_with_no_usable_replica_is_down():
    health = evaluate_cluster([primary(reachable=False), replica("r1")])
    assert health.primary_reasons == ("unreachable",)
    assert health.replicas[0].reasons == ("primary_lsn_unknown",)
    assert health.status == STATUS_DOWN
    assert health.recommendation == RECOMMEND_UNAVAILABLE
    assert health.read_target is None


def test_primary_in_recovery_degrades_but_healthy_replica_still_serves():
    health = evaluate_cluster([primary(in_recovery=True), replica("r1")])
    assert health.primary_reasons == ("primary_in_recovery",)
    assert health.status == STATUS_DEGRADED
    assert health.read_target == "r1"


def test_primary_without_lsn_blocks_lag_measurement():
    health = evaluate_cluster([primary(wal_lsn=None), replica("r1")])
    assert health.primary_reasons == ("no_wal_lsn",)
    assert health.replicas[0].reasons == ("primary_lsn_unknown",)
    assert health.status == STATUS_DOWN


def test_result_is_independent_of_input_order():
    nodes = [
        primary(),
        replica("r-c", lag_bytes=10),
        replica("r-a", lag_bytes=10),
        replica("r-b", lag_bytes=DEFAULT_MAX_LAG_BYTES + 1),
        replica("r-d", reachable=False),
    ]
    expected = evaluate_cluster(nodes)
    assert evaluate_cluster(reversed(nodes)) == expected
    assert [r.name for r in expected.replicas] == ["r-a", "r-c", "r-b", "r-d"]


def test_lag_seconds_breaks_ties_between_equal_byte_lag():
    health = evaluate_cluster(
        [primary(), replica("r-a", lag_bytes=5, replay_lag_seconds=2.0), replica("r-b", lag_bytes=5, replay_lag_seconds=1.0)]
    )
    assert health.read_target == "r-b"


# --- render_report -----------------------------------------------------------------------------


def test_render_report_is_deterministic_and_signed():
    health = evaluate_cluster(
        [primary(), replica("r1", lag_bytes=DEFAULT_MAX_LAG_BYTES + 1), replica("r2", reachable=False)]
    )
    assert render_report(health) == (
        "## PostgreSQL replication health: fallback\n"
        "\n"
        "- Primary `pg-primary`: ok\n"
        f"- Replica `r1`: lag {DEFAULT_MAX_LAG_BYTES + 1} B / 0.5 s; lag_bytes_exceeded\n"
        "- Replica `r2`: lag unknown / unknown; unreachable\n"
        "\n"
        "Recommendation: fallback_to_primary (read target: `pg-primary`)\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_report_when_down_has_no_target():
    report = render_report(evaluate_cluster([primary(reachable=False)]))
    assert "Recommendation: unavailable (read target: none)" in report
    assert "- Primary `pg-primary`: unreachable" in report


def test_render_report_rejects_other_types():
    with pytest.raises(TypeError):
        render_report({"status": "healthy"})
