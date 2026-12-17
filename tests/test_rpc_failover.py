import itertools

import pytest

from subnet_upgrade_radar.rpc_failover import (
    EndpointObservation,
    EndpointScore,
    score_endpoints,
    select_primary_and_fallbacks,
)

SECRET = "sk_live_TOPSECRET"


def obs(name, kind="lite", head=1000, latencies=(100, 120, 140), requests=100, errors=0, url=None):
    return EndpointObservation(
        name=name,
        url=url or f"wss://user:{SECRET}@{name}.finney.example:443/ws?apikey={SECRET}",
        kind=kind,
        finalized_block=head,
        latencies_ms=latencies,
        requests=requests,
        errors=errors,
    )


FLEET = [
    obs("archive-a", kind="archive", head=1000, latencies=(200, 220, 260), errors=1),
    obs("archive-b", kind="archive", head=998, latencies=(90, 95, 100)),
    obs("lite-a", head=1000, latencies=(80, 85, 90)),
    obs("lite-b", head=1000, latencies=(50, 60, 70), errors=5),
    obs("lite-stale", head=990, latencies=(10, 10, 10)),
]


def test_ranks_by_freshness_then_error_rate_then_latency():
    scores = score_endpoints(FLEET)
    assert [s.name for s in scores] == ["lite-a", "archive-a", "lite-b", "archive-b", "lite-stale"]
    assert all(isinstance(s, EndpointScore) for s in scores)
    top = scores[0]
    assert top == EndpointScore(
        name="lite-a",
        endpoint="wss://lite-a.finney.example:443",
        kind="lite",
        lag_blocks=0,
        error_rate=0.0,
        p95_latency_ms=90.0,
        reasons=(),
    )
    assert top.healthy
    stale = scores[-1]
    assert stale.lag_blocks == 10
    assert stale.reasons == ("lag_exceeded",)
    assert not stale.healthy


def test_select_primary_and_fallbacks():
    primary, fallbacks = select_primary_and_fallbacks(FLEET)
    assert primary.name == "lite-a"
    assert [s.name for s in fallbacks] == ["archive-a", "lite-b"]

    primary, fallbacks = select_primary_and_fallbacks(FLEET, max_fallbacks=10)
    assert [s.name for s in fallbacks] == ["archive-a", "lite-b", "archive-b"]

    primary, fallbacks = select_primary_and_fallbacks(FLEET, max_fallbacks=0)
    assert primary.name == "lite-a" and fallbacks == []


def test_require_archive_filters_lite_endpoints():
    primary, fallbacks = select_primary_and_fallbacks(FLEET, require_archive=True)
    assert primary.name == "archive-a"
    assert [s.name for s in fallbacks] == ["archive-b"]


def test_output_is_independent_of_input_order():
    expected = score_endpoints(FLEET)
    for perm in itertools.permutations(FLEET):
        assert score_endpoints(perm) == expected
        assert select_primary_and_fallbacks(perm) == select_primary_and_fallbacks(FLEET)


def test_ties_break_archive_first_then_name():
    twins = [obs("z-lite"), obs("b-archive", kind="archive"), obs("a-lite"), obs("a-archive", kind="archive")]
    assert [s.name for s in score_endpoints(twins)] == ["a-archive", "b-archive", "a-lite", "z-lite"]


def test_lag_and_latency_thresholds_are_inclusive():
    fleet = [obs("fresh", head=1005), obs("edge", head=1000, latencies=(1500,)), obs("over", head=999)]
    by_name = {s.name: s for s in score_endpoints(fleet)}
    assert by_name["edge"].lag_blocks == 5 and by_name["edge"].healthy
    assert by_name["over"].reasons == ("lag_exceeded",)

    slow = {s.name: s for s in score_endpoints(fleet, max_latency_ms=1499.5)}
    assert slow["edge"].reasons == ("latency_exceeded",)
    strict = {s.name: s for s in score_endpoints(fleet, max_lag_blocks=0)}
    assert [n for n, s in strict.items() if s.healthy] == ["fresh"]


def test_p95_uses_nearest_rank():
    samples = list(range(1, 101))  # p95 nearest-rank -> 95
    (score,) = score_endpoints([obs("x", latencies=reversed(samples))])
    assert score.p95_latency_ms == 95.0
    (single,) = score_endpoints([obs("y", latencies=[42])])
    assert single.p95_latency_ms == 42.0
    (pair,) = score_endpoints([obs("z", latencies=[10, 3000])])
    assert pair.p95_latency_ms == 3000.0 and pair.reasons == ("latency_exceeded",)


def test_missing_data_marks_endpoint_unhealthy_and_ranks_last():
    fleet = [
        obs("dead", head=None, latencies=(), requests=0),
        obs("failing", requests=10, errors=10),
        obs("ok"),
    ]
    scores = score_endpoints(fleet)
    assert [s.name for s in scores] == ["ok", "failing", "dead"]
    dead = scores[-1]
    assert dead.lag_blocks is None and dead.error_rate is None and dead.p95_latency_ms is None
    assert dead.reasons == ("no_finalized_head", "no_requests", "no_latency_samples")
    assert scores[1].error_rate == 1.0 and scores[1].reasons == ("all_requests_failed",)


def test_empty_and_all_unhealthy_inputs():
    assert score_endpoints([]) == []
    assert select_primary_and_fallbacks([]) == (None, [])
    assert select_primary_and_fallbacks([obs("dead", head=None)]) == (None, [])
    assert select_primary_and_fallbacks([obs("lite")], require_archive=True) == (None, [])


def test_secrets_never_leak():
    observation = obs("leaky")
    assert SECRET not in repr(observation)
    (score,) = score_endpoints([observation])
    assert score.endpoint == "wss://leaky.finney.example:443"
    assert SECRET not in repr(score)
    assert SECRET not in repr(select_primary_and_fallbacks([observation]))


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://API.Finney.example/v1/" + SECRET, "https://api.finney.example"),
        ("WSS://[::1]:9944", "wss://[::1]:9944"),
        ("not a url " + SECRET, "<invalid-url>"),
        ("wss://host:notaport/" + SECRET, "<invalid-url>"),
    ],
)
def test_url_redaction(url, expected):
    (score,) = score_endpoints([obs("x", url=url)])
    assert score.endpoint == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"url": "   "},
        {"kind": "full"},
        {"finalized_block": -1},
        {"finalized_block": True},
        {"finalized_block": "1000"},
        {"latencies_ms": "100"},
        {"latencies_ms": None},
        {"latencies_ms": [100, -1]},
        {"latencies_ms": [float("nan")]},
        {"latencies_ms": [float("inf")]},
        {"latencies_ms": [True]},
        {"requests": -1},
        {"requests": 1.5},
        {"errors": 11},
        {"errors": -1},
    ],
)
def test_rejects_malformed_observations_without_leaking_url(kwargs):
    base = dict(name="n", url=f"wss://{SECRET}@host", kind="lite", finalized_block=1,
                latencies_ms=[1], requests=10, errors=0)
    with pytest.raises((TypeError, ValueError)) as excinfo:
        EndpointObservation(**{**base, **kwargs})
    assert SECRET not in str(excinfo.value)


def test_latencies_are_normalized_to_float_tuple():
    observation = obs("x", latencies=[3, 1, 2])
    assert observation.latencies_ms == (3.0, 1.0, 2.0)
    hash(observation)  # frozen and hashable


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_lag_blocks": -1},
        {"max_lag_blocks": 1.5},
        {"max_lag_blocks": True},
        {"max_latency_ms": 0},
        {"max_latency_ms": float("nan")},
        {"max_latency_ms": "1500"},
    ],
)
def test_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        score_endpoints(FLEET, **kwargs)


def test_rejects_non_observations_and_duplicate_names():
    with pytest.raises(TypeError):
        score_endpoints([{"name": "x"}])
    with pytest.raises(ValueError):
        score_endpoints([obs("dup"), obs("dup", kind="archive")])
    with pytest.raises(ValueError):
        select_primary_and_fallbacks(FLEET, max_fallbacks=-1)
