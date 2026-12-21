import pytest

from subnet_upgrade_radar.runner_version_rollout_matrix import (
    ReleasePin,
    build_rollout_matrix,
    render_markdown,
)

PINNED_DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64
PIN = ReleasePin(runner_version="2.4.1", relay_policy_digest=PINNED_DIGEST)


def _host(host_id, scope="public repo", version="2.4.1", digest=PINNED_DIGEST, **extra):
    host = {
        "host_id": host_id,
        "repo_scope": scope,
        "runner_version": version,
        "relay_policy_digest": digest,
    }
    host.update(extra)
    return host


def test_all_hosts_matching_pin_are_compliant():
    matrix = build_rollout_matrix(PIN, [_host("relay-b"), _host("relay-a", "private repo")])
    assert matrix.compliant
    assert [row.host_id for row in matrix.rows] == ["relay-a", "relay-b"]
    assert all(row.status == "compliant" for row in matrix.rows)
    assert matrix.non_compliant == ()


def test_classifies_each_kind_of_drift():
    hosts = [
        _host("h1", version="2.4.0"),
        _host("h2", version="2.10.0"),
        _host("h3", digest=OTHER_DIGEST),
        _host("h4", version="1.9.9", digest=OTHER_DIGEST),
    ]
    matrix = build_rollout_matrix(PIN, hosts)
    by_id = {row.host_id: row for row in matrix.rows}
    assert by_id["h1"].version_status == "behind"
    assert by_id["h1"].status == "version_drift"
    assert by_id["h2"].version_status == "ahead"
    assert by_id["h2"].status == "version_drift"
    assert by_id["h3"].version_status == "match"
    assert by_id["h3"].status == "digest_drift"
    assert by_id["h4"].status == "version_and_digest_drift"
    assert not matrix.compliant
    assert [row.host_id for row in matrix.non_compliant] == ["h1", "h2", "h3", "h4"]


def test_inactive_hosts_are_skipped_and_do_not_affect_compliance():
    hosts = [_host("live"), _host("retired", version="1.0.0", active=False)]
    matrix = build_rollout_matrix(PIN, hosts)
    assert matrix.compliant
    retired = matrix.rows[1]
    assert retired.status == "skipped"
    assert matrix.active_rows == (matrix.rows[0],)


def test_scope_totals_split_public_and_private_repo():
    hosts = [
        _host("p1"),
        _host("p2", version="2.3.0"),
        _host("q1", "private repo"),
        _host("q2", "private repo", active=False),
    ]
    matrix = build_rollout_matrix(PIN, hosts)
    assert matrix.scope_totals == {
        "public repo": {"active": 2, "compliant": 1, "non_compliant": 1, "skipped": 0},
        "private repo": {"active": 1, "compliant": 1, "non_compliant": 0, "skipped": 1},
    }


def test_output_is_deterministic_regardless_of_input_order():
    hosts = [_host("c"), _host("a", digest=OTHER_DIGEST), _host("b", "private repo")]
    first = build_rollout_matrix(PIN, hosts)
    second = build_rollout_matrix(PIN, list(reversed(hosts)))
    assert first == second
    assert render_markdown(first) == render_markdown(second)


def test_render_markdown_contains_verdict_rows_and_signature():
    matrix = build_rollout_matrix(PIN, [_host("relay-a"), _host("relay-b", version="2.4.0")])
    text = render_markdown(matrix)
    assert "Verdict: **NON-COMPLIANT**" in text
    assert "| relay-b | public repo | 2.4.0 | behind | match | version_drift |" in text
    assert "- public repo: 1/2 active hosts compliant, 0 skipped" in text
    assert "- private repo: 0/0 active hosts compliant, 0 skipped" in text
    assert text.endswith("-- The Ormas team\n")


@pytest.mark.parametrize(
    "version, digest",
    [
        ("2.4", PINNED_DIGEST),
        ("v2.4.1", PINNED_DIGEST),
        ("02.4.1", PINNED_DIGEST),
        ("2.4.1", "sha256:" + "A" * 64),
        ("2.4.1", "md5:" + "a" * 32),
        ("2.4.1", "sha256:" + "a" * 63),
    ],
)
def test_release_pin_rejects_malformed_values(version, digest):
    with pytest.raises(ValueError):
        ReleasePin(runner_version=version, relay_policy_digest=digest)


def test_release_pin_rejects_non_string_values():
    with pytest.raises(TypeError):
        ReleasePin(runner_version=241, relay_policy_digest=PINNED_DIGEST)
    with pytest.raises(TypeError):
        ReleasePin(runner_version="2.4.1", relay_policy_digest=None)


def test_rejects_invalid_pin_and_hosts_container():
    with pytest.raises(TypeError):
        build_rollout_matrix({"runner_version": "2.4.1"}, [_host("a")])
    with pytest.raises(TypeError):
        build_rollout_matrix(PIN, "relay-a")
    with pytest.raises(TypeError):
        build_rollout_matrix(PIN, [["relay-a"]])


def test_rejects_empty_fleet_and_fleet_without_active_hosts():
    with pytest.raises(ValueError, match="no active hosts"):
        build_rollout_matrix(PIN, [])
    with pytest.raises(ValueError, match="no active hosts"):
        build_rollout_matrix(PIN, [_host("a", active=False)])


def test_rejects_duplicate_host_ids():
    with pytest.raises(ValueError, match="duplicate host_id: a"):
        build_rollout_matrix(PIN, [_host("a"), _host("a", "private repo")])


@pytest.mark.parametrize("missing", ["host_id", "repo_scope", "runner_version", "relay_policy_digest"])
def test_rejects_missing_host_keys(missing):
    host = _host("a")
    del host[missing]
    with pytest.raises(ValueError, match=f"missing required key: {missing}"):
        build_rollout_matrix(PIN, [host])


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"host_id": ""}, ValueError),
        ({"host_id": 7}, ValueError),
        ({"host_id": "bad host"}, ValueError),
        ({"repo_scope": "internal"}, ValueError),
        ({"active": "yes"}, TypeError),
        ({"runner_version": "latest"}, ValueError),
        ({"runner_version": 2.4}, TypeError),
        ({"relay_policy_digest": "sha256:xyz"}, ValueError),
    ],
)
def test_rejects_malformed_host_fields(overrides, error):
    host = _host("a")
    host.update(overrides)
    with pytest.raises(error):
        build_rollout_matrix(PIN, [host])


def test_inactive_hosts_are_still_validated():
    with pytest.raises(ValueError):
        build_rollout_matrix(PIN, [_host("a"), _host("b", version="bad", active=False)])
