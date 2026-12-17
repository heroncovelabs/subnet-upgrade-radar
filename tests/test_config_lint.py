import pytest

from subnet_upgrade_radar.config_lint import ConfigIssue, lint_subnet_config


def _valid_config(**overrides):
    config = {
        "netuid": 18,
        "tempo": 360,
        "hyperparameters": {"tempo": 360},
        "rpc_url": "wss://entrypoint-finney.opentensor.ai:443",
        "rpc_endpoints": ["wss://backup.example.org:443"],
        "wallet": {"name": "validator", "password": "${WALLET_PASSWORD}"},
    }
    config.update(overrides)
    return config


def _codes(issues):
    return [(issue.code, issue.path) for issue in issues]


def test_valid_config_has_no_issues():
    assert lint_subnet_config(_valid_config()) == []


def test_empty_config_reports_required_fields():
    assert _codes(lint_subnet_config({})) == [
        ("netuid_missing", "netuid"),
        ("rpc_missing", "rpc_endpoints"),
        ("tempo_missing", "tempo"),
    ]


@pytest.mark.parametrize("value", [None, "config", ["netuid", 1], 42])
def test_non_mapping_config_is_reported_not_raised(value):
    assert lint_subnet_config(value) == [
        ConfigIssue("config_invalid", "error", "", "Config must be a mapping.")
    ]


@pytest.mark.parametrize("netuid", [0, 1, 65535])
def test_netuid_bounds_accepted(netuid):
    assert lint_subnet_config(_valid_config(netuid=netuid)) == []


@pytest.mark.parametrize("netuid", [-1, 65536])
def test_netuid_out_of_range(netuid):
    assert _codes(lint_subnet_config(_valid_config(netuid=netuid))) == [
        ("netuid_out_of_range", "netuid"),
    ]


@pytest.mark.parametrize("netuid", ["1", 1.0, True, None])
def test_netuid_wrong_type(netuid):
    assert _codes(lint_subnet_config(_valid_config(netuid=netuid))) == [("netuid_invalid", "netuid")]


@pytest.mark.parametrize("tempo", [0, -5, 65536])
def test_tempo_out_of_range(tempo):
    config = _valid_config(tempo=tempo, hyperparameters={})
    assert _codes(lint_subnet_config(config)) == [("tempo_out_of_range", "tempo")]


def test_tempo_wrong_type():
    config = _valid_config(tempo="360", hyperparameters={})
    assert _codes(lint_subnet_config(config)) == [("tempo_invalid", "tempo")]


def test_tempo_mismatch_with_hyperparameters():
    issues = lint_subnet_config(_valid_config(hyperparameters={"tempo": 99}))
    assert _codes(issues) == [("tempo_mismatch", "hyperparameters.tempo")]
    assert "99" in issues[0].message and "360" in issues[0].message


def test_tempo_only_in_hyperparameters_is_accepted():
    config = _valid_config()
    del config["tempo"]
    assert lint_subnet_config(config) == []


def test_invalid_nested_tempo_reported_without_mismatch():
    issues = lint_subnet_config(_valid_config(hyperparameters={"tempo": 0}))
    assert _codes(issues) == [("tempo_out_of_range", "hyperparameters.tempo")]


def test_single_rpc_endpoint_missing_failover():
    config = _valid_config(rpc_endpoints=[])
    issues = lint_subnet_config(config)
    assert _codes(issues) == [("rpc_failover_missing", "rpc_endpoints")]
    assert issues[0].severity == "warning"


def test_duplicate_rpc_endpoints_do_not_count_as_failover():
    url = "wss://entrypoint-finney.opentensor.ai:443"
    config = _valid_config(rpc_url=url, rpc_endpoints=[url, f" {url} "])
    assert _codes(lint_subnet_config(config)) == [("rpc_failover_missing", "rpc_endpoints")]


def test_malformed_rpc_entries_are_reported():
    config = _valid_config(rpc_url="", rpc_endpoints=["wss://a.example:443", 5, "wss://b.example:99999"])
    assert _codes(lint_subnet_config(config)) == [
        ("rpc_endpoint_invalid", "rpc_endpoints[1]"),
        ("rpc_endpoint_invalid", "rpc_endpoints[2]"),
        ("rpc_endpoint_invalid", "rpc_url"),
    ]


def test_rpc_endpoints_not_a_list():
    config = _valid_config(rpc_endpoints="wss://b.example:443")
    assert _codes(lint_subnet_config(config)) == [
        ("rpc_endpoint_invalid", "rpc_endpoints"),
        ("rpc_failover_missing", "rpc_endpoints"),
    ]


def test_insecure_default_rpc_ports():
    config = _valid_config(rpc_url="ws://127.0.0.1:9944", rpc_endpoints=["http://node.example:9933"])
    issues = lint_subnet_config(config)
    assert _codes(issues) == [
        ("insecure_default_port", "rpc_endpoints[0]"),
        ("insecure_default_port", "rpc_url"),
    ]
    assert all(issue.severity == "warning" for issue in issues)


def test_insecure_default_port_fields():
    config = _valid_config(prometheus_port=9615, axon_port=8091, port=30333, rpc_port="9944")
    assert _codes(lint_subnet_config(config)) == [
        ("insecure_default_port", "port"),
        ("insecure_default_port", "prometheus_port"),
    ]


def test_plaintext_secrets_are_flagged_without_echoing_values():
    secrets = ["hunter2-super-secret", "abandon ability able about above absent", "sk-live-123"]
    config = _valid_config(
        api_key=secrets[2],
        wallet={"name": "validator", "password": secrets[0]},
        hotkeys=[{"Mnemonic": secrets[1]}],
    )
    issues = lint_subnet_config(config)
    assert _codes(issues) == [
        ("plaintext_secret", "api_key"),
        ("plaintext_secret", "hotkeys[0].Mnemonic"),
        ("plaintext_secret", "wallet.password"),
    ]
    rendered = repr(issues)
    for secret in secrets:
        assert secret not in rendered


@pytest.mark.parametrize("value", ["${TOKEN}", "env:TOKEN", "file:/run/secrets/token", "vault:kv/t", "", None, 7])
def test_secret_references_and_non_strings_are_allowed(value):
    assert lint_subnet_config(_valid_config(auth_token=value)) == []


def test_rpc_url_credentials_are_not_echoed():
    config = _valid_config(rpc_url="ws://user:s3cr3tpw@node.example:9944")
    issues = lint_subnet_config(config)
    assert _codes(issues) == [("insecure_default_port", "rpc_url")]
    assert "s3cr3tpw" not in repr(issues)


def test_self_referencing_config_does_not_recurse_forever():
    config = _valid_config()
    config["extra"] = config
    assert lint_subnet_config(config) == []


def test_errors_sort_before_warnings_and_results_are_deterministic():
    config = _valid_config(netuid=-3, rpc_endpoints=[], password="plain")
    first = lint_subnet_config(config)
    assert first == lint_subnet_config(dict(reversed(list(config.items()))))
    assert [issue.severity for issue in first] == ["error", "error", "warning"]
    assert all(isinstance(issue, ConfigIssue) for issue in first)


def test_config_issue_is_immutable():
    issue = ConfigIssue("netuid_missing", "error", "netuid", "netuid is required.")
    with pytest.raises(AttributeError):
        issue.code = "other"
