import json

import pytest

from subnet_upgrade_radar.mcp_registry import (
    REDACTED,
    McpToolSpec,
    detect_tool_name_collisions,
    export_mcp_tools_json,
    load_subnet_tool_registry,
)


def _manifests():
    return [
        {
            "netuid": 18,
            "subnet": "zeus",
            "endpoint": "https://example.invalid",
            "api_key": "sk-live-should-not-leak",
            "tools": [
                {
                    "name": "forecast",
                    "description": "Weather forecast.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}},
                        "required": ["lat", "lon"],
                    },
                },
                {"name": "search", "description": "Search history."},
            ],
        },
        {
            "netuid": 1,
            "subnet": "apex",
            "tools": [
                {"name": "search", "description": "Web search.", "input_schema": {"type": "object"}},
                {"name": "generate"},
            ],
        },
    ]


def test_load_flattens_and_sorts_by_netuid_then_name():
    registry = load_subnet_tool_registry(_manifests())
    assert [(spec.netuid, spec.name) for spec in registry] == [
        (1, "generate"),
        (1, "search"),
        (18, "forecast"),
        (18, "search"),
    ]
    assert registry[0] == McpToolSpec(1, "apex", "generate", "", {"type": "object", "properties": {}})
    assert registry[1].input_schema == {"type": "object"}
    assert registry[2].input_schema["required"] == ["lat", "lon"]
    assert registry[2].qualified_name == "sn18_forecast"


def test_load_is_deterministic_regardless_of_manifest_order():
    manifests = _manifests()
    assert load_subnet_tool_registry(manifests) == load_subnet_tool_registry(list(reversed(manifests)))


def test_load_defaults_subnet_name_and_accepts_empty_inputs():
    assert load_subnet_tool_registry([]) == []
    assert load_subnet_tool_registry(iter([])) == []
    assert load_subnet_tool_registry([{"netuid": 0}]) == []
    (spec,) = load_subnet_tool_registry([{"netuid": 65535, "tools": [{"name": "ping"}]}])
    assert spec.subnet == "sn65535"
    (longest,) = load_subnet_tool_registry([{"netuid": 1, "tools": [{"name": "x" * 60}]}])
    assert len(longest.qualified_name) == 64


def test_load_does_not_alias_caller_schema():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    (spec,) = load_subnet_tool_registry([{"netuid": 1, "tools": [{"name": "s", "inputSchema": schema}]}])
    schema["properties"]["q"]["type"] = "integer"
    assert spec.input_schema["properties"]["q"]["type"] == "string"


@pytest.mark.parametrize(
    "manifests",
    [
        None,
        "not-a-list",
        {"netuid": 1},
        [None],
        [{"tools": []}],
        [{"netuid": True, "tools": []}],
        [{"netuid": -1, "tools": []}],
        [{"netuid": 65536, "tools": []}],
        [{"netuid": "1", "tools": []}],
        [{"netuid": 1, "subnet": "  ", "tools": []}],
        [{"netuid": 1, "subnet": 7, "tools": []}],
        [{"netuid": 1, "tools": {"name": "x"}}],
        [{"netuid": 1, "tools": ["x"]}],
        [{"netuid": 1, "tools": [{}]}],
        [{"netuid": 1, "tools": [{"name": ""}]}],
        [{"netuid": 1, "tools": [{"name": "has space"}]}],
        [{"netuid": 1, "tools": [{"name": "x" * 65}]}],
        [{"netuid": 1, "tools": [{"name": "x" * 62}]}],
        [{"netuid": 1, "tools": [{"name": "x\n"}]}],
        [{"netuid": 1, "tools": [{"name": "x", "description": 3}]}],
        [{"netuid": 1, "tools": [{"name": "x", "inputSchema": []}]}],
        [{"netuid": 1, "tools": [{"name": "x", "inputSchema": {"type": "string"}}]}],
        [{"netuid": 1, "tools": [{"name": "x", "inputSchema": {"default": object()}}]}],
        [{"netuid": 1, "tools": [{"name": "x", "inputSchema": {"default": float("nan")}}]}],
        [{"netuid": 1, "tools": [{"name": "x", "inputSchema": {1: "non-string key"}}]}],
    ],
)
def test_load_rejects_malformed_manifests(manifests):
    with pytest.raises(ValueError):
        load_subnet_tool_registry(manifests)


def test_errors_do_not_echo_secret_values():
    secret = "sk-live-should-not-leak"
    bad = [{"netuid": 1, "api_key": secret, "tools": [{"name": secret + " !", "token": secret}]}]
    with pytest.raises(ValueError) as excinfo:
        load_subnet_tool_registry(bad)
    assert secret not in str(excinfo.value)
    assert "manifest #0 tool #0" in str(excinfo.value)


def test_secret_values_in_schemas_are_redacted():
    schema = {
        "type": "object",
        "api_key": "sk-top-level",
        "properties": {
            "wallet_password": {"type": "string", "default": "hunter2", "examples": ["hunter3"]},
            "limit": {"type": "integer", "default": 10},
        },
        "x-auth": {"bearer_token": "abc123", "tokens": ["t1", "t2"]},
    }
    (spec,) = load_subnet_tool_registry([{"netuid": 1, "tools": [{"name": "t", "inputSchema": schema}]}])
    assert spec.input_schema == {
        "type": "object",
        "api_key": REDACTED,
        "properties": {
            "wallet_password": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        "x-auth": {"bearer_token": REDACTED, "tokens": [REDACTED, REDACTED]},
    }
    exported = export_mcp_tools_json([spec])
    for leaked in ("sk-top-level", "hunter2", "hunter3", "abc123"):
        assert leaked not in exported


def test_detect_collisions_across_and_within_subnets():
    registry = load_subnet_tool_registry(_manifests())
    assert detect_tool_name_collisions(registry) == {"search": [1, 18]}

    duplicated = load_subnet_tool_registry(
        [{"netuid": 5, "tools": [{"name": "dup"}, {"name": "dup"}, {"name": "solo"}]}]
    )
    assert detect_tool_name_collisions(duplicated) == {"dup": [5, 5]}


def test_detect_collisions_empty_and_deterministic():
    assert detect_tool_name_collisions([]) == {}
    registry = load_subnet_tool_registry(
        [
            {"netuid": 9, "tools": [{"name": "b"}, {"name": "a"}]},
            {"netuid": 2, "tools": [{"name": "b"}, {"name": "a"}]},
        ]
    )
    result = detect_tool_name_collisions(reversed(registry))
    assert list(result) == ["a", "b"]
    assert result == {"a": [2, 9], "b": [2, 9]}


def test_registry_functions_reject_non_spec_items():
    with pytest.raises(TypeError):
        detect_tool_name_collisions([{"name": "x"}])
    with pytest.raises(TypeError):
        export_mcp_tools_json(["x"])


def test_export_namespaces_tools_and_is_valid_mcp_json():
    exported = export_mcp_tools_json(load_subnet_tool_registry(_manifests()))
    document = json.loads(exported)
    assert [tool["name"] for tool in document["tools"]] == [
        "sn1_generate",
        "sn1_search",
        "sn18_forecast",
        "sn18_search",
    ]
    assert document["tools"][1] == {
        "name": "sn1_search",
        "description": "[SN1 apex] Web search.",
        "inputSchema": {"type": "object"},
    }
    assert document["tools"][0]["description"] == "[SN1 apex]"
    assert "sk-live-should-not-leak" not in exported
    assert "example.invalid" not in exported


def test_export_is_deterministic_and_order_independent():
    registry = load_subnet_tool_registry(_manifests())
    first = export_mcp_tools_json(registry)
    assert first == export_mcp_tools_json(list(reversed(registry)))
    assert first == export_mcp_tools_json(load_subnet_tool_registry(list(reversed(_manifests()))))


def test_export_empty_registry():
    assert json.loads(export_mcp_tools_json([])) == {"tools": []}


def test_export_rejects_duplicate_tools_within_a_subnet():
    registry = load_subnet_tool_registry([{"netuid": 3, "tools": [{"name": "dup"}, {"name": "dup"}]}])
    with pytest.raises(ValueError, match="sn3_dup"):
        export_mcp_tools_json(registry)


def test_export_does_not_share_schema_with_registry():
    (spec,) = load_subnet_tool_registry([{"netuid": 1, "tools": [{"name": "t"}]}])
    spec.to_mcp_dict()["inputSchema"]["properties"]["injected"] = {}
    assert spec.input_schema == {"type": "object", "properties": {}}


def test_spec_is_frozen_and_hashable():
    spec = McpToolSpec(1, "apex", "t", "d")
    with pytest.raises(AttributeError):
        spec.name = "other"  # type: ignore[misc]
    assert hash(spec) == hash(McpToolSpec(1, "apex", "t", "d", {"type": "object"}))
