import pytest

from subnet_upgrade_radar.rpc_compat import check_rpc_method_compat


def test_identical_sets_are_compatible():
    result = check_rpc_method_compat(["chain_getHeader"], ["chain_getHeader"])
    assert result == {"compatible": True, "missing": [], "renamed": [], "deprecated": []}


def test_missing_method_reported():
    result = check_rpc_method_compat(["state_getStorage", "author_submitExtrinsic"], ["state_getStorage"])
    assert result["compatible"] is False
    assert result["missing"] == ["author_submitExtrinsic"]
    assert result["renamed"] == []


def test_version_suffix_rename_detected():
    result = check_rpc_method_compat(["subnet_getInfo"], ["subnet_getInfo_v2"])
    assert result["compatible"] is True
    assert result["renamed"] == [{"from": "subnet_getInfo", "to": "subnet_getInfo_v2"}]
    assert result["missing"] == []


def test_case_and_underscore_rename_detected():
    result = check_rpc_method_compat(["getBlockHash"], ["get_block_hash"])
    assert result["renamed"] == [{"from": "getBlockHash", "to": "get_block_hash"}]
    assert result["missing"] == []


def test_deprecated_endpoints_flagged():
    result = check_rpc_method_compat(
        ["state_call"],
        ["state_call", "deprecated_state_getMetadata", "state_getKeys_deprecated"],
    )
    assert result["deprecated"] == ["deprecated_state_getMetadata", "state_getKeys_deprecated"]
    assert result["compatible"] is True


def test_extra_node_methods_are_ignored():
    result = check_rpc_method_compat(["a_one"], ["a_one", "b_two"])
    assert result == {"compatible": True, "missing": [], "renamed": [], "deprecated": []}


def test_empty_inputs():
    assert check_rpc_method_compat([], []) == {
        "compatible": True,
        "missing": [],
        "renamed": [],
        "deprecated": [],
    }


def test_duplicates_and_whitespace_are_normalised():
    result = check_rpc_method_compat(["x_get", "x_get", " y_get "], ["x_get", "y_get"])
    assert result["compatible"] is True
    assert result["missing"] == []


def test_rename_target_claimed_only_once():
    result = check_rpc_method_compat(["m_get", "m_get_v1"], ["m_get_v2"])
    assert len(result["renamed"]) == 1
    assert result["renamed"][0]["to"] == "m_get_v2"
    assert result["missing"] == ["m_get_v1"]


def test_results_are_sorted_and_deterministic():
    client = ["z_call", "a_call", "m_call"]
    first = check_rpc_method_compat(client, [])
    second = check_rpc_method_compat(list(reversed(client)), [])
    assert first == second
    assert first["missing"] == ["a_call", "m_call", "z_call"]


def test_string_input_rejected():
    with pytest.raises(TypeError):
        check_rpc_method_compat("state_getStorage", [])


def test_non_string_entry_rejected():
    with pytest.raises(TypeError):
        check_rpc_method_compat([1], [])
