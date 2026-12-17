import copy
import hashlib
import json

import pytest

from subnet_upgrade_radar.receipt_verify import (
    ReceiptChainResult,
    canonical_json_digest,
    verify_receipt_chain,
)


def _digest(value):
    return canonical_json_digest(value)


def _chain():
    prompt = {"prompt": "summarize", "api_key": "sk-SECRET"}
    summary = {"text": "short summary"}
    embedding = {"vector": [0.1, 0.2]}
    return [
        {
            "step_id": "fetch", "subnet": 1, "parent": None,
            "input": prompt, "input_digest": _digest(prompt),
            "output": summary, "output_digest": _digest(summary),
            "timestamp": 100, "cost": 0.5,
        },
        {
            "step_id": "embed", "subnet": 18, "parent": "fetch",
            "input": summary, "input_digest": _digest(summary),
            "output": embedding, "output_digest": _digest(embedding),
            "timestamp": 100, "cost": 0,
        },
        {
            "step_id": "store", "subnet": 9, "parent": "embed",
            "input_digest": _digest(embedding), "output_digest": _digest({"ok": True}),
            "timestamp": 105.5, "cost": 1.25,
        },
    ]


def test_valid_multi_subnet_chain():
    result = verify_receipt_chain(_chain())
    assert isinstance(result, ReceiptChainResult)
    assert result.valid is True
    assert result.errors == ()
    assert result.step_count == 3
    assert result.total_cost == pytest.approx(1.75)
    assert result.subnets == (1, 9, 18)
    assert isinstance(result.chain_digest, str) and len(result.chain_digest) == 64


def test_canonical_json_digest_is_key_order_and_whitespace_independent():
    a = {"b": 1, "a": [1, 2, {"y": "z", "x": None}]}
    b = {"a": [1, 2, {"x": None, "y": "z"}], "b": 1}
    expected = hashlib.sha256(b'{"a":[1,2,{"x":null,"y":"z"}],"b":1}').hexdigest()
    assert canonical_json_digest(a) == canonical_json_digest(b) == expected


def test_canonical_json_digest_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json_digest({"x": float("nan")})


def test_deterministic_results():
    first = verify_receipt_chain(_chain())
    second = verify_receipt_chain(copy.deepcopy(_chain()))
    assert first == second
    broken = _chain()
    broken[1]["cost"] = -1
    broken[2]["timestamp"] = 1
    assert verify_receipt_chain(broken) == verify_receipt_chain(copy.deepcopy(broken))


def test_does_not_mutate_input():
    steps = _chain()
    snapshot = copy.deepcopy(steps)
    verify_receipt_chain(steps)
    assert steps == snapshot


def test_chain_digest_changes_with_linkage():
    base = verify_receipt_chain(_chain())
    steps = _chain()
    steps[2]["subnet"] = 10
    assert verify_receipt_chain(steps).chain_digest != base.chain_digest


def test_broken_parent_child_linkage():
    steps = _chain()
    steps[2]["input_digest"] = "0" * 64
    result = verify_receipt_chain(steps)
    assert result.valid is False
    assert result.chain_digest is None
    assert result.errors == (
        "step[2] ('store'): input_digest does not match parent output_digest",
    )


def test_payload_digest_mismatch():
    steps = _chain()
    steps[1]["output"] = {"vector": [0.1, 0.3]}
    result = verify_receipt_chain(steps)
    assert result.errors == (
        "step[1] ('embed'): output_digest does not match canonical JSON of output",
    )


def test_unserializable_payload_reported():
    steps = _chain()
    steps[0]["input"] = {"bad": object()}
    result = verify_receipt_chain(steps)
    assert result.errors == (
        "step[0] ('fetch'): input payload is not canonical-JSON serializable",
    )


def test_timestamps_must_not_decrease():
    steps = _chain()
    steps[2]["timestamp"] = 99.9
    result = verify_receipt_chain(steps)
    assert result.errors == ("step[2] ('store'): timestamp decreases from previous step",)


@pytest.mark.parametrize("timestamp", [None, "100", True, float("inf"), float("nan")])
def test_invalid_timestamp(timestamp):
    steps = _chain()
    steps[0]["timestamp"] = timestamp
    result = verify_receipt_chain(steps)
    assert result.errors == ("step[0] ('fetch'): timestamp must be a finite number",)


@pytest.mark.parametrize("cost", [-0.01, None, "1", False, float("inf")])
def test_invalid_cost(cost):
    steps = _chain()
    steps[1]["cost"] = cost
    result = verify_receipt_chain(steps)
    assert result.valid is False
    assert result.errors == ("step[1] ('embed'): cost must be a finite non-negative number",)
    assert result.total_cost == pytest.approx(1.75)


def test_zero_cost_is_allowed():
    steps = _chain()
    for step in steps:
        step["cost"] = 0
    result = verify_receipt_chain(steps)
    assert result.valid is True
    assert result.total_cost == 0.0


@pytest.mark.parametrize("digest", ["", "abc", "G" * 64, "A" * 64, 123, None])
def test_malformed_digest(digest):
    steps = _chain()
    steps[2]["output_digest"] = digest
    result = verify_receipt_chain(steps)
    assert result.errors == (
        "step[2] ('store'): output_digest must be a 64-char lowercase hex SHA-256",
    )


def test_unknown_or_forward_parent():
    steps = _chain()
    steps[0]["parent"] = "embed"
    steps[1]["parent"] = "missing"
    result = verify_receipt_chain(steps)
    assert result.errors == (
        "step[0] ('fetch'): parent must reference an earlier step_id",
        "step[1] ('embed'): parent must reference an earlier step_id",
    )


def test_duplicate_step_id():
    steps = _chain()
    steps[2]["step_id"] = "fetch"
    steps[2]["parent"] = "embed"
    result = verify_receipt_chain(steps)
    assert result.errors == ("step[2] ('fetch'): duplicate step_id",)


@pytest.mark.parametrize("subnet", [-1, "1", None, True, 1.0])
def test_invalid_subnet(subnet):
    steps = _chain()
    steps[0]["subnet"] = subnet
    result = verify_receipt_chain(steps)
    assert result.errors == ("step[0] ('fetch'): subnet must be a non-negative integer",)
    assert result.subnets == (9, 18)


def test_single_root_step_is_valid():
    result = verify_receipt_chain(_chain()[:1])
    assert result.valid is True
    assert result.step_count == 1
    assert result.subnets == (1,)


@pytest.mark.parametrize("steps", [None, 42, "steps", b"x", {"step_id": "a"}])
def test_non_sequence_input(steps):
    result = verify_receipt_chain(steps)
    assert result == ReceiptChainResult(
        False, ("steps must be a sequence of mappings",), 0, 0.0, (), None
    )


@pytest.mark.parametrize("steps", [[], ()])
def test_empty_chain(steps):
    result = verify_receipt_chain(steps)
    assert result.valid is False
    assert result.errors == ("receipt chain is empty",)
    assert result.step_count == 0


def test_non_mapping_and_empty_steps():
    result = verify_receipt_chain([None, {}])
    assert result.valid is False
    assert result.step_count == 2
    assert result.errors[0] == "step[0]: step must be a mapping"
    assert "step[1]: step_id must be a non-empty string" in result.errors
    assert "step[1]: cost must be a finite non-negative number" in result.errors


def test_errors_do_not_leak_payload_secrets():
    steps = _chain()
    steps[0]["input"] = {"prompt": "summarize", "api_key": "sk-OTHER-SECRET"}
    steps[1]["input_digest"] = "f" * 64
    result = verify_receipt_chain(steps)
    assert result.valid is False
    rendered = json.dumps(result.errors) + repr(result)
    assert "SECRET" not in rendered
    assert "summarize" not in rendered
