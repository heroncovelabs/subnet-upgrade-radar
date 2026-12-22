import pytest

from subnet_upgrade_radar.api_compatibility_diff import (
    ApiEndpoint,
    diff_api_compatibility,
)


def ep(path="/q", method="POST", req=(), resp=()):
    return ApiEndpoint(path, method, frozenset(req), frozenset(resp))


def kinds(changes):
    return [(c.kind, c.classification, c.field) for c in changes]


def test_identical_is_empty():
    inv = [ep(req=["a"], resp=["x"])]
    assert diff_api_compatibility(inv, list(inv)) == []


def test_empty_and_none():
    assert diff_api_compatibility([], []) == []
    assert diff_api_compatibility(None, None) == []


def test_endpoint_added_and_removed():
    out = diff_api_compatibility([ep("/old")], [ep("/new")])
    assert kinds(out) == [
        ("endpoint_added", "additive", None),
        ("endpoint_removed", "breaking", None),
    ]


def test_required_field_added_breaking_removed_neutral():
    out = diff_api_compatibility([ep(req=["a"])], [ep(req=["b"])])
    assert kinds(out) == [
        ("required_field_added", "breaking", "b"),
        ("required_field_removed", "neutral", "a"),
    ]


def test_response_fields():
    out = diff_api_compatibility([ep(resp=["x"])], [ep(resp=["y"])])
    assert kinds(out) == [
        ("response_field_removed", "breaking", "x"),
        ("response_field_added", "additive", "y"),
    ]


def test_method_is_part_of_identity_and_case_insensitive():
    assert diff_api_compatibility([ep(method="get")], [ep(method="GET")]) == []
    out = diff_api_compatibility([ep(method="GET")], [ep(method="POST")])
    assert [c.kind for c in out] == ["endpoint_removed", "endpoint_added"]


def test_mapping_input_and_order_independence():
    a = [{"path": "/a", "method": "get", "response_fields": ["x"]}, ep("/b")]
    b = [ep("/b"), {"path": "/a", "response_fields": []}]
    assert kinds(diff_api_compatibility(a, b)) == [
        ("response_field_removed", "breaking", "x")
    ]
    assert diff_api_compatibility(a, b) == diff_api_compatibility(list(reversed(a)), b)


def test_duplicates_merge():
    out = diff_api_compatibility([ep(req=["a"]), ep(req=["b"])], [ep(req=["a", "b"])])
    assert out == []


def test_bad_entry_raises():
    with pytest.raises(TypeError):
        diff_api_compatibility([42], [])


def test_endpoint_normalizes():
    e = ApiEndpoint(" /x ", "post", ["a"], ["b"])
    assert (e.path, e.method) == ("/x", "POST")
    assert e.required_fields == frozenset({"a"})
