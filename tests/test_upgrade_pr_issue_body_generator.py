import pytest

from subnet_upgrade_radar.upgrade_pr_issue_body_generator import (
    ChangeItem,
    render_issue_body,
    render_issue_title,
)

CHANGES = [
    ChangeItem("set_weights", "breaking", "Signature\nchanged"),
    ChangeItem("add_stake", "additive", "New optional arg"),
    ChangeItem("burned_register", "breaking", "Removed"),
]

EXPECTED = """## Summary

Upgrade `org/subnet` from `505` to `508`.

- Total changes: 3
- Breaking changes: 2
- Additive changes: 1

## Breaking changes

- `burned_register`: Removed
- `set_weights`: Signature changed

## Additive changes

- `add_stake`: New optional arg

## Verification checklist

- [ ] Pin the new version and refresh the lock file
- [ ] Run the full test suite
- [ ] Address every breaking change listed above
- [ ] Review additive changes for adoption
"""


def test_title_exact_and_single_line():
    assert render_issue_title("org/subnet", "505", "508") == "Upgrade org/subnet: 505 -> 508"
    assert "\n" not in render_issue_title("a\nb", " 1 ", "2")


def test_body_exact_text():
    assert render_issue_body("org/subnet", "505", "508", CHANGES) == EXPECTED


def test_order_independent():
    assert render_issue_body("org/subnet", "505", "508", reversed(CHANGES)) == EXPECTED


def test_empty_sections_render_none():
    body = render_issue_body("r", "1", "2", [])
    assert body.count("- _none_") == 2
    assert "- Total changes: 0" in body
    only = render_issue_body("r", "1", "2", [ChangeItem("x", "additive", "s")])
    assert "## Breaking changes\n\n- _none_\n" in only
    assert "- `x`: s" in only


def test_deterministic():
    assert render_issue_body("r", "1", "2", CHANGES) == render_issue_body("r", "1", "2", CHANGES)


def test_errors():
    with pytest.raises(ValueError):
        render_issue_title("", "1", "2")
    with pytest.raises(ValueError):
        render_issue_body("r", "1", "2", [ChangeItem("x", "weird", "s")])
    with pytest.raises(TypeError):
        render_issue_body("r", "1", "2", ["x"])
