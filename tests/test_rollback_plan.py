import pytest

from subnet_upgrade_radar.rollback_plan import (
    generate_rollback_checklist,
    render_rollback_markdown,
)


def test_reversible_upgrade_without_migrations():
    plan = generate_rollback_checklist("1.2.3", "v1.3.0")
    assert plan["reversible"] is True
    assert plan["verdict"] == "reversible"
    assert plan["current_release"] == "v1.2.3"
    assert plan["target_release"] == "v1.3.0"
    assert plan["storage_migrations"] == []
    assert plan["irreversible_reasons"] == []
    assert plan["warnings"] == []
    assert "subnet-node-ctl install --release v1.2.3" in plan["rollback_commands"]
    assert plan["rollback_commands"][0] == "systemctl stop subnet-node"
    assert plan["rollback_commands"][-1] == "subnet-node-ctl status --json"


def test_irreversible_storage_migration_is_flagged():
    plan = generate_rollback_checklist(
        "v1.2.3",
        "v2.0.0",
        storage_migrations=[
            {"name": "SubnetEmissionWeights_v2", "description": "Vec<u16> -> Vec<u64>"}
        ],
    )
    assert plan["reversible"] is False
    assert plan["verdict"] == "irreversible"
    assert plan["irreversible_reasons"] == [
        "storage migration 'SubnetEmissionWeights_v2' cannot be reversed: Vec<u16> -> Vec<u64>"
    ]
    assert any("MUST succeed" in c for c in plan["rollback_commands"])
    assert plan["verification_gates"][0].startswith("snapshot ")


def test_reversible_migration_keeps_upgrade_reversible():
    plan = generate_rollback_checklist(
        "1.0.0", "1.0.1", storage_migrations=[{"name": "noop", "reversible": True}]
    )
    assert plan["reversible"] is True
    assert plan["storage_migrations"][0]["reversible"] is True
    assert plan["irreversible_reasons"] == []


def test_string_migration_defaults_to_irreversible():
    plan = generate_rollback_checklist("1.0.0", "1.1.0", storage_migrations=["m1"])
    assert plan["reversible"] is False
    assert plan["irreversible_reasons"] == ["storage migration 'm1' cannot be reversed"]


def test_migrations_are_sorted_deterministically():
    a = generate_rollback_checklist("1.0.0", "2.0.0", storage_migrations=["zeta", "alpha"])
    b = generate_rollback_checklist("1.0.0", "2.0.0", storage_migrations=["alpha", "zeta"])
    assert a == b
    assert [m["name"] for m in a["storage_migrations"]] == ["alpha", "zeta"]


def test_same_release_warns():
    plan = generate_rollback_checklist("1.0.0", "v1.0.0")
    assert plan["warnings"] == [
        "current and target release are identical; nothing to roll back"
    ]


def test_generation_is_deterministic():
    kwargs = {"storage_migrations": ["m"]}
    assert generate_rollback_checklist("1.0.0", "2.0.0", **kwargs) == (
        generate_rollback_checklist("1.0.0", "2.0.0", **kwargs)
    )


@pytest.mark.parametrize("bad", ["", "1.2", "latest", "1.2.3.4", "v1.x.0"])
def test_invalid_release_rejected(bad):
    with pytest.raises(ValueError):
        generate_rollback_checklist(bad, "1.0.0")
    with pytest.raises(ValueError):
        generate_rollback_checklist("1.0.0", bad)


def test_non_string_release_rejected():
    with pytest.raises(TypeError):
        generate_rollback_checklist(123, "1.0.0")


def test_mapping_migration_requires_name():
    with pytest.raises(ValueError):
        generate_rollback_checklist("1.0.0", "1.1.0", storage_migrations=[{"reversible": True}])


def test_empty_migration_name_rejected():
    with pytest.raises(ValueError):
        generate_rollback_checklist("1.0.0", "1.1.0", storage_migrations=["  "])


def test_bad_migration_type_rejected():
    with pytest.raises(TypeError):
        generate_rollback_checklist("1.0.0", "1.1.0", storage_migrations=[42])


def test_storage_migrations_string_rejected():
    with pytest.raises(TypeError):
        generate_rollback_checklist("1.0.0", "1.1.0", storage_migrations="m1")


def test_render_markdown_reversible():
    md = render_rollback_markdown(generate_rollback_checklist("1.0.0", "1.1.0"))
    assert md.startswith("# Subnet node rollback plan\n")
    assert "- Verdict: **reversible**" in md
    assert "- none" in md
    assert "## Rollback commands" in md
    assert "- [ ] node reports release v1.0.0 after rollback" in md
    assert "## Irreversibility reasons" not in md
    assert md.endswith("\n")


def test_render_markdown_irreversible_includes_reasons():
    plan = generate_rollback_checklist(
        "1.0.0", "2.0.0", storage_migrations=[{"name": "m1", "description": "rewrite"}]
    )
    md = render_rollback_markdown(plan)
    assert "- Verdict: **irreversible**" in md
    assert "- m1 (irreversible) - rewrite" in md
    assert "## Irreversibility reasons" in md
    assert "## Warnings" not in md


def test_render_markdown_is_deterministic():
    plan = generate_rollback_checklist("1.0.0", "2.0.0", storage_migrations=["b", "a"])
    assert render_rollback_markdown(plan) == render_rollback_markdown(plan)
