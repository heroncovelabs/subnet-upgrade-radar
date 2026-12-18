import json

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.discord_webhook_formatter import (
    COLOR_BREAKING,
    COLOR_CLEAR,
    CONTENT_LIMIT,
    EMBED_FIELD_LIMIT,
    EMBED_FIELD_NAME_LIMIT,
    EMBED_FIELD_VALUE_LIMIT,
    EMBED_TITLE_LIMIT,
    EMBED_TOTAL_LIMIT,
    WEBHOOK_PLACEHOLDER,
    format_discord_webhook,
    scrub_text,
)

ZWSP = "\N{ZERO WIDTH SPACE}"
GHP = "ghp_" + "A1b2C3d4" * 4 + "E5f6"
HEX_KEY = "ab" * 32
WEBHOOK_URL = "https://discord.com/api/webhooks/" + "1234" * 4 + "/" + "xYz9" * 10

CALL_REMOVED = MetadataChange(
    kind="call_removed",
    pallet="SubtensorModule",
    item="sudo_set_subnet_emission_weights",
    severity="breaking",
    detail="Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
)
STORAGE_CHANGED = {
    "kind": "storage_type_changed",
    "pallet": "SubtensorModule",
    "item": "SubnetEmissionWeights",
    "severity": "breaking",
    "detail": "Storage SubtensorModule.SubnetEmissionWeights changed from Vec<u16> to Vec<u64>.",
}
INFO_CHANGE = {"kind": "call_added", "pallet": "Balances", "item": "x", "severity": "info", "detail": "added"}


def event(changes, **extra):
    return {"network": "finney", "from_spec_version": 505, "to_spec_version": 506, "changes": changes, **extra}


def many_changes(count, detail="d"):
    return [
        {"kind": "call_removed", "pallet": "P", "item": f"call_{i:03d}", "severity": "breaking", "detail": detail}
        for i in range(count)
    ]


def embed_size(embed):
    size = len(embed["title"]) + len(embed["description"]) + len(embed.get("footer", {}).get("text", ""))
    return size + sum(len(f["name"]) + len(f["value"]) for f in embed.get("fields", []))


def test_embed_happy_path():
    payload = format_discord_webhook(event([STORAGE_CHANGED, CALL_REMOVED, INFO_CHANGE]))
    assert payload == {
        "embeds": [{
            "title": "Runtime upgrade on finney: spec 505 → 506",
            "description": "2 breaking changes detected.",
            "color": COLOR_BREAKING,
            "fields": [
                {
                    "name": "[storage_type_changed] SubtensorModule.SubnetEmissionWeights",
                    "value": STORAGE_CHANGED["detail"],
                    "inline": False,
                },
                {
                    "name": "[call_removed] SubtensorModule.sudo_set_subnet_emission_weights",
                    "value": "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
                    "inline": False,
                },
            ],
        }],
        "allowed_mentions": {"parse": []},
    }
    json.dumps(payload)


def test_text_happy_path():
    payload = format_discord_webhook(event([CALL_REMOVED, STORAGE_CHANGED]), mode="text")
    assert payload == {
        "content": (
            "**Runtime upgrade on finney: spec 505 → 506**\n"
            "2 breaking changes detected.\n"
            "- [storage_type_changed] SubtensorModule.SubnetEmissionWeights: " + STORAGE_CHANGED["detail"] + "\n"
            "- [call_removed] SubtensorModule.sudo_set_subnet_emission_weights: "
            "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed."
        ),
        "allowed_mentions": {"parse": []},
    }


def test_output_is_deterministic_and_deduplicated():
    first = format_discord_webhook(event([CALL_REMOVED, STORAGE_CHANGED, dict(STORAGE_CHANGED)]))
    second = format_discord_webhook(event([STORAGE_CHANGED, CALL_REMOVED]))
    assert first == second
    assert len(first["embeds"][0]["fields"]) == 2


def test_no_breaking_changes_yields_clear_payload():
    embed = format_discord_webhook(event([INFO_CHANGE]))["embeds"][0]
    assert embed == {
        "title": "Runtime upgrade on finney: spec 505 → 506",
        "description": "No breaking changes detected.",
        "color": COLOR_CLEAR,
    }
    text = format_discord_webhook({}, mode="text")["content"]
    assert text == "**Runtime upgrade on finney: spec ? → ?**\nNo breaking changes detected."


def test_invalid_versions_and_network_fall_back():
    embed = format_discord_webhook({"network": "  ", "from_spec_version": True, "to_spec_version": -1})["embeds"][0]
    assert embed["title"] == "Runtime upgrade on finney: spec ? → ?"


def test_change_without_item_or_detail():
    change = {"kind": "pallet_removed", "pallet": "Swap", "severity": "BREAKING"}
    embed = format_discord_webhook(event([change]))["embeds"][0]
    assert embed["fields"] == [{"name": "[pallet_removed] Swap", "value": "(no detail)", "inline": False}]
    assert format_discord_webhook(event([change]), mode="text")["content"].endswith("- [pallet_removed] Swap")


def test_max_changes_limits_listing_with_overflow_note():
    changes = many_changes(5)
    embed = format_discord_webhook(event(changes), max_changes=2)["embeds"][0]
    assert [f["name"] for f in embed["fields"]] == ["[call_removed] P.call_000", "[call_removed] P.call_001"]
    assert embed["footer"] == {"text": "…and 3 more breaking changes not shown."}
    content = format_discord_webhook(event(changes), mode="text", max_changes=4)["content"]
    assert content.endswith("- [call_removed] P.call_003: d\n…and 1 more breaking change not shown.")


def test_embed_never_exceeds_field_count():
    embed = format_discord_webhook(event(many_changes(40)), max_changes=100)["embeds"][0]
    assert len(embed["fields"]) == EMBED_FIELD_LIMIT
    assert embed["footer"]["text"] == "…and 15 more breaking changes not shown."


def test_long_values_are_truncated_within_discord_limits():
    long_detail = "x" * 5000
    changes = many_changes(30, detail=long_detail)
    changes[0]["pallet"] = "P" * 400
    payload = format_discord_webhook(event(changes, network="n" * 400), max_changes=25)
    embed = payload["embeds"][0]
    assert len(embed["title"]) == EMBED_TITLE_LIMIT
    assert embed["title"].endswith("…")
    for field in embed["fields"]:
        assert len(field["name"]) <= EMBED_FIELD_NAME_LIMIT
        assert len(field["value"]) <= EMBED_FIELD_VALUE_LIMIT
    assert embed_size(embed) <= EMBED_TOTAL_LIMIT
    shown = len(embed["fields"])
    assert 0 < shown < 25
    assert embed["footer"]["text"] == f"…and {30 - shown} more breaking changes not shown."


def test_text_content_is_bounded():
    content = format_discord_webhook(event(many_changes(50, detail="y" * 3000)), mode="text", max_changes=50)["content"]
    assert len(content) <= CONTENT_LIMIT
    assert content.splitlines()[-1].startswith("…and ")
    assert content.splitlines()[-1].endswith("more breaking changes not shown.")


def test_secrets_are_scrubbed_before_truncation():
    detail = f"rotate {GHP} key 0x{HEX_KEY} hook {WEBHOOK_URL} API_KEY=hunter2"
    change = dict(STORAGE_CHANGED, detail=detail)
    for mode in ("text", "embed"):
        rendered = json.dumps(format_discord_webhook(event([change]), mode=mode), ensure_ascii=False)
        for secret in (GHP, HEX_KEY, WEBHOOK_URL, "hunter2", "xYz9"):
            assert secret not in rendered
        assert WEBHOOK_PLACEHOLDER in rendered
        assert "[REDACTED:api_token]" in rendered
        assert "[REDACTED:private_key]" in rendered
        assert "API_KEY=[REDACTED:env_secret]" in rendered


def test_secret_in_network_and_pallet_is_scrubbed():
    change = dict(STORAGE_CHANGED, pallet=f"P {GHP}")
    payload = format_discord_webhook(event([change], network="TOKEN=hunter2"), mode="text")
    assert GHP not in payload["content"]
    assert "hunter2" not in payload["content"]


def test_mentions_are_defused():
    change = dict(STORAGE_CHANGED, detail="ping @everyone and <@123> and @here")
    payload = format_discord_webhook(event([change]))
    value = payload["embeds"][0]["fields"][0]["value"]
    assert value == f"ping @{ZWSP}everyone and <@{ZWSP}123> and @{ZWSP}here"
    assert payload["allowed_mentions"] == {"parse": []}


def test_scrub_text_handles_discordapp_and_plain_text():
    url = "https://canary.discordapp.com/api/webhooks/" + "9" * 6 + "/" + "t0k" * 8
    assert scrub_text(f"see {url}.") == f"see {WEBHOOK_PLACEHOLDER}"
    assert scrub_text("nothing secret here") == "nothing secret here"


@pytest.mark.parametrize("bad_event", [None, "text", [CALL_REMOVED]])
def test_rejects_non_mapping_event(bad_event):
    with pytest.raises(TypeError):
        format_discord_webhook(bad_event)


@pytest.mark.parametrize("bad_changes", ["call_removed", {"kind": "x"}, 42])
def test_rejects_malformed_changes_container(bad_changes):
    with pytest.raises(TypeError):
        format_discord_webhook(event(bad_changes))


def test_rejects_malformed_change_entry():
    with pytest.raises(TypeError):
        format_discord_webhook(event(["not a change"]))


@pytest.mark.parametrize("kwargs", [{"mode": "markdown"}, {"max_changes": 0}, {"max_changes": True}, {"max_changes": 1.5}])
def test_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        format_discord_webhook(event([CALL_REMOVED]), **kwargs)


def test_does_not_mutate_input():
    changes = [dict(STORAGE_CHANGED, detail=f"leak {GHP}")]
    original = event(changes)
    snapshot = json.dumps(original, sort_keys=True)
    format_discord_webhook(original)
    assert json.dumps(original, sort_keys=True) == snapshot
