import json

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.slack_alert_formatter import (
    FALLBACK_TEXT_LIMIT,
    HEADER_TEXT_LIMIT,
    MAX_BLOCKS,
    MAX_CHANGE_BLOCKS,
    SECTION_TEXT_LIMIT,
    TOKEN_PLACEHOLDER,
    WEBHOOK_PLACEHOLDER,
    escape_mrkdwn,
    format_slack_alert,
    scrub_text,
)

GHP = "ghp_" + "A1b2C3d4" * 4 + "E5f6"
HEX_KEY = "ab" * 32
SLACK_TOKEN = "xox" + "b-" + "1234567890-" + "aBcD" * 6
WEBHOOK_URL = "https://hooks.slack.com/services/" + "T0000/" + "B1111/" + "xYz9" * 6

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


def all_text(payload):
    return json.dumps(payload, ensure_ascii=False)


def test_happy_path_block_kit_payload():
    payload = format_slack_alert(event([STORAGE_CHANGED, CALL_REMOVED, INFO_CHANGE]))
    assert payload == {
        "text": "Runtime upgrade on finney: spec 505 → 506: 2 breaking changes detected.",
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": "Runtime upgrade on finney: spec 505 → 506"}},
            {"type": "section", "text": {"type": "mrkdwn", "text": "2 breaking changes detected."}},
            {"type": "divider"},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*[storage_type_changed]* SubtensorModule.SubnetEmissionWeights\n"
                    "Storage SubtensorModule.SubnetEmissionWeights changed from Vec&lt;u16&gt; to Vec&lt;u64&gt;.",
                },
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*[call_removed]* SubtensorModule.sudo_set_subnet_emission_weights\n"
                    "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
                },
            },
        ],
        "unfurl_links": False,
        "unfurl_media": False,
    }
    json.dumps(payload)


def test_no_breaking_changes_has_no_divider_or_overflow():
    payload = format_slack_alert(event([INFO_CHANGE]))
    assert payload["text"].endswith("No breaking changes detected.")
    assert [block["type"] for block in payload["blocks"]] == ["header", "section"]


def test_defaults_for_missing_fields():
    payload = format_slack_alert({})
    assert payload["blocks"][0]["text"]["text"] == "Runtime upgrade on finney: spec ? → ?"
    assert payload["blocks"][1]["text"]["text"] == "No breaking changes detected."


def test_invalid_spec_versions_render_as_unknown():
    payload = format_slack_alert({"from_spec_version": True, "to_spec_version": -1, "network": "  "})
    assert payload["blocks"][0]["text"]["text"] == "Runtime upgrade on finney: spec ? → ?"


def test_single_change_uses_singular_and_change_without_item_or_detail():
    payload = format_slack_alert(event([{"pallet": "Old", "severity": "BREAKING"}]))
    assert payload["blocks"][1]["text"]["text"] == "1 breaking change detected."
    assert payload["blocks"][3]["text"]["text"] == "*[change]* Old"


def test_changes_are_deduplicated_and_sorted_deterministically():
    forward = format_slack_alert(event([CALL_REMOVED, STORAGE_CHANGED, CALL_REMOVED]))
    backward = format_slack_alert(event([STORAGE_CHANGED, CALL_REMOVED]))
    assert forward == backward
    assert len(forward["blocks"]) == 5


def test_max_changes_adds_overflow_context():
    payload = format_slack_alert(event(many_changes(5)), max_changes=2)
    blocks = payload["blocks"]
    assert [b["type"] for b in blocks] == ["header", "section", "divider", "section", "section", "context"]
    assert blocks[3]["text"]["text"].startswith("*[call_removed]* P.call_000")
    assert blocks[-1]["elements"] == [{"type": "mrkdwn", "text": "…and 3 more breaking changes not shown."}]


def test_overflow_note_singular():
    payload = format_slack_alert(event(many_changes(2)), max_changes=1)
    assert payload["blocks"][-1]["elements"][0]["text"] == "…and 1 more breaking change not shown."


def test_block_count_never_exceeds_slack_limit():
    payload = format_slack_alert(event(many_changes(200)), max_changes=1000)
    assert len(payload["blocks"]) == MAX_BLOCKS
    assert sum(b["type"] == "section" for b in payload["blocks"]) == MAX_CHANGE_BLOCKS + 1
    note = payload["blocks"][-1]["elements"][0]["text"]
    assert note == f"…and {200 - MAX_CHANGE_BLOCKS} more breaking changes not shown."


def test_long_text_is_truncated_within_limits():
    long_network = "n" * (FALLBACK_TEXT_LIMIT + 100)
    payload = format_slack_alert(event(many_changes(1, detail="x " * 5000), network=long_network))
    header = payload["blocks"][0]["text"]["text"]
    assert len(header) == HEADER_TEXT_LIMIT and header.endswith("…")
    assert len(payload["text"]) <= FALLBACK_TEXT_LIMIT and payload["text"].endswith("…")
    section = payload["blocks"][3]["text"]["text"]
    assert len(section) <= SECTION_TEXT_LIMIT and section.endswith("…")


def test_truncation_never_splits_an_html_entity():
    payload = format_slack_alert(event(many_changes(1, detail="<" * 5000)))
    section = payload["blocks"][3]["text"]["text"]
    assert len(section) <= SECTION_TEXT_LIMIT
    body = section.split("\n", 1)[1][:-1]
    assert body.replace("&lt;", "") == ""


def test_mentions_and_links_are_escaped():
    change = {"pallet": "P", "severity": "breaking", "detail": "ping <!channel> <@U123> & <https://evil|x>"}
    payload = format_slack_alert(event([change]))
    text = payload["blocks"][3]["text"]["text"]
    assert text == "*[change]* P\nping &lt;!channel&gt; &lt;@U123&gt; &amp; &lt;https://evil|x&gt;"
    assert "<" not in all_text(payload["blocks"][1:]) and "<" not in payload["text"]
    assert payload["unfurl_links"] is False and payload["unfurl_media"] is False


def test_secrets_are_redacted_everywhere():
    change = {
        "kind": "call_removed",
        "pallet": "P",
        "item": GHP,
        "severity": "breaking",
        "detail": f"key 0x{HEX_KEY} token {SLACK_TOKEN} hook {WEBHOOK_URL} API_KEY=hunter2",
    }
    payload = format_slack_alert(event([change], network=f"net {SLACK_TOKEN}"))
    rendered = all_text(payload)
    for secret in (GHP, HEX_KEY, SLACK_TOKEN, WEBHOOK_URL, "hunter2"):
        assert secret not in rendered
    assert WEBHOOK_PLACEHOLDER in rendered
    assert TOKEN_PLACEHOLDER in rendered
    assert "[REDACTED:api_token]" in rendered


def test_redaction_happens_before_truncation():
    detail = "y" * (SECTION_TEXT_LIMIT - 40) + " " + SLACK_TOKEN
    payload = format_slack_alert(event(many_changes(1, detail=detail)))
    section = payload["blocks"][3]["text"]["text"]
    assert len(section) <= SECTION_TEXT_LIMIT
    assert "xoxb" not in section and SLACK_TOKEN[:20] not in section


def test_scrub_text_and_escape_helpers():
    assert scrub_text(f"see {WEBHOOK_URL} now") == f"see {WEBHOOK_PLACEHOLDER} now"
    assert scrub_text(SLACK_TOKEN) == TOKEN_PLACEHOLDER
    assert scrub_text("plain text") == "plain text"
    assert escape_mrkdwn("a & <b>") == "a &amp; &lt;b&gt;"


def test_output_is_json_serializable_and_stable():
    first = json.dumps(format_slack_alert(event([STORAGE_CHANGED, CALL_REMOVED])), sort_keys=True)
    second = json.dumps(format_slack_alert(event([CALL_REMOVED, STORAGE_CHANGED])), sort_keys=True)
    assert first == second


@pytest.mark.parametrize("bad_event", [None, [], "event"])
def test_rejects_non_mapping_event(bad_event):
    with pytest.raises(TypeError):
        format_slack_alert(bad_event)


@pytest.mark.parametrize("bad_changes", ["abc", b"abc", {"a": 1}, 42])
def test_rejects_malformed_changes(bad_changes):
    with pytest.raises(TypeError):
        format_slack_alert({"changes": bad_changes})


def test_rejects_non_mapping_change():
    with pytest.raises(TypeError):
        format_slack_alert({"changes": ["call_removed"]})


@pytest.mark.parametrize("bad_max", [0, -1, True, 1.5, "3"])
def test_rejects_invalid_max_changes(bad_max):
    with pytest.raises(ValueError):
        format_slack_alert(event([CALL_REMOVED]), max_changes=bad_max)
