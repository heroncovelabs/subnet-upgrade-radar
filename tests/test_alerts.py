import json
import socket

import pytest

from subnet_upgrade_radar import MetadataChange
from subnet_upgrade_radar.alerts import (
    MAX_LISTED_CHANGES,
    SCHEMA,
    build_upgrade_alert,
    deduplicate_alerts,
)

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
INFO_CHANGE = {"kind": "call_added", "pallet": "Balances", "item": "transfer_all", "severity": "info"}

EVENT = {
    "network": "finney",
    "from_spec_version": 505,
    "to_spec_version": 506,
    "changes": [STORAGE_CHANGED, CALL_REMOVED],
}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*args, **kwargs):
        raise AssertionError("alerts must not open network connections")

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)


def test_generic_alert_happy_path():
    alert = build_upgrade_alert(EVENT)
    assert alert["schema"] == SCHEMA
    assert alert["severity"] == "breaking"
    assert alert["title"] == "[BREAKING] finney runtime upgrade spec 505 -> 506"
    assert alert["summary"] == "2 metadata changes (2 breaking)."
    assert alert["network"] == "finney"
    assert (alert["from_spec_version"], alert["to_spec_version"]) == (505, 506)
    assert [change["kind"] for change in alert["changes"]] == ["storage_type_changed", "call_removed"]
    assert alert["changes"][1] == {
        "kind": "call_removed",
        "pallet": "SubtensorModule",
        "item": "sudo_set_subnet_emission_weights",
        "severity": "breaking",
        "detail": "Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
    }
    assert len(alert["digest"]) == 64
    assert json.loads(json.dumps(alert)) == alert


def test_output_is_deterministic_and_digest_ignores_change_order():
    reordered = dict(EVENT, changes=[CALL_REMOVED, STORAGE_CHANGED])
    first = build_upgrade_alert(EVENT)
    assert build_upgrade_alert(EVENT) == first
    assert build_upgrade_alert(reordered) == first


def test_digest_is_stable_across_channels():
    digest = build_upgrade_alert(EVENT)["digest"]
    slack = build_upgrade_alert(EVENT, channel="slack")
    discord = build_upgrade_alert(EVENT, channel="discord")
    assert slack["blocks"][-1]["elements"][0]["text"] == f"digest {digest}"
    assert discord["embeds"][0]["footer"]["text"] == f"digest {digest}"


def test_digest_changes_with_event_content():
    digests = {
        build_upgrade_alert(EVENT)["digest"],
        build_upgrade_alert(dict(EVENT, to_spec_version=507))["digest"],
        build_upgrade_alert(dict(EVENT, network="test"))["digest"],
        build_upgrade_alert(dict(EVENT, changes=[CALL_REMOVED]))["digest"],
    }
    assert len(digests) == 4


def test_metadata_change_and_equivalent_mapping_are_interchangeable():
    as_mapping = {
        "kind": CALL_REMOVED.kind,
        "pallet": CALL_REMOVED.pallet,
        "item": CALL_REMOVED.item,
        "severity": CALL_REMOVED.severity,
        "detail": CALL_REMOVED.detail,
    }
    assert build_upgrade_alert({"changes": [CALL_REMOVED]}) == build_upgrade_alert({"changes": [as_mapping]})


def test_duplicate_changes_are_collapsed():
    alert = build_upgrade_alert(dict(EVENT, changes=[CALL_REMOVED, CALL_REMOVED, STORAGE_CHANGED]))
    assert alert == build_upgrade_alert(EVENT)


def test_slack_payload():
    payload = build_upgrade_alert(EVENT, channel="slack")
    assert set(payload) == {"text", "blocks"}
    assert payload["text"] == (
        "[BREAKING] finney runtime upgrade spec 505 -&gt; 506: 2 metadata changes (2 breaking)."
    )
    header, section, context = payload["blocks"]
    assert header == {
        "type": "header",
        "text": {"type": "plain_text", "text": "[BREAKING] finney runtime upgrade spec 505 -> 506"},
    }
    assert section["text"]["type"] == "mrkdwn"
    assert section["text"]["text"].splitlines() == [
        "2 metadata changes (2 breaking).",
        "- breaking: Storage SubtensorModule.SubnetEmissionWeights changed from Vec&lt;u16&gt; to Vec&lt;u64&gt;.",
        "- breaking: Extrinsic SubtensorModule.sudo_set_subnet_emission_weights removed.",
    ]
    assert context["type"] == "context"


def test_slack_escapes_control_sequences():
    event = {"changes": [{"kind": "x", "pallet": "P", "severity": "info", "detail": "<!channel> & co"}]}
    section = build_upgrade_alert(event, channel="slack")["blocks"][1]
    assert "&lt;!channel&gt; &amp; co" in section["text"]["text"]
    assert "<!channel>" not in json.dumps(section)


def test_discord_payload():
    payload = build_upgrade_alert(EVENT, channel="discord")
    assert payload["content"] == "[BREAKING] finney runtime upgrade spec 505 -> 506"
    assert payload["allowed_mentions"] == {"parse": []}
    (embed,) = payload["embeds"]
    assert embed["title"] == payload["content"]
    assert embed["color"] == 0xE01E5A
    assert embed["description"].splitlines()[0] == "2 metadata changes (2 breaking)."


def test_info_only_event_uses_info_severity_and_color():
    event = {"to_spec_version": 507, "changes": [INFO_CHANGE]}
    alert = build_upgrade_alert(event)
    assert alert["severity"] == "info"
    assert alert["title"] == "[INFO] finney runtime upgrade spec ? -> 507"
    assert alert["summary"] == "1 metadata change (0 breaking)."
    assert build_upgrade_alert(event, channel="discord")["embeds"][0]["color"] == 0x2EB67D
    # Without a detail the line is built from kind, pallet and item.
    assert "- info: call_added Balances.transfer_all" in build_upgrade_alert(event, channel="discord")[
        "embeds"
    ][0]["description"]


def test_empty_event_defaults():
    alert = build_upgrade_alert({})
    assert alert["severity"] == "info"
    assert alert["network"] == "finney"
    assert alert["title"] == "[INFO] finney runtime upgrade"
    assert alert["summary"] == "No metadata changes detected."
    assert alert["changes"] == []
    assert build_upgrade_alert({"changes": None}) == alert


def test_invalid_fields_are_normalized():
    event = {
        "network": "  ",
        "from_spec_version": True,
        "to_spec_version": -1,
        "changes": [{"kind": 5, "pallet": " Balances ", "item": "", "severity": "WARNING"}],
    }
    alert = build_upgrade_alert(event)
    assert alert["network"] == "finney"
    assert alert["from_spec_version"] is None
    assert alert["to_spec_version"] is None
    assert alert["changes"] == [
        {"kind": "", "pallet": "Balances", "item": None, "severity": "info", "detail": ""}
    ]


def test_uppercase_breaking_severity_is_recognized():
    alert = build_upgrade_alert({"changes": [dict(STORAGE_CHANGED, severity="BREAKING")]})
    assert alert["severity"] == "breaking"


def test_long_change_lists_are_truncated():
    changes = [
        {"kind": "call_removed", "pallet": "P", "item": f"call_{index:02d}", "severity": "breaking"}
        for index in range(MAX_LISTED_CHANGES + 3)
    ]
    alert = build_upgrade_alert({"changes": changes})
    assert len(alert["changes"]) == MAX_LISTED_CHANGES + 3
    lines = build_upgrade_alert({"changes": changes}, channel="discord")["embeds"][0]["description"].splitlines()
    assert len(lines) == 1 + MAX_LISTED_CHANGES + 1
    assert lines[-1] == "... and 3 more"


def test_long_titles_are_truncated_for_chat_limits():
    event = {"network": "n" * 300}
    slack_header = build_upgrade_alert(event, channel="slack")["blocks"][0]["text"]["text"]
    discord_title = build_upgrade_alert(event, channel="discord")["embeds"][0]["title"]
    assert len(slack_header) == 150 and slack_header.endswith("...")
    assert len(discord_title) == 256 and discord_title.endswith("...")


def test_unknown_channel_rejected():
    with pytest.raises(ValueError, match="unsupported channel"):
        build_upgrade_alert(EVENT, channel="teams")


@pytest.mark.parametrize("event", [None, "finney", [CALL_REMOVED]])
def test_non_mapping_event_rejected(event):
    with pytest.raises(TypeError):
        build_upgrade_alert(event)


@pytest.mark.parametrize("changes", ["call_removed", {"kind": "x"}, 42])
def test_invalid_changes_container_rejected(changes):
    with pytest.raises(TypeError):
        build_upgrade_alert({"changes": changes})


def test_invalid_change_entry_rejected():
    with pytest.raises(TypeError):
        build_upgrade_alert({"changes": ["call_removed"]})


def test_deduplicate_alerts_drops_repeats_and_keeps_order():
    other = {"network": "test", "changes": [INFO_CHANGE]}
    reordered = dict(EVENT, changes=[CALL_REMOVED, STORAGE_CHANGED])
    alerts = deduplicate_alerts([EVENT, other, reordered, EVENT])
    assert [alert["network"] for alert in alerts] == ["finney", "test"]
    assert alerts[0] == build_upgrade_alert(EVENT)


def test_deduplicate_alerts_honours_seen_digests_without_mutating_them():
    seen = {build_upgrade_alert(EVENT)["digest"]}
    snapshot = set(seen)
    other = {"changes": [INFO_CHANGE]}
    alerts = deduplicate_alerts(iter([EVENT, other]), seen_digests=seen)
    assert alerts == [build_upgrade_alert(other)]
    assert seen == snapshot


def test_deduplicate_alerts_empty_input():
    assert deduplicate_alerts([]) == []
    assert deduplicate_alerts([], seen_digests=["abc"]) == []
