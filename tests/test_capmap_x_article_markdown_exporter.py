from datetime import datetime, timedelta, timezone

import pytest

from subnet_upgrade_radar.capability_map.x_article_markdown_exporter import (
    REDACTED,
    SnapshotError,
    render_capability_table,
    render_update_digest,
    sanitize_public_text,
)


def _snapshot(entries, **overrides):
    snapshot = {
        "snapshot_id": "cm-2026-12-18",
        "verified": True,
        "captured_at": "2026-12-18T12:00:00Z",
        "network": "finney",
        "entries": entries,
    }
    snapshot.update(overrides)
    return snapshot


def test_table_renders_sorted_rows_and_header():
    snapshot = _snapshot([
        {"netuid": 8, "capability": "commit-reveal", "status": "Partial", "note": "v2 pending"},
        {"netuid": 1, "capability": "weights-v2", "status": "supported"},
        {"netuid": 1, "capability": "axon-tls", "status": "unsupported", "note": ""},
    ])
    assert render_capability_table(snapshot) == (
        "## Capability Map: finney\n"
        "\n"
        "_Verified snapshot `cm-2026-12-18` captured 2026-12-18T12:00:00Z._\n"
        "\n"
        "| Subnet | Capability | Status | Notes |\n"
        "|---|---|---|---|\n"
        "| SN1 | axon-tls | unsupported | - |\n"
        "| SN1 | weights-v2 | supported | - |\n"
        "| SN8 | commit-reveal | partial | v2 pending |\n"
    )


def test_table_is_deterministic_regardless_of_entry_order():
    entries = [
        {"netuid": 3, "capability": "b", "status": "supported"},
        {"netuid": 2, "capability": "a", "status": "unknown"},
    ]
    assert render_capability_table(_snapshot(entries)) == render_capability_table(
        _snapshot(list(reversed(entries)))
    )


def test_table_omits_internal_fields_and_economics():
    snapshot = _snapshot([
        {
            "netuid": 5,
            "capability": "dendrite-streaming",
            "status": "supported",
            "note": "Verified by @opsbot, bounty $1,500 paid, 25 TAO reward; mail jane.doe@example.org",
            "owner": "Jane Doe",
            "payout_usd": 1500,
            "margin": "42%",
        }
    ])
    md = render_capability_table(snapshot)
    for leaked in ("Jane", "Doe", "opsbot", "1,500", "1500", "25 TAO", "42%", "example.org", "$"):
        assert leaked not in md
    assert f"Verified by {REDACTED}, bounty {REDACTED} paid, {REDACTED} reward; mail {REDACTED}" in md


def test_blocked_terms_redact_personal_names_case_insensitively():
    snapshot = _snapshot([
        {"netuid": 9, "capability": "x", "status": "partial", "note": "Tested by ALICE Smith and Bob"},
    ])
    md = render_capability_table(snapshot, blocked_terms=["alice smith", "Bob", " "])
    assert "Tested by [redacted] and [redacted]" in md
    assert "alice" not in md.lower() and "bob" not in md.lower()


def test_blocked_terms_respect_word_boundaries():
    assert sanitize_public_text("Bobcat support by Bob", ["Bob"]) == f"Bobcat support by {REDACTED}"


def test_sanitize_flattens_whitespace_and_keeps_plain_numbers():
    assert sanitize_public_text("spec 505\n  upgraded\tto 508") == "spec 505 upgraded to 508"


@pytest.mark.parametrize(
    "text",
    ["€20", "τ 3.5", "10k USD", "2 dollars", "1.25 alpha", "$5 USD", "£1m"],
)
def test_sanitize_redacts_amounts(text):
    assert sanitize_public_text(f"cost {text} total") == f"cost {REDACTED} total"


def test_markdown_cells_escape_pipes_and_html():
    snapshot = _snapshot([
        {"netuid": 2, "capability": "a|b", "status": "supported", "note": "<script> x\\y"},
    ])
    md = render_capability_table(snapshot)
    assert "| SN2 | a\\|b | supported | &lt;script&gt; x\\\\y |" in md
    assert "<script>" not in md


def test_empty_snapshot_table():
    md = render_capability_table(_snapshot([]))
    assert md.endswith("No capabilities recorded.\n")
    assert "| Subnet" not in md


def test_captured_at_is_normalised_to_utc():
    captured = datetime(2026, 12, 18, 14, 30, tzinfo=timezone(timedelta(hours=2)))
    md = render_capability_table(_snapshot([], captured_at=captured))
    assert "captured 2026-12-18T12:30:00Z" in md


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"verified": False}, "not verified"),
        ({"verified": "yes"}, "not verified"),
        ({"snapshot_id": ""}, "snapshot_id"),
        ({"captured_at": "2026-12-18T12:00:00"}, "timezone-aware"),
        ({"captured_at": "yesterday"}, "ISO-8601"),
        ({"captured_at": None}, "captured_at"),
        ({"entries": "nope"}, "entries"),
        ({"network": "  "}, "network"),
    ],
)
def test_invalid_snapshot_rejected(overrides, message):
    with pytest.raises(SnapshotError, match=message):
        render_capability_table({**_snapshot([]), **overrides})


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("row", "mapping"),
        ({"netuid": 0, "capability": "a", "status": "supported"}, "netuid"),
        ({"netuid": 129, "capability": "a", "status": "supported"}, "netuid"),
        ({"netuid": True, "capability": "a", "status": "supported"}, "netuid"),
        ({"netuid": 1, "capability": " ", "status": "supported"}, "capability"),
        ({"netuid": 1, "capability": "a", "status": "great"}, "status"),
        ({"netuid": 1, "capability": "a", "status": "supported", "note": 3}, "note"),
    ],
)
def test_invalid_entry_rejected(entry, message):
    with pytest.raises(SnapshotError, match=message):
        render_capability_table(_snapshot([entry]))


def test_duplicate_entry_rejected():
    entry = {"netuid": 4, "capability": "a", "status": "supported"}
    with pytest.raises(SnapshotError, match="duplicate"):
        render_capability_table(_snapshot([entry, dict(entry)]))


def test_non_mapping_snapshot_rejected():
    with pytest.raises(SnapshotError):
        render_capability_table([])


def test_digest_reports_changes():
    previous = _snapshot(
        [
            {"netuid": 1, "capability": "weights-v2", "status": "partial"},
            {"netuid": 2, "capability": "axon-tls", "status": "supported"},
            {"netuid": 3, "capability": "legacy-serve", "status": "supported"},
            {"netuid": 4, "capability": "probe", "status": "unknown"},
        ],
        snapshot_id="cm-1",
    )
    current = _snapshot(
        [
            {"netuid": 1, "capability": "weights-v2", "status": "supported"},
            {"netuid": 2, "capability": "axon-tls", "status": "unsupported"},
            {"netuid": 4, "capability": "probe", "status": "partial"},
            {"netuid": 7, "capability": "commit-reveal", "status": "partial", "note": "Bob $9"},
        ],
        snapshot_id="cm-2",
    )
    assert render_update_digest(current, previous, blocked_terms=["Bob"]) == (
        "# Capability Map update: finney\n"
        "\n"
        "_Verified snapshot `cm-2` captured 2026-12-18T12:00:00Z._\n"
        "\n"
        "## Summary\n"
        "\n"
        "- 4 capabilities tracked across 4 subnets\n"
        "- 1 supported, 2 partial, 1 unsupported, 0 unknown\n"
        "- 1 added, 1 removed, 3 status changes (1 upgrades, 1 regressions)\n"
        "\n"
        "## Status changes\n"
        "\n"
        "| Subnet | Capability | Before | After | Direction |\n"
        "|---|---|---|---|---|\n"
        "| SN1 | weights-v2 | partial | supported | upgrade |\n"
        "| SN2 | axon-tls | supported | unsupported | regression |\n"
        "| SN4 | probe | unknown | partial | changed |\n"
        "\n"
        "## Added\n"
        "\n"
        "| Subnet | Capability | Status |\n"
        "|---|---|---|\n"
        "| SN7 | commit-reveal | partial |\n"
        "\n"
        "## Removed\n"
        "\n"
        "| Subnet | Capability | Last status |\n"
        "|---|---|---|\n"
        "| SN3 | legacy-serve | supported |\n"
    )


def test_digest_without_changes():
    entries = [{"netuid": 1, "capability": "a", "status": "supported", "note": "same"}]
    md = render_update_digest(_snapshot(entries), _snapshot(entries, snapshot_id="old"))
    assert "- 0 added, 0 removed, 0 status changes (0 upgrades, 0 regressions)" in md
    assert md.endswith("No capability changes since the previous snapshot.\n")
    assert "## Status changes" not in md


def test_digest_without_previous_lists_everything_as_added():
    md = render_update_digest(_snapshot([
        {"netuid": 3, "capability": "a", "status": "unknown"},
        {"netuid": 3, "capability": "b", "status": "supported"},
    ]))
    assert "- 2 capabilities tracked across 1 subnets" in md
    assert "| SN3 | a | unknown |\n| SN3 | b | supported |" in md
    assert "## Removed" not in md


def test_digest_rejects_unverified_previous():
    with pytest.raises(SnapshotError, match="not verified"):
        render_update_digest(_snapshot([]), _snapshot([], verified=False))


def test_digest_header_text_is_sanitised():
    md = render_update_digest(_snapshot([], snapshot_id="run-by-carol", network="finney"),
                              blocked_terms=["carol"])
    assert "carol" not in md
    assert "`run-by-[redacted]`" in md
