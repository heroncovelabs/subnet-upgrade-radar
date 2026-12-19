import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import pytest

from subnet_upgrade_radar.capability_map.weekly_delta_bulletin import (
    SIGNATURE,
    ClosedGap,
    NewlyVerified,
    StaleEntry,
    TierUpgrade,
    WeeklyDelta,
    diff_capability_snapshots,
    render_weekly_bulletin_atom,
    render_weekly_bulletin_md,
)

ATOM = "{http://www.w3.org/2005/Atom}"
PREV_AT = datetime(2026, 12, 12, tzinfo=timezone.utc)
CURR_AT = datetime(2026, 12, 19, tzinfo=timezone.utc)


def snapshot(week, captured_at, entries):
    return {"week": week, "captured_at": captured_at, "entries": entries}


def prev_snapshot():
    return snapshot(
        "2026-W50",
        PREV_AT,
        [
            {"netuid": 76, "name": "Ormas", "evidence_tier": "reported", "gaps": ["no-public-sla"]},
            {
                "netuid": 18,
                "name": "Cortex",
                "verified": True,
                "evidence_tier": "reported",
                "gaps": ["no-fallback", "undisclosed-dependency"],
                "verified_at": "2026-12-01T00:00:00Z",
            },
            {
                "netuid": 28,
                "name": "SayGM",
                "verified": True,
                "evidence_tier": "documented",
                "verified_at": "2026-08-01T00:00:00Z",
            },
        ],
    )


def curr_snapshot():
    return snapshot(
        "2026-W51",
        "2026-12-19T00:00:00Z",
        [
            {
                "netuid": 76,
                "name": "Ormas",
                "verified": True,
                "evidence_tier": "observed",
                "verified_at": "2026-12-18T00:00:00Z",
            },
            {
                "netuid": 18,
                "name": "Cortex",
                "verified": True,
                "evidence_tier": "documented",
                "gaps": ["undisclosed-dependency"],
                "verified_at": "2026-12-01T00:00:00Z",
            },
            {
                "netuid": 28,
                "name": "SayGM",
                "verified": True,
                "evidence_tier": "documented",
                "verified_at": "2026-08-01T00:00:00Z",
            },
            {"netuid": 114, "name": "Bitts", "verified": True, "evidence_tier": "documented"},
        ],
    )


def test_diff_reports_every_change_kind_sorted_by_netuid():
    diff = diff_capability_snapshots(prev_snapshot(), curr_snapshot())
    assert diff == WeeklyDelta(
        prev_week="2026-W50",
        curr_week="2026-W51",
        prev_captured_at=PREV_AT,
        curr_captured_at=CURR_AT,
        newly_verified=(
            NewlyVerified(76, "Ormas", "observed"),
            NewlyVerified(114, "Bitts", "documented"),
        ),
        tier_upgrades=(
            TierUpgrade(18, "Cortex", "reported", "documented"),
            TierUpgrade(76, "Ormas", "reported", "observed"),
        ),
        closed_gaps=(
            ClosedGap(18, "Cortex", "no-fallback"),
            ClosedGap(76, "Ormas", "no-public-sla"),
        ),
        stale=(StaleEntry(28, "SayGM", datetime(2026, 8, 1, tzinfo=timezone.utc), 140),),
    )
    assert not diff.is_empty


def test_identical_snapshots_produce_empty_diff():
    entries = [{"netuid": 1, "name": "Apex", "verified": True, "evidence_tier": "observed", "gaps": ["x"]}]
    diff = diff_capability_snapshots(
        snapshot("2026-W50", PREV_AT, entries), snapshot("2026-W51", CURR_AT, entries)
    )
    assert diff.is_empty


def test_tier_downgrade_and_new_gap_are_not_reported():
    prev = snapshot("w1", PREV_AT, [{"netuid": 5, "evidence_tier": "observed"}])
    curr = snapshot("w2", CURR_AT, [{"netuid": 5, "evidence_tier": "reported", "gaps": ["new-gap"]}])
    assert diff_capability_snapshots(prev, curr).is_empty


def test_removed_entry_closes_no_gaps_and_new_unverified_entry_is_ignored():
    prev = snapshot("w1", PREV_AT, [{"netuid": 5, "gaps": ["a"]}])
    curr = snapshot("w2", CURR_AT, [{"netuid": 6, "evidence_tier": "observed", "gaps": []}])
    assert diff_capability_snapshots(prev, curr).is_empty


def test_unverified_entry_with_old_timestamp_is_not_stale():
    old = "2020-01-01T00:00:00Z"
    prev = snapshot("w1", PREV_AT, [{"netuid": 5, "verified_at": old}])
    curr = snapshot("w2", CURR_AT, [{"netuid": 5, "verified_at": old}])
    assert diff_capability_snapshots(prev, curr).stale == ()


def test_stale_threshold_is_exclusive_and_configurable():
    entries = [{"netuid": 5, "verified": True, "verified_at": "2026-12-09T00:00:00Z"}]
    prev = snapshot("w1", PREV_AT, entries)
    curr = snapshot("w2", CURR_AT, entries)
    assert diff_capability_snapshots(prev, curr, stale_after_days=10).stale == ()
    stale = diff_capability_snapshots(prev, curr, stale_after_days=9).stale
    assert [(s.netuid, s.age_days) for s in stale] == [(5, 10)]


def test_naive_and_offset_timestamps_are_treated_as_utc():
    prev = snapshot("w1", datetime(2026, 12, 12), [])
    curr = snapshot("w2", "2026-12-19T01:00:00+01:00", [])
    diff = diff_capability_snapshots(prev, curr)
    assert diff.prev_captured_at == PREV_AT
    assert diff.curr_captured_at == CURR_AT


@pytest.mark.parametrize(
    "entries",
    [
        [{"netuid": -1}],
        [{"netuid": 65536}],
        [{"netuid": True}],
        [{"netuid": "1"}],
        [{"netuid": 1, "evidence_tier": "rumoured"}],
        [{"netuid": 1, "verified": "yes"}],
        [{"netuid": 1, "gaps": "no-sla"}],
        [{"netuid": 1, "gaps": [" "]}],
        [{"netuid": 1, "name": ""}],
        [{"netuid": 1, "verified_at": "not a date"}],
        [{"netuid": 1}, {"netuid": 1}],
        ["not a mapping"],
    ],
)
def test_malformed_entries_raise_value_error(entries):
    with pytest.raises(ValueError):
        diff_capability_snapshots(snapshot("w1", PREV_AT, []), snapshot("w2", CURR_AT, entries))


@pytest.mark.parametrize(
    "curr",
    [
        None,
        {"captured_at": CURR_AT, "entries": []},
        {"week": "w2", "entries": []},
        {"week": "w2", "captured_at": CURR_AT, "entries": "nope"},
        {"week": "w2", "captured_at": PREV_AT, "entries": []},
    ],
)
def test_malformed_snapshots_raise_value_error(curr):
    with pytest.raises(ValueError):
        diff_capability_snapshots(snapshot("w1", PREV_AT, []), curr)


@pytest.mark.parametrize("days", [-1, True, 1.5])
def test_invalid_stale_threshold_raises(days):
    with pytest.raises(ValueError):
        diff_capability_snapshots(prev_snapshot(), curr_snapshot(), stale_after_days=days)


def test_markdown_bulletin_golden():
    md = render_weekly_bulletin_md(diff_capability_snapshots(prev_snapshot(), curr_snapshot()))
    assert md == (
        "# Capability Map weekly bulletin: 2026-W51\n"
        "\n"
        "Changes since 2026-W50 (2026-12-12T00:00:00Z to 2026-12-19T00:00:00Z).\n"
        "\n"
        "## Newly verified subnets (2)\n"
        "\n"
        "- SN76 Ormas: verified with observed evidence\n"
        "- SN114 Bitts: verified with documented evidence\n"
        "\n"
        "## Upgraded evidence tiers (2)\n"
        "\n"
        "- SN18 Cortex: reported to documented\n"
        "- SN76 Ormas: reported to observed\n"
        "\n"
        "## Closed structural gaps (2)\n"
        "\n"
        "- SN18 Cortex: no-fallback\n"
        "- SN76 Ormas: no-public-sla\n"
        "\n"
        "## Stale entries (1)\n"
        "\n"
        "- SN28 SayGM: last verified 2026-08-01T00:00:00Z (140 days ago)\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_markdown_bulletin_for_empty_diff_lists_no_changes_and_is_signed():
    md = render_weekly_bulletin_md(
        diff_capability_snapshots(snapshot("w1", PREV_AT, []), snapshot("w2", CURR_AT, []))
    )
    assert md.count("No changes this week.") == 4
    assert md.endswith(f"-- {SIGNATURE}\n")


def test_markdown_is_public_safe_and_escaped():
    prev = snapshot("w1", PREV_AT, [{"netuid": 9, "gaps": ["ask ops@example.com about $5,000 payout"]}])
    curr = snapshot(
        "w2",
        CURR_AT,
        [
            {
                "netuid": 9,
                "name": "<b>Sub*net</b> @owner",
                "owner_email": "owner@example.com",
                "payout": "hunter2",
            }
        ],
    )
    md = render_weekly_bulletin_md(diff_capability_snapshots(prev, curr))
    assert "example.com" not in md
    assert "5,000" not in md
    assert "@owner" not in md
    assert "hunter2" not in md
    assert "<b>" not in md
    assert "\\<b\\>Sub\\*net\\</b\\> \\[redacted\\]" in md


def test_atom_feed_is_well_formed_signed_and_has_one_entry_per_change():
    diff = diff_capability_snapshots(prev_snapshot(), curr_snapshot())
    xml = render_weekly_bulletin_atom(diff, link="https://example.org/capability-map")
    root = ET.fromstring(xml)
    assert root.tag == f"{ATOM}feed"
    assert root.findtext(f"{ATOM}author/{ATOM}name") == "The Ormas team"
    assert root.findtext(f"{ATOM}updated") == "2026-12-19T00:00:00Z"
    assert root.find(f"{ATOM}link").get("href") == "https://example.org/capability-map"
    entries = root.findall(f"{ATOM}entry")
    assert [e.find(f"{ATOM}category").get("term") for e in entries] == [
        "newly_verified",
        "newly_verified",
        "tier_upgrade",
        "tier_upgrade",
        "gap_closed",
        "gap_closed",
        "stale",
    ]
    assert entries[0].findtext(f"{ATOM}title") == (
        "[Newly verified subnets] SN76 Ormas: verified with observed evidence"
    )
    ids = [e.findtext(f"{ATOM}id") for e in entries]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("urn:subnet-upgrade-radar:capability-map:weekly:") for i in ids)


def test_atom_escapes_and_redacts_text():
    curr = snapshot("w2 & <co>", CURR_AT, [{"netuid": 3, "name": "A&B <x> me@example.com", "verified": True}])
    xml = render_weekly_bulletin_atom(diff_capability_snapshots(snapshot("w1", PREV_AT, []), curr))
    root = ET.fromstring(xml)
    assert root.findtext(f"{ATOM}title") == "Capability Map weekly bulletin: w2 & <co>"
    title = root.find(f"{ATOM}entry").findtext(f"{ATOM}title")
    assert title == "[Newly verified subnets] SN3 A&B <x> [redacted]: verified with unverified evidence"
    assert "example.com" not in xml


def test_atom_feed_without_changes_has_no_entries():
    xml = render_weekly_bulletin_atom(
        diff_capability_snapshots(snapshot("w1", PREV_AT, []), snapshot("w2", CURR_AT, []))
    )
    root = ET.fromstring(xml)
    assert root.findall(f"{ATOM}entry") == []
    assert root.find(f"{ATOM}link") is None


def test_renders_are_deterministic_and_independent_of_entry_order():
    curr = curr_snapshot()
    reversed_curr = dict(curr, entries=list(reversed(curr["entries"])))
    first = diff_capability_snapshots(prev_snapshot(), curr)
    second = diff_capability_snapshots(prev_snapshot(), reversed_curr)
    assert first == second
    assert render_weekly_bulletin_md(first) == render_weekly_bulletin_md(second)
    assert render_weekly_bulletin_atom(first) == render_weekly_bulletin_atom(second)
