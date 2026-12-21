import pytest

from subnet_upgrade_radar.validator_commit_reveal_watch import (
    SIGNATURE,
    ConsensusRestoration,
    PendingRewardCommit,
    RateLimitCooldown,
    RejectedReveal,
    WatchConfig,
    WeightEvent,
    render_watch_summary,
    watch_commit_reveal,
)

# netuid 0 with tempo 9: epoch e covers blocks 10e - 1 .. 10e + 8.
CONFIG = WatchConfig(netuid=0, tempo=9, reveal_period_epochs=1, weights_rate_limit=3)


def commit(block, commit_hash="c", hotkey="hk-public-repo"):
    return WeightEvent(hotkey, block, "commit", commit_hash)


def reveal(block, commit_hash="c", hotkey="hk-public-repo"):
    return WeightEvent(hotkey, block, "reveal", commit_hash)


def cycles(*epochs, hotkey="hk-public-repo"):
    """Commit in epoch ``e - 1`` and reveal on the first block of epoch ``e``."""
    events = []
    for epoch in epochs:
        events.append(commit(10 * (epoch - 1), f"c{epoch}", hotkey))
        events.append(reveal(10 * epoch, f"c{epoch}", hotkey))
    return events


def test_pending_reward_commit_window_statuses():
    events = [commit(5, "a"), commit(25, "b"), commit(35, "d"), reveal(38, "d")]
    report = watch_commit_reveal(events, 38, CONFIG)
    assert report.current_epoch == 3
    assert report.pending_commits == (
        PendingRewardCommit("hk-public-repo", "a", 5, 9, 18, "expired"),
        PendingRewardCommit("hk-public-repo", "b", 25, 29, 38, "revealable"),
        PendingRewardCommit("hk-public-repo", "d", 35, 39, 48, "pending"),
    )
    assert report.rejected_reveals == (RejectedReveal("hk-public-repo", 38, "d", "too_early"),)


def test_commit_becomes_revealable_then_revealed():
    pending = watch_commit_reveal([commit(5)], 9, CONFIG).pending_commits[0]
    assert (pending.status, pending.reveal_block) == ("revealable", None)
    revealed = watch_commit_reveal([commit(5), reveal(18)], 30, CONFIG).pending_commits[0]
    assert (revealed.status, revealed.reveal_block) == ("revealed", 18)


def test_reveal_period_epochs_shifts_window():
    config = WatchConfig(netuid=0, tempo=9, reveal_period_epochs=3, weights_rate_limit=3)
    window = watch_commit_reveal([commit(5)], 5, config).pending_commits[0]
    assert (window.reveal_start_block, window.reveal_end_block) == (29, 38)


def test_rejected_reveals_unknown_expired_and_replayed():
    events = [reveal(3, "ghost"), commit(5, "a"), reveal(19, "a"), commit(20, "b"), reveal(29, "b"), reveal(30, "b")]
    report = watch_commit_reveal(events, 30, CONFIG)
    assert report.rejected_reveals == (
        RejectedReveal("hk-public-repo", 3, "ghost", "unknown_commit"),
        RejectedReveal("hk-public-repo", 19, "a", "expired"),
        RejectedReveal("hk-public-repo", 30, "b", "unknown_commit"),
    )


def test_rate_limit_cooldown_rejects_fast_commits():
    events = [commit(10, "a"), commit(11, "b"), commit(12, "c"), commit(13, "d")]
    report = watch_commit_reveal(events, 14, CONFIG)
    assert [c.commit_hash for c in report.pending_commits] == ["a", "d"]
    assert report.cooldowns == (RateLimitCooldown("hk-public-repo", 13, 16, 2, 2),)


def test_rate_limited_commit_can_be_retried_with_same_hash():
    report = watch_commit_reveal([commit(10, "a"), commit(11, "b"), commit(13, "b")], 20, CONFIG)
    assert [c.commit_block for c in report.pending_commits] == [10, 13]
    assert report.cooldowns[0].blocks_remaining == 0
    assert report.cooldowns[0].rate_limited_commits == 1


def test_zero_rate_limit_never_cools_down():
    config = WatchConfig(netuid=0, tempo=9, weights_rate_limit=0)
    report = watch_commit_reveal([commit(10, "a"), commit(10, "b")], 10, config)
    assert len(report.pending_commits) == 2
    assert report.cooldowns == (RateLimitCooldown("hk-public-repo", 10, 10, 0, 0),)


def test_events_sorted_by_block_with_stable_ties():
    shuffled = [reveal(10, "c1"), commit(0, "c1")]
    report = watch_commit_reveal(shuffled, 10, CONFIG)
    assert report.pending_commits[0].status == "revealed"
    tie = watch_commit_reveal([reveal(5, "x"), commit(5, "x")], 5, CONFIG)
    assert tie.rejected_reveals[0].reason == "unknown_commit"


def test_consensus_healthy_without_outage():
    report = watch_commit_reveal(cycles(1, 2, 3), 35, CONFIG)
    assert report.restorations == (ConsensusRestoration("hk-public-repo", "healthy", 30, 0, 3, None),)


def test_consensus_outage_when_reveals_stop():
    events = cycles(1, 2)
    assert watch_commit_reveal(events, 45, CONFIG).restorations[0].state == "healthy"
    assert watch_commit_reveal(events, 50, CONFIG).restorations == (
        ConsensusRestoration("hk-public-repo", "outage", 20, 1, 0, None),
    )


def test_consensus_restoring_then_restored_after_outage():
    restoring = watch_commit_reveal(cycles(1, 2, 6), 65, CONFIG)
    assert restoring.restorations == (ConsensusRestoration("hk-public-repo", "restoring", 60, 1, 1, None),)
    restored = watch_commit_reveal(cycles(1, 2, 6, 7), 75, CONFIG)
    assert restored.restorations == (ConsensusRestoration("hk-public-repo", "restored", 70, 1, 2, 70),)


def test_short_gap_is_not_an_outage():
    report = watch_commit_reveal(cycles(1, 3), 35, CONFIG)
    assert report.restorations[0].state == "healthy"


def test_never_revealed_and_hotkeys_sorted():
    events = [commit(5, "a", "hk-b"), *cycles(1, hotkey="hk-a")]
    report = watch_commit_reveal(events, 12, CONFIG)
    assert [r.hotkey for r in report.restorations] == ["hk-a", "hk-b"]
    assert report.restorations[1] == ConsensusRestoration("hk-b", "never_revealed", None, 0, 0, None)
    assert [c.hotkey for c in report.cooldowns] == ["hk-a", "hk-b"]


def test_empty_events_produce_empty_report():
    report = watch_commit_reveal([], 0, CONFIG)
    assert report.pending_commits == report.cooldowns == report.rejected_reveals == report.restorations == ()


def test_report_is_deterministic():
    events = cycles(1, 2, 6, 7)
    assert watch_commit_reveal(events, 75, CONFIG) == watch_commit_reveal(list(events), 75, CONFIG)


def test_render_summary_signed_and_free_of_names():
    report = watch_commit_reveal([*cycles(1, 2, 6), commit(65, "z")], 66, CONFIG)
    text = render_watch_summary(report)
    assert text.splitlines()[0] == "Commit-reveal watch at block 66 (epoch 6)"
    assert "1 pending, 0 revealable, 0 expired, 3 revealed" in text
    assert "Hotkeys in rate-limit cooldown: 1" in text
    assert "- hk-public-repo: restoring" in text
    assert text.endswith(f"-- {SIGNATURE}")
    assert SIGNATURE == "The Ormas team"


def test_render_summary_rejects_non_report():
    with pytest.raises(TypeError):
        render_watch_summary({"current_block": 1})


def test_duplicate_accepted_commit_hash_rejected():
    with pytest.raises(ValueError, match="twice"):
        watch_commit_reveal([commit(0, "a"), commit(10, "a")], 10, CONFIG)


@pytest.mark.parametrize(
    "event, error",
    [
        (WeightEvent("hk", 11, "commit", "a"), ValueError),
        (WeightEvent("hk", -1, "commit", "a"), ValueError),
        (WeightEvent("hk", True, "commit", "a"), TypeError),
        (WeightEvent("hk", 1.0, "commit", "a"), TypeError),
        (WeightEvent("", 1, "commit", "a"), ValueError),
        (WeightEvent(None, 1, "commit", "a"), TypeError),
        (WeightEvent("hk", 1, "set", "a"), ValueError),
        (WeightEvent("hk", 1, "reveal", "  "), ValueError),
        ({"hotkey": "hk"}, TypeError),
    ],
)
def test_invalid_events_rejected(event, error):
    with pytest.raises(error):
        watch_commit_reveal([event], 10, CONFIG)


def test_events_must_be_iterable_of_events():
    with pytest.raises(TypeError):
        watch_commit_reveal("commit", 10, CONFIG)
    with pytest.raises(TypeError):
        watch_commit_reveal(None, 10, CONFIG)


@pytest.mark.parametrize(
    "config, error",
    [
        (WatchConfig(netuid=-1), ValueError),
        (WatchConfig(netuid=2**16), ValueError),
        (WatchConfig(netuid=0, tempo=0), ValueError),
        (WatchConfig(netuid=0, reveal_period_epochs=0), ValueError),
        (WatchConfig(netuid=0, weights_rate_limit=-1), ValueError),
        (WatchConfig(netuid=0, outage_epochs=0), ValueError),
        (WatchConfig(netuid=0, restore_epochs=0), ValueError),
        (WatchConfig(netuid="1"), TypeError),
        ({"netuid": 0}, TypeError),
    ],
)
def test_invalid_config_rejected(config, error):
    with pytest.raises(error):
        watch_commit_reveal([], 10, config)


@pytest.mark.parametrize("block, error", [(-1, ValueError), (False, TypeError), ("10", TypeError)])
def test_invalid_current_block_rejected(block, error):
    with pytest.raises(error):
        watch_commit_reveal([], block, CONFIG)
