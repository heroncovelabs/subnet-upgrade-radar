import json

import pytest

from subnet_upgrade_radar.discord_bulletin_digest import MIN_LIMIT, format_bulletin

CHANNEL = {"opt_in": ["weekly", "advisory"]}
ZWSP = "\N{ZERO WIDTH SPACE}"


def contents(items, **kwargs):
    return [message["content"] for message in format_bulletin(CHANNEL, items, **kwargs)]


def bodies(messages):
    return [message.split("\n", 1)[1] for message in messages]


def test_weekly_happy_path():
    items = [
        {"title": "Docs updated"},
        {
            "title": "Call removed",
            "summary": "Update your scripts.",
            "severity": "HIGH",
            "netuid": 12,
            "url": "https://example.com/notes",
        },
    ]
    assert format_bulletin(CHANNEL, items, period="2026-12-14 to 2026-12-20") == [{
        "content": (
            "**Weekly subnet upgrade bulletin: 2026-12-14 to 2026-12-20**\n"
            "- [high] netuid 12: Call removed\n"
            "  Update your scripts.\n"
            "  <https://example.com/notes>\n"
            "- Docs updated"
        ),
        "allowed_mentions": {"parse": []},
        "flags": 4,
    }]


@pytest.mark.parametrize("channel", [{}, {"opt_in": []}, {"opt_in": ["advisory"]}])
def test_requires_opt_in(channel):
    assert format_bulletin(channel, [{"title": "x"}]) == []


def test_empty_weekly_and_advisory():
    assert contents([]) == ["**Weekly subnet upgrade bulletin**\nNo items to report."]
    assert contents([], kind="advisory") == []
    assert contents([{"title": "x"}], kind="advisory") == ["**Subnet upgrade advisory**\n- x"]


def test_order_is_deterministic_and_deduplicated():
    items = [
        {"title": "c", "severity": "low"},
        {"title": "b", "severity": "critical", "netuid": 2},
        {"title": "a", "severity": "critical", "netuid": 10},
    ]
    assert contents(items) == contents(items[::-1] + items)
    assert contents(items)[0].splitlines()[1:] == [
        "- [critical] netuid 2: b",
        "- [critical] netuid 10: a",
        "- [low] c",
    ]


@pytest.mark.parametrize("limit", [MIN_LIMIT, 500, 2000])
def test_chunks_break_between_items_and_lose_nothing(limit):
    items = [{"title": f"item {i:03d}", "summary": "s" * 60} for i in range(80)]
    messages = contents(items, limit=limit)
    assert len(messages) > 1
    assert all(len(message) <= limit for message in messages)
    for number, message in enumerate(messages, start=1):
        assert message.startswith(f"**Weekly subnet upgrade bulletin** (part {number}/{len(messages)})\n- item ")
        assert message.endswith("s" * 60)
    assert "\n".join(bodies(messages)) == "\n".join(f"- item {i:03d}\n  {'s' * 60}" for i in range(80))


def test_oversized_item_splits_between_words():
    words = [f"word{i}" for i in range(900)]
    messages = contents([{"title": "Long", "summary": " ".join(words)}])
    assert len(messages) > 1
    assert all(len(message) <= 2000 for message in messages)
    assert " ".join(bodies(messages)).split() == ["-", "Long", *words]
    assert all(body.strip() for body in bodies(messages))


def test_oversized_token_is_hard_split_without_loss():
    messages = contents([{"title": "z" * 5000}])
    assert all(len(message) <= 2000 for message in messages)
    assert "".join(bodies(messages)).count("z") == 5000


def test_long_period_is_bounded():
    messages = contents([{"title": "t" * 500}], period="p" * 500, limit=MIN_LIMIT)
    assert all(len(message) <= MIN_LIMIT for message in messages)


def test_hype_is_removed_without_rewording():
    item = {"title": "\U0001f680 Huge upgrade!!! \U0001f525", "summary": "Act now.! Check a != b ✨"}
    assert contents([item])[0].splitlines()[1:] == ["- Huge upgrade.", "  Act now. Check a != b"]


def test_secrets_mentions_and_fences_are_neutralized():
    token = "ghp_" + "A1b2C3d4" * 5
    item = {"title": "@everyone", "summary": f"```\nkey {token}", "url": f"https://example.com/{token}"}
    rendered = json.dumps(format_bulletin(CHANNEL, [item]), ensure_ascii=False)
    assert token not in rendered
    assert f"@{ZWSP}everyone" in rendered
    assert "```" not in rendered


@pytest.mark.parametrize("item", [
    "text",
    {},
    {"title": "  "},
    {"title": "\U0001f680"},
    {"title": 3},
    {"title": "x", "summary": 3},
    {"title": "x", "severity": "urgent"},
    {"title": "x", "netuid": True},
    {"title": "x", "netuid": 70000},
    {"title": "x", "url": "javascript:alert(1)"},
    {"title": "x", "url": "https://a b"},
])
def test_rejects_malformed_items_even_without_opt_in(item):
    with pytest.raises(ValueError):
        format_bulletin({}, [item])


@pytest.mark.parametrize("channel,kwargs", [
    (None, {}),
    ({"opt_in": "weekly"}, {}),
    (CHANNEL, {"kind": "promo"}),
    (CHANNEL, {"limit": 2001}),
    (CHANNEL, {"limit": MIN_LIMIT - 1}),
    (CHANNEL, {"limit": True}),
    (CHANNEL, {"period": 7}),
])
def test_rejects_invalid_arguments(channel, kwargs):
    with pytest.raises(ValueError):
        format_bulletin(channel, [], **kwargs)
