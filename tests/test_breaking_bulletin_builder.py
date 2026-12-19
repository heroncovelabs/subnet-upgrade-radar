import pytest

from subnet_upgrade_radar.breaking_bulletin_builder import (
    DEFAULT_NETWORK,
    DISCORD_CONTENT_LIMIT,
    BreakingBulletin,
    BulletinError,
    Migration,
    SourceLink,
    build_bulletin,
    is_official_url,
    render_bulletin,
    render_discord,
    render_html,
    render_markdown,
)

ZWSP = "\N{ZERO WIDTH SPACE}"


def _spec(**overrides):
    spec = {
        "title": "set_weights now requires commit-reveal",
        "summary": "Finney spec 508 enforces commit-reveal for weight setting.",
        "affected_versions": ["bittensor>=8.0.0,<9.2.0", "bittensor 9.2.0rc1"],
        "affected_symbols": ["Subtensor.set_weights", "subtensor.set_weights"],
        "migrations": [
            {
                "symbol": "Subtensor.set_weights",
                "note": "Commit first, reveal after the interval.",
                "before": """
                    subtensor.set_weights(wallet, netuid, uids, weights)
                """,
                "after": """
                    subtensor.commit_weights(wallet, netuid, salt, uids, weights)
                    subtensor.reveal_weights(wallet, netuid, uids, weights, salt)
                """,
            }
        ],
        "sources": [
            {"title": "Commit-reveal docs", "url": "https://docs.learnbittensor.org/concepts/commit-reveal"},
            "https://github.com/opentensor/bittensor/releases/tag/v9.2.0",
        ],
    }
    spec.update(overrides)
    return spec


# --- build_bulletin ---------------------------------------------------------


def test_build_bulletin_normalizes_spec():
    bulletin = build_bulletin(_spec())
    assert bulletin == BreakingBulletin(
        title="set_weights now requires commit-reveal",
        network="finney",
        summary="Finney spec 508 enforces commit-reveal for weight setting.",
        affected_versions=("bittensor>=8.0.0,<9.2.0", "bittensor 9.2.0rc1"),
        affected_symbols=("Subtensor.set_weights", "subtensor.set_weights"),
        migrations=(
            Migration(
                symbol="Subtensor.set_weights",
                before="subtensor.set_weights(wallet, netuid, uids, weights)",
                after=(
                    "subtensor.commit_weights(wallet, netuid, salt, uids, weights)\n"
                    "subtensor.reveal_weights(wallet, netuid, uids, weights, salt)"
                ),
                note="Commit first, reveal after the interval.",
            ),
        ),
        sources=(
            SourceLink("Commit-reveal docs", "https://docs.learnbittensor.org/concepts/commit-reveal"),
            SourceLink(
                "https://github.com/opentensor/bittensor/releases/tag/v9.2.0",
                "https://github.com/opentensor/bittensor/releases/tag/v9.2.0",
            ),
        ),
    )


def test_build_bulletin_dedupes_and_collapses_whitespace():
    bulletin = build_bulletin(
        _spec(
            title="  multi\n line   title ",
            network=" Finney ",
            affected_versions=["9.1.0", " 9.1.0 ", "9.0.0"],
            affected_symbols=["A", "A", "B"],
            sources=["https://docs.bittensor.com/a", {"url": "https://docs.bittensor.com/a", "title": "dup"}],
        )
    )
    assert bulletin.title == "multi line title"
    assert bulletin.network == "finney"
    assert bulletin.affected_versions == ("9.1.0", "9.0.0")
    assert bulletin.affected_symbols == ("A", "B")
    assert bulletin.sources == (SourceLink("https://docs.bittensor.com/a", "https://docs.bittensor.com/a"),)


def test_build_bulletin_defaults_and_optional_sections():
    bulletin = build_bulletin(
        {"title": "t", "affected_versions": ["9.0.0"], "affected_symbols": ["X"], "network": None}
    )
    assert bulletin.network == DEFAULT_NETWORK
    assert bulletin.summary == ""
    assert bulletin.migrations == ()
    assert bulletin.sources == ()


def test_build_bulletin_dedupes_identical_migrations():
    migration = {"before": "a()", "after": "b()"}
    bulletin = build_bulletin(_spec(migrations=[migration, dict(migration)]))
    assert bulletin.migrations == (Migration(symbol="", before="a()", after="b()"),)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"title": ""}, "title"),
        ({"title": "   "}, "title"),
        ({"title": 5}, "title"),
        ({"affected_versions": []}, "affected_versions"),
        ({"affected_versions": None}, "affected_versions"),
        ({"affected_versions": "9.0.0"}, "affected_versions"),
        ({"affected_versions": [""]}, r"affected_versions\[0\]"),
        ({"affected_symbols": []}, "affected_symbols"),
        ({"affected_symbols": ["ok", 3]}, r"affected_symbols\[1\]"),
        ({"migrations": [{"before": "a()"}]}, r"migrations\[0\]\.after"),
        ({"migrations": [{"before": "  ", "after": "b()"}]}, r"migrations\[0\]\.before"),
        ({"migrations": ["a() -> b()"]}, r"migrations\[0\]"),
        ({"migrations": {"before": "a", "after": "b"}}, "migrations"),
        ({"sources": [42]}, r"sources\[0\]"),
        ({"sources": [{"title": "no url"}]}, r"sources\[0\]\.url"),
        ({"sources": ["http://docs.bittensor.com/x"]}, "official"),
        ({"sources": ["https://evil.example.com/bittensor"]}, "official"),
    ],
)
def test_build_bulletin_rejects_invalid_specs(overrides, message):
    with pytest.raises(BulletinError, match=message):
        build_bulletin(_spec(**overrides))


def test_build_bulletin_rejects_non_mapping():
    with pytest.raises(BulletinError, match="spec"):
        build_bulletin(["title"])


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://docs.learnbittensor.org/subnets", True),
        ("https://docs.bittensor.com/", True),
        ("https://github.com/opentensor/subtensor/pull/1", True),
        ("https://GitHub.com/Latent-To/bittensor", True),
        ("https://pypi.org/project/bittensor/9.2.0/", True),
        ("https://pypi.org/project/bittensor", True),
        ("https://pypi.org/project/bittensor-cli-fake/", False),
        ("https://github.com/someone/bittensor", False),
        ("https://github.com", False),
        ("http://docs.bittensor.com/", False),
        ("https://user:pw@docs.bittensor.com/", False),
        ("https://docs.bittensor.com.evil.example/", False),
        ("https://docs.bittensor.com/a b", False),
        ("https://[::1/", False),
        (None, False),
    ],
)
def test_is_official_url(url, expected):
    assert is_official_url(url) is expected


# --- Markdown ---------------------------------------------------------------


def test_render_markdown_full_document():
    assert render_markdown(_spec()) == (
        "# ⚠️ Breaking change on finney: set\\_weights now requires commit-reveal\n"
        "\n"
        "Finney spec 508 enforces commit-reveal for weight setting.\n"
        "\n"
        "## Affected SDK versions\n"
        "\n"
        "- `bittensor>=8.0.0,<9.2.0`\n"
        "- `bittensor 9.2.0rc1`\n"
        "\n"
        "## Affected symbols\n"
        "\n"
        "- `Subtensor.set_weights`\n"
        "- `subtensor.set_weights`\n"
        "\n"
        "## Migration\n"
        "\n"
        "### `Subtensor.set_weights`\n"
        "\n"
        "Commit first, reveal after the interval.\n"
        "\n"
        "**Before**\n"
        "\n"
        "```python\n"
        "subtensor.set_weights(wallet, netuid, uids, weights)\n"
        "```\n"
        "\n"
        "**After**\n"
        "\n"
        "```python\n"
        "subtensor.commit_weights(wallet, netuid, salt, uids, weights)\n"
        "subtensor.reveal_weights(wallet, netuid, uids, weights, salt)\n"
        "```\n"
        "\n"
        "## Official sources\n"
        "\n"
        "- [Commit-reveal docs](https://docs.learnbittensor.org/concepts/commit-reveal)\n"
        "- [https://github.com/opentensor/bittensor/releases/tag/v9.2.0]"
        "(https://github.com/opentensor/bittensor/releases/tag/v9.2.0)\n"
    )


def test_render_markdown_omits_empty_optional_sections():
    text = render_markdown({"title": "t", "affected_versions": ["9.0.0"], "affected_symbols": ["X"]})
    assert "## Migration" not in text
    assert "## Official sources" not in text
    assert text.endswith("- `X`\n")


def test_render_markdown_lengthens_fences_and_numbers_unnamed_examples():
    text = render_markdown(_spec(migrations=[{"before": 'doc = """```"""', "after": "`x`"}]))
    assert "### Example 1" in text
    assert '````python\ndoc = """```"""\n````' in text


def test_render_markdown_escapes_inline_backticks_and_link_parens():
    text = render_markdown(
        _spec(
            affected_symbols=["`weird`"],
            sources=[{"title": "Docs [v9]", "url": "https://docs.bittensor.com/a_(b)"}],
        )
    )
    assert "- `` `weird` ``" in text
    assert "- [Docs \\[v9\\]](https://docs.bittensor.com/a_%28b%29)" in text


# --- Discord ----------------------------------------------------------------


def test_render_discord_plain_text():
    assert render_discord(_spec()) == (
        "BREAKING (finney): set_weights now requires commit-reveal\n"
        "Finney spec 508 enforces commit-reveal for weight setting.\n"
        "Affected SDK versions: bittensor>=8.0.0,<9.2.0, bittensor 9.2.0rc1\n"
        "Affected symbols: Subtensor.set_weights, subtensor.set_weights\n"
        "Migration: Subtensor.set_weights (Commit first, reveal after the interval.)\n"
        "Before:\n"
        "```python\n"
        "subtensor.set_weights(wallet, netuid, uids, weights)\n"
        "```\n"
        "After:\n"
        "```python\n"
        "subtensor.commit_weights(wallet, netuid, salt, uids, weights)\n"
        "subtensor.reveal_weights(wallet, netuid, uids, weights, salt)\n"
        "```\n"
        "Official sources:\n"
        "- Commit-reveal docs: <https://docs.learnbittensor.org/concepts/commit-reveal>\n"
        "- <https://github.com/opentensor/bittensor/releases/tag/v9.2.0>"
    )


def test_render_discord_defuses_mentions():
    text = render_discord(_spec(summary="@everyone upgrade now", migrations=[]))
    assert "@everyone" not in text
    assert f"@{ZWSP}everyone upgrade now" in text


def test_render_discord_drops_migrations_that_do_not_fit():
    migrations = [{"symbol": f"sym_{i}", "before": "x" * 300, "after": "y" * 300} for i in range(5)]
    text = render_discord(_spec(migrations=migrations))
    assert len(text) <= DISCORD_CONTENT_LIMIT
    assert "Migration: sym_0" in text
    assert "Migration: sym_4" not in text
    assert "more migration example(s) omitted" in text
    assert text.count("```") % 2 == 0
    assert text.endswith("<https://github.com/opentensor/bittensor/releases/tag/v9.2.0>")


def test_render_discord_hard_truncates_when_header_overflows():
    text = render_discord(_spec(summary="s" * 3000))
    assert len(text) == DISCORD_CONTENT_LIMIT
    assert text.endswith("…")
    assert "```" not in text


def test_render_discord_custom_limit_and_validation():
    assert len(render_discord(_spec(), limit=120)) <= 120
    for bad in (0, -1, True, "2000"):
        with pytest.raises(BulletinError, match="limit"):
            render_discord(_spec(), limit=bad)


# --- HTML -------------------------------------------------------------------


def test_render_html_structure():
    text = render_html(_spec())
    assert text.startswith('<article class="breaking-bulletin" data-network="finney">\n')
    assert text.endswith("</article>\n")
    assert "<h1>Breaking change on finney: set_weights now requires commit-reveal</h1>" in text
    assert "<li><code>bittensor&gt;=8.0.0,&lt;9.2.0</code></li>" in text
    assert "<h3><code>Subtensor.set_weights</code></h3>" in text
    assert (
        '<h4>Before</h4>\n<pre><code class="language-python">'
        "subtensor.set_weights(wallet, netuid, uids, weights)</code></pre>"
    ) in text
    assert (
        '<li><a href="https://docs.learnbittensor.org/concepts/commit-reveal" '
        'rel="noopener noreferrer">Commit-reveal docs</a></li>'
    ) in text


def test_render_html_escapes_untrusted_text():
    text = render_html(
        _spec(
            title="<script>alert(1)</script>",
            migrations=[{"symbol": "a&b", "before": "if x < 1: pass", "after": 'print("<b>")'}],
        )
    )
    assert "<script>" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text
    assert "<code>a&amp;b</code>" in text
    assert "if x &lt; 1: pass" in text
    assert "print(&quot;&lt;b&gt;&quot;)" in text


def test_render_html_omits_empty_optional_sections():
    text = render_html({"title": "t", "affected_versions": ["9.0.0"], "affected_symbols": ["X"]})
    assert "Migration" not in text
    assert "Official sources" not in text


# --- dispatch & determinism ---------------------------------------------------


def test_render_bulletin_dispatches_and_accepts_built_bulletin():
    bulletin = build_bulletin(_spec())
    assert render_bulletin(bulletin) == render_markdown(_spec())
    assert render_bulletin(bulletin, "discord") == render_discord(bulletin)
    assert render_bulletin(_spec(), "html") == render_html(bulletin)


def test_render_bulletin_rejects_unknown_format():
    with pytest.raises(BulletinError, match="fmt"):
        render_bulletin(_spec(), "pdf")


def test_rendering_is_deterministic():
    for fmt in ("markdown", "discord", "html"):
        assert render_bulletin(_spec(), fmt) == render_bulletin(_spec(), fmt)
