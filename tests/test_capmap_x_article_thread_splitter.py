import re

import pytest

from subnet_upgrade_radar.capability_map.x_article_thread_splitter import (
    BANNED_TERMS,
    PublicCopyError,
    ThreadSplitError,
    split_article_to_thread,
    validate_public_copy,
)

ARTICLE = """# Capability Map: December upgrades

Finney runtime 506 changes how subnets set emission weights. This thread covers
what moved, which subnets are ready and how to check your own validator setup.

## What changed

- `sudo_set_subnet_emission_weights` was replaced by a v2 extrinsic.
- Storage `SubnetEmissionWeights` widened from `Vec<u16>` to `Vec<u64>`.
* Commit-reveal is now **supported** on SN1 and SN8.

## Check your validator

```bash
subnet-upgrade-radar diff --before 505.json --after 506.json
```

Full methodology lives at https://example.org/capability-map/methodology?view=full#weights
and the raw snapshot is on [the changelog](https://example.org/changelog).
"""

_INDICATOR = re.compile(r"\n\n(\d+)/(\d+)$")


def _body(post):
    return _INDICATOR.sub("", post)


def test_happy_path_posts_are_numbered_and_within_limit():
    thread = split_article_to_thread(ARTICLE)
    assert len(thread) > 1
    for index, post in enumerate(thread, start=1):
        assert len(post) <= 270
        assert post.endswith(f"\n\n{index}/{len(thread)}")


def test_output_is_deterministic():
    assert split_article_to_thread(ARTICLE) == split_article_to_thread(ARTICLE)
    assert split_article_to_thread(ARTICLE, max_chars=120) == split_article_to_thread(ARTICLE, max_chars=120)


def test_code_urls_and_spans_are_kept_whole():
    thread = split_article_to_thread(ARTICLE, max_chars=120)
    fenced = "```bash\nsubnet-upgrade-radar diff --before 505.json --after 506.json\n```"
    assert sum(fenced in post for post in thread) == 1
    url = "https://example.org/capability-map/methodology?view=full#weights"
    assert sum(url in post for post in thread) == 1
    assert any("https://example.org/changelog" in post for post in thread)
    for span in ("`sudo_set_subnet_emission_weights`", "`Vec<u16>`", "`Vec<u64>`"):
        assert sum(span in post for post in thread) == 1


def test_markdown_syntax_is_flattened():
    text = "\n".join(_body(post) for post in split_article_to_thread(ARTICLE))
    assert "Capability Map: December upgrades" in text
    assert "#" not in text.replace("#weights", "")
    assert "**" not in text
    assert "](" not in text
    assert "the changelog https://example.org/changelog" in text
    assert "- Commit-reveal is now supported on SN1 and SN8." in text


def test_short_article_becomes_single_numbered_post():
    assert split_article_to_thread("# Title\n\nShort body.") == ["Title\n\nShort body.\n\n1/1"]


def test_blocks_are_packed_into_one_post_when_they_fit():
    md = "First paragraph.\n\nSecond paragraph.\n\n- item one\n- item two"
    assert split_article_to_thread(md) == [
        "First paragraph.\n\nSecond paragraph.\n\n- item one\n\n- item two\n\n1/1"
    ]


def test_long_paragraph_splits_between_words():
    words = [f"word{i:03d}" for i in range(120)]
    thread = split_article_to_thread(" ".join(words), max_chars=100)
    assert all(len(post) <= 100 for post in thread)
    rebuilt = " ".join(_body(post) for post in thread).split()
    assert rebuilt == words


def test_indicator_width_grows_with_thread_length():
    md = " ".join(["abcdefghij"] * 300)
    thread = split_article_to_thread(md, max_chars=30)
    assert len(thread) >= 100
    assert all(len(post) <= 30 for post in thread)
    assert thread[0].endswith(f"\n\n1/{len(thread)}")
    assert thread[-1].endswith(f"\n\n{len(thread)}/{len(thread)}")


def test_lines_inside_paragraph_are_joined_and_whitespace_collapsed():
    md = "one   two\nthree\r\n\tfour"
    assert split_article_to_thread(md) == ["one two three four\n\n1/1"]


def test_inline_code_span_whitespace_preserved():
    md = "Run `btcli  subnet list` now."
    assert split_article_to_thread(md) == ["Run `btcli  subnet list` now.\n\n1/1"]


def test_links_inside_code_spans_are_untouched():
    md = "Literal `[a](b) **x**` stays."
    assert split_article_to_thread(md) == ["Literal `[a](b) **x**` stays.\n\n1/1"]


def test_unclosed_fence_is_kept_as_code_block():
    md = "Intro.\n\n```python\nprint('hi')"
    assert split_article_to_thread(md) == ["Intro.\n\n```python\nprint('hi')\n\n1/1"]


def test_tilde_fence_and_inner_blank_lines_are_preserved():
    md = "~~~\na = 1\n\nb = 2\n~~~\nAfter."
    assert split_article_to_thread(md) == ["~~~\na = 1\n\nb = 2\n~~~\n\nAfter.\n\n1/1"]


def test_code_block_too_long_raises():
    md = "```\n" + "x = 1\n" * 60 + "```"
    with pytest.raises(ThreadSplitError, match="code block"):
        split_article_to_thread(md)


def test_url_too_long_raises_instead_of_breaking():
    md = "See https://example.org/" + "a" * 300
    with pytest.raises(ThreadSplitError, match="token"):
        split_article_to_thread(md)


@pytest.mark.parametrize("md", ["", "   \n\n\t", "---\n\n***"])
def test_empty_article_returns_no_posts(md):
    assert split_article_to_thread(md) == []


@pytest.mark.parametrize("max_chars", [0, 19, -5])
def test_max_chars_below_minimum_rejected(max_chars):
    with pytest.raises(ValueError, match="max_chars"):
        split_article_to_thread("text", max_chars=max_chars)


@pytest.mark.parametrize("max_chars", [True, 100.0, "270"])
def test_max_chars_must_be_int(max_chars):
    with pytest.raises(TypeError):
        split_article_to_thread("text", max_chars=max_chars)


def test_markdown_must_be_string():
    with pytest.raises(TypeError):
        split_article_to_thread(None)


def test_validate_clean_copy_returns_no_issues():
    assert validate_public_copy(split_article_to_thread(ARTICLE)) == []
    assert validate_public_copy([]) == []


def test_validate_flags_personal_identifiers():
    issues = validate_public_copy([
        "Thanks @validator_dev for the patch",
        "Contact ops@example.org",
        "Reviewed by Dr. Smith",
    ])
    assert issues == [
        "post 1: social handle '@validator_dev'",
        "post 2: e-mail address 'ops@example.org'",
        "post 3: personal name 'Dr. Smith'",
    ]


def test_validate_flags_banned_terms_case_insensitively_with_word_boundaries():
    assert validate_public_copy(["This will PUMP hard"]) == ["post 1: banned term 'pump'"]
    assert validate_public_copy(["pumpkin season and moonlight"]) == []


def test_validate_flags_blocked_personal_names():
    issues = validate_public_copy(["Upgrade led by Alice Example"], blocked_terms=["alice example", " ", ""])
    assert issues == ["post 1: personal name 'alice example'"]


def test_validate_rejects_non_string_posts():
    with pytest.raises(TypeError):
        validate_public_copy(["ok", 3])


def test_banned_terms_are_lowercase_and_unique():
    assert all(term == term.lower() for term in BANNED_TERMS)
    assert len(set(BANNED_TERMS)) == len(BANNED_TERMS)


def test_split_refuses_to_export_unsafe_copy():
    with pytest.raises(PublicCopyError, match="social handle '@ops_lead'"):
        split_article_to_thread("Ping @ops_lead before the upgrade.")
    with pytest.raises(PublicCopyError, match="banned term '100x'"):
        split_article_to_thread("This subnet will 100x.")
    with pytest.raises(PublicCopyError, match="personal name 'carol'"):
        split_article_to_thread("Notes from Carol.", blocked_terms=["Carol"])
