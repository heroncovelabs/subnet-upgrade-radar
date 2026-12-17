import dataclasses

import pytest

from subnet_upgrade_radar.release_radar import BreakingNotice, extract_breaking_notices

RELEASE_NOTES = """\
# Release 9.0.0

## Highlights
- Faster sync.

## BREAKING CHANGES
- Removed `sudo_set_subnet_emission_weights`; use the v2 extrinsic.
- `SubnetEmissionWeights` is now `Vec<u64>`.

### Details
- Weights are u64-scaled.

## Deprecations
- `subtensor.set_weights` positional arguments.
- `OwnerCutEnabled` storage item.

## Requirements
- Minimum Python version is now 3.11.
- Requires Node.js >= 20 for the dashboard.
- Minimum runtime spec_version 506.

## Fixes
- Fixed a crash in the CLI.
"""


def _keys(notices):
    return [(n.kind, n.line, n.symbol, n.min_version) for n in notices]


def test_breaking_notice_is_frozen():
    notice = BreakingNotice("breaking_change", "1.0", 1, "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        notice.line = 2  # type: ignore[misc]
    assert notice.symbol is None and notice.min_version is None


def test_extracts_all_notice_kinds():
    notices = extract_breaking_notices(RELEASE_NOTES, version="9.0.0")
    assert _keys(notices) == [
        ("breaking_change", 7, None, None),
        ("breaking_change", 8, None, None),
        ("breaking_change", 11, None, None),
        ("deprecation", 14, "subtensor.set_weights", None),
        ("deprecation", 15, "OwnerCutEnabled", None),
        ("min_runtime", 18, "python", "3.11"),
        ("min_runtime", 19, "node", "20"),
        ("min_runtime", 20, "spec_version", "506"),
    ]
    assert all(n.version == "9.0.0" for n in notices)
    assert notices[0].summary == (
        "Removed `sudo_set_subnet_emission_weights`; use the v2 extrinsic."
    )


def test_breaking_section_ends_at_same_level_heading():
    md = "## BREAKING CHANGE\n- gone\n## Other\n- not breaking\n"
    notices = extract_breaking_notices(md, version="1")
    assert _keys(notices) == [("breaking_change", 2, None, None)]


def test_inline_breaking_change_marker():
    md = "Some paragraph.\nBREAKING CHANGE: config key `foo` renamed to `bar`.\n"
    (notice,) = extract_breaking_notices(md, version="2.0")
    assert notice.kind == "breaking_change"
    assert notice.line == 2
    assert notice.summary == "config key `foo` renamed to `bar`."


def test_inline_deprecation_outside_section():
    md = "- `old_api()` and `legacy.Client` are deprecated and will be removed.\n"
    notices = extract_breaking_notices(md, version="1.2")
    assert [n.symbol for n in notices] == ["legacy.Client", "old_api()"]
    assert {n.kind for n in notices} == {"deprecation"}


def test_deprecation_without_symbol_is_ignored():
    md = "Several things are deprecated.\n"
    assert extract_breaking_notices(md, version="1") == []


def test_fenced_code_blocks_are_ignored():
    md = (
        "```\n"
        "BREAKING CHANGE: not real\n"
        "requires Python >= 3.12\n"
        "```\n"
        "BREAKING CHANGE: real\n"
    )
    notices = extract_breaking_notices(md, version="1")
    assert _keys(notices) == [("breaking_change", 5, None, None)]


def test_unterminated_fence_does_not_crash():
    md = "```python\nBREAKING CHANGE: hidden\n"
    assert extract_breaking_notices(md, version="1") == []


@pytest.mark.parametrize("md", ["", "   \n\n\t", "# Title\n", "plain text only", "#######\n- * -"])
def test_empty_or_irrelevant_input(md):
    assert extract_breaking_notices(md, version="1") == []


def test_malformed_markdown_does_not_crash():
    md = "##BREAKING\n-\n- \n* `\n## \n```\n~~~\nminimum python\n"
    assert extract_breaking_notices(md, version="1") == []


def test_secrets_are_redacted_from_summaries():
    md = "BREAKING CHANGE: set token=ghp_abcdef123 and password: hunter2 in config\n"
    (notice,) = extract_breaking_notices(md, version="1")
    assert "ghp_abcdef123" not in notice.summary
    assert "hunter2" not in notice.summary
    assert notice.summary.count("[REDACTED]") == 2


def test_long_summary_is_truncated():
    md = "BREAKING CHANGE: " + "x " * 500 + "\n"
    (notice,) = extract_breaking_notices(md, version="1")
    assert len(notice.summary) <= 200
    assert notice.summary.endswith("...")


def test_duplicates_are_collapsed():
    md = "- `foo` is deprecated; `foo` is deprecated.\n"
    notices = extract_breaking_notices(md, version="1")
    assert [n.symbol for n in notices] == ["foo"]


def test_crlf_line_endings():
    md = RELEASE_NOTES.replace("\n", "\r\n")
    assert extract_breaking_notices(md, version="9.0.0") == extract_breaking_notices(
        RELEASE_NOTES, version="9.0.0"
    )


def test_deterministic_output():
    first = extract_breaking_notices(RELEASE_NOTES, version="9.0.0")
    for _ in range(5):
        assert extract_breaking_notices(RELEASE_NOTES, version="9.0.0") == first


def test_version_is_stripped():
    (notice,) = extract_breaking_notices("BREAKING CHANGE: x\n", version="  v3 ")
    assert notice.version == "v3"


@pytest.mark.parametrize("version", ["", "   "])
def test_blank_version_rejected(version):
    with pytest.raises(ValueError):
        extract_breaking_notices("BREAKING CHANGE: x", version=version)


def test_non_string_inputs_rejected():
    with pytest.raises(TypeError):
        extract_breaking_notices(None, version="1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        extract_breaking_notices("x", version=1)  # type: ignore[arg-type]


def test_version_is_keyword_only():
    with pytest.raises(TypeError):
        extract_breaking_notices("x", "1")  # type: ignore[misc]
