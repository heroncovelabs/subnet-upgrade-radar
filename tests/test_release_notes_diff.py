"""Contract-level tests for extract_release_highlights."""

import textwrap

import pytest

from subnet_upgrade_radar.release_notes_diff import extract_release_highlights

KEYS = ("breaking_changes", "security_fixes", "deprecations", "action_required")


def _expected(**overrides):
    expected = {key: [] for key in KEYS}
    expected.update(overrides)
    return expected


def _parse(notes):
    return extract_release_highlights(textwrap.dedent(notes).strip("\n"))


def test_happy_path_multi_section_release_notes():
    notes = """\
# v3.0.0

## Breaking Changes
- Removed `subtensor.legacy_transfer`
- Changed the default `--netuid` to 1

## Security Fixes
- Patched CVE-2025-1234 in websocket auth

## Deprecations
- Deprecated `--old-flag`; use `--new-flag`

## Action Required
- Validators must rotate session keys before block 100

## What's Changed
- Improved sync logging
"""
    result = _parse(notes)
    assert list(result) == list(KEYS)
    assert result == {
        "breaking_changes": [
            "Removed `subtensor.legacy_transfer`",
            "Changed the default `--netuid` to 1",
        ],
        "security_fixes": ["Patched CVE-2025-1234 in websocket auth"],
        "deprecations": ["Deprecated `--old-flag`; use `--new-flag`"],
        "action_required": ["Validators must rotate session keys before block 100"],
    }


def test_whats_changed_uses_keyword_fallback_and_ignores_chores():
    notes = """\
# Release v2.0.0

## What's Changed
- Removed the legacy `--foo` flag
- Fixed CVE-2024-1234 in the RPC client
- Deprecated the `bar` extrinsic
- Validators must restart after upgrading
- Updated documentation for the new CLI
- chore: bump CI runner
"""
    assert _parse(notes) == _expected(
        breaking_changes=["Removed the legacy `--foo` flag"],
        security_fixes=["Fixed CVE-2024-1234 in the RPC client"],
        deprecations=["Deprecated the `bar` extrinsic"],
        action_required=["Validators must restart after upgrading"],
    )


@pytest.mark.parametrize(
    "alias, category",
    [
        ("Breaking", "breaking_changes"),
        ("Breaking Changes", "breaking_changes"),
        ("Incompatible", "breaking_changes"),
        ("Backward Incompatible", "breaking_changes"),
        ("Removed", "breaking_changes"),
        ("Removals", "breaking_changes"),
        ("Security", "security_fixes"),
        ("Security Fixes", "security_fixes"),
        ("Security Updates", "security_fixes"),
        ("Vulnerability", "security_fixes"),
        ("Vulnerabilities", "security_fixes"),
        ("Deprecations", "deprecations"),
        ("Deprecated", "deprecations"),
        ("Action Required", "action_required"),
        ("Action Needed", "action_required"),
        ("Required Actions", "action_required"),
        ("Manual Steps", "action_required"),
        ("Manual Intervention", "action_required"),
        ("Migration Required", "action_required"),
        ("Before Upgrading", "action_required"),
    ],
)
def test_section_aliases_are_case_insensitive(alias, category):
    for heading in (alias, alias.upper(), alias.lower()):
        result = _parse(f"## {heading}\n- item")
        assert result == _expected(**{category: ["item"]})


@pytest.mark.parametrize(
    "heading, category",
    [
        ("# 💥 Breaking Changes", "breaking_changes"),
        ("## **Security Fixes**", "security_fixes"),
        ("### _Deprecations_", "deprecations"),
        ("#### Action Required ####", "action_required"),
        ("##### ✅ Manual Steps", "action_required"),
        ("###### 🔒 Security Updates", "security_fixes"),
        ("## Backward Incompatible ##", "breaking_changes"),
        ("## Required Actions ##", "action_required"),
    ],
)
def test_heading_levels_emoji_emphasis_and_closing_hashes(heading, category):
    result = _parse(f"{heading}\n- item")
    assert result == _expected(**{category: ["item"]})


def test_generic_and_unknown_headings_clear_section_and_use_fallback():
    notes = """\
## Breaking Changes
- Removed old API

## What's Changed
- You must restart the node

## Miscellaneous
- Fixed a security issue
- Deprecated the old flag
"""
    assert _parse(notes) == _expected(
        breaking_changes=["Removed old API"],
        security_fixes=["Fixed a security issue"],
        deprecations=["Deprecated the old flag"],
        action_required=["You must restart the node"],
    )


def test_repeated_sections_merge_in_source_order():
    notes = """\
## Security Fixes
- Patched CVE-2024-0001

## Deprecations
- Deprecated old flag

## Security Fixes
- Patched GHSA-1234-5678-9abc
"""
    assert _parse(notes) == _expected(
        security_fixes=["Patched CVE-2024-0001", "Patched GHSA-1234-5678-9abc"],
        deprecations=["Deprecated old flag"],
    )


@pytest.mark.parametrize("notes", ["", " ", "   \n\t\n  \n"])
def test_empty_or_whitespace_input_returns_empty_lists(notes):
    result = extract_release_highlights(notes)
    assert result == {key: [] for key in KEYS}
    assert list(result) == list(KEYS)
    assert all(type(value) is list for value in result.values())


@pytest.mark.parametrize(
    "notes",
    [None, True, 7, 3.5, b"## Breaking", ["## Breaking"], {"notes": "## Breaking"}],
)
def test_non_string_input_raises_type_error(notes):
    with pytest.raises(TypeError):
        extract_release_highlights(notes)


def test_bullet_markers_nesting_and_continuation_lines():
    notes = """\
## Removals
- Removed dash bullet
  * Removed star nested
    + Removed plus nested
- Removed parent
  continued on the next line
  and another line
* Removed star bullet
+ Removed plus bullet
"""
    assert _parse(notes) == _expected(
        breaking_changes=[
            "Removed dash bullet",
            "Removed star nested",
            "Removed plus nested",
            "Removed parent continued on the next line and another line",
            "Removed star bullet",
            "Removed plus bullet",
        ],
    )


def test_crlf_line_endings():
    notes = (
        "# v1\r\n"
        "## Breaking Changes\r\n"
        "- Removed old API\r\n"
        "  Use new API\r\n"
        "## Security Fixes\r\n"
        "* Patched CVE-2024-1\r\n"
    )
    assert extract_release_highlights(notes) == _expected(
        breaking_changes=["Removed old API Use new API"],
        security_fixes=["Patched CVE-2024-1"],
    )


def test_fenced_code_blocks_and_html_comments_are_ignored():
    notes = """\
## Breaking Changes
- Removed real one
<!--
## Security Fixes
- Fake security bullet
-->
```markdown
- Fake backtick bullet
```
~~~
- Fake tilde bullet
~~~
<!-- - Fake inline comment bullet -->
- Removed real two
"""
    assert _parse(notes) == _expected(
        breaking_changes=["Removed real one", "Removed real two"],
    )


def test_horizontal_rules_and_empty_bullets_are_ignored():
    notes = """\
## Removals
-
-   
*
+
---
***
___
- Removed real
"""
    assert _parse(notes) == _expected(breaking_changes=["Removed real"])


def test_fallback_keywords_are_case_insensitive():
    notes = """\
## What's Changed
- REMOVED old API
- FIXED CVE-2024-1234
- DEPRECATED old flag
- You MUST restart
"""
    assert _parse(notes) == _expected(
        breaking_changes=["REMOVED old API"],
        security_fixes=["FIXED CVE-2024-1234"],
        deprecations=["DEPRECATED old flag"],
        action_required=["You MUST restart"],
    )


def test_keyword_substrings_do_not_trigger_fallback():
    notes = """\
## What's Changed
- NONBREAKING scheduler update
- unremoved legacy flag
- undeprecated API surface
- insecurity posture unchanged
- mustard config updated
- docs: update README
- chore: bump CI runner
"""
    assert _parse(notes) == _expected()


def test_cve_and_ghsa_identifiers_trigger_security():
    notes = """\
## What's Changed
- Patched CVE-2024-21626 in runc
- Fixed GHSA-7c4j-5g9q-8x2m
- Backported cve-2023-1234 fix
- Resolved ghsa-abcd-efgh-ijkl
"""
    assert _parse(notes) == _expected(
        security_fixes=[
            "Patched CVE-2024-21626 in runc",
            "Fixed GHSA-7c4j-5g9q-8x2m",
            "Backported cve-2023-1234 fix",
            "Resolved ghsa-abcd-efgh-ijkl",
        ],
    )


@pytest.mark.parametrize(
    "text",
    [
        "No action required",
        "no action required",
        "NO ACTION REQUIRED",
        "No action required.",
        "No action required for this release.",
    ],
)
def test_no_action_required_does_not_trigger_action(text):
    assert _parse(f"## What's Changed\n- {text}") == _expected()


def test_exact_duplicates_collapse_preserving_first_source_order():
    notes = """\
## Breaking Changes
- Removed zebra API
- Removed alpha API
- Removed zebra API

## What's Changed
- Removed alpha API
- Removed middle API

## Removals
* Removed zebra API
+ Removed final API
- Removed beta API
- Removed  beta API
"""
    result = _parse(notes)
    assert result == _expected(
        breaking_changes=[
            "Removed zebra API",
            "Removed alpha API",
            "Removed middle API",
            "Removed final API",
            "Removed beta API",
            "Removed  beta API",
        ],
    )
    assert _parse(notes) == result


def test_same_text_in_different_categories_is_kept_in_each():
    notes = """\
## Deprecations
- Legacy API

## Action Required
- Legacy API
"""
    assert _parse(notes) == _expected(
        deprecations=["Legacy API"],
        action_required=["Legacy API"],
    )


@pytest.mark.parametrize(
    "text, category",
    [
        ("Removed deprecated API", "breaking_changes"),
        ("Security fix for removed cipher", "breaking_changes"),
        ("Action required: remove old API", "breaking_changes"),
        ("Deprecated API has a security vulnerability", "security_fixes"),
        ("Security patch required", "security_fixes"),
        ("Must fix security vulnerability", "security_fixes"),
        ("Deprecated API must be migrated", "deprecations"),
        ("Migration required for deprecated API", "deprecations"),
    ],
)
def test_fallback_overlap_uses_category_precedence(text, category):
    result = _parse(f"## What's Changed\n- {text}")
    assert result == _expected(**{category: [text]})


def test_inline_markdown_case_and_punctuation_are_preserved():
    notes = """\
## Security Fixes
- Fixed **critical** `CVE-2024-1234` in [auth](https://example.com/auth); see #42.
- Patched _session_ handling with `SameSite=None`; thanks @user!
"""
    assert _parse(notes) == _expected(
        security_fixes=[
            "Fixed **critical** `CVE-2024-1234` in [auth](https://example.com/auth); see #42.",
            "Patched _session_ handling with `SameSite=None`; thanks @user!",
        ],
    )


def test_explicit_section_overrides_keyword_fallback():
    notes = """\
## Security Fixes
- Removed old API

## Breaking Changes
- Fixed CVE-2024-9999

## Deprecations
- Operators must migrate

## Action Required
- Deprecated API removed
"""
    assert _parse(notes) == _expected(
        breaking_changes=["Fixed CVE-2024-9999"],
        security_fixes=["Removed old API"],
        deprecations=["Operators must migrate"],
        action_required=["Deprecated API removed"],
    )


def test_unheaded_bullets_use_keyword_fallback():
    notes = """\
- Removed old API
- Patched CVE-2024-1234
- Deprecated legacy mode
- You must restart
- Updated docs
"""
    assert _parse(notes) == _expected(
        breaking_changes=["Removed old API"],
        security_fixes=["Patched CVE-2024-1234"],
        deprecations=["Deprecated legacy mode"],
        action_required=["You must restart"],
    )


@pytest.mark.parametrize(
    "text, category",
    [
        ("Breaking protocol change", "breaking_changes"),
        ("Breaking change in runtime API", "breaking_changes"),
        ("Breaking changes to extrinsic weights", "breaking_changes"),
        ("Incompatible peer protocol", "breaking_changes"),
        ("Backward incompatible storage layout", "breaking_changes"),
        ("Remove the old flag", "breaking_changes"),
        ("Removed the legacy flag", "breaking_changes"),
        ("Removal of old endpoint", "breaking_changes"),
        ("Removals of old endpoints", "breaking_changes"),
        ("Security fix for RPC", "security_fixes"),
        ("Security updates for dependencies", "security_fixes"),
        ("Patched a vulnerability in auth", "security_fixes"),
        ("Multiple vulnerabilities fixed", "security_fixes"),
        ("Fixed CVE-2024-1234", "security_fixes"),
        ("Fixed GHSA-abcd-efgh-ijkl", "security_fixes"),
        ("Deprecate the old API", "deprecations"),
        ("Deprecated the old API", "deprecations"),
        ("Deprecation of legacy mode", "deprecations"),
        ("Deprecations for legacy APIs", "deprecations"),
        ("Deprecating the old API", "deprecations"),
        ("Action required: rotate keys", "action_required"),
        ("Action needed before restart", "action_required"),
        ("Required action for validators", "action_required"),
        ("Required actions for miners", "action_required"),
        ("Migration required for node operators", "action_required"),
        ("Manual action is needed", "action_required"),
        ("Manual steps to upgrade", "action_required"),
        ("Manual intervention is needed", "action_required"),
        ("You must restart the node", "action_required"),
        ("Required: update your config", "action_required"),
    ],
)
def test_fallback_keyword_families(text, category):
    result = _parse(f"## What's Changed\n- {text}")
    assert result == _expected(**{category: [text]})