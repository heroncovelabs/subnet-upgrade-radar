import json

import pytest

from subnet_upgrade_radar.pr_inline_annotator import (
    U64_MAX,
    DiffLine,
    ReviewComment,
    annotate_findings,
    build_review_payload,
    parse_unified_diff,
    render_review_json,
    suggest_replacement,
)
from subnet_upgrade_radar.sdk_scan import SdkFinding, _RULES

DIFF = """\
diff --git a/miner/emit.py b/miner/emit.py
index 1111111..2222222 100644
--- a/miner/emit.py
+++ b/miner/emit.py
@@ -1,4 +1,6 @@
 import bittensor as bt
-
+from bittensor import Subtensor
+
 def push(subtensor, weights):
-    return subtensor.sudo_set_subnet_emission_weights(weights)
+    scaled = [w * 65535 for w in emission_weights(weights)]
+    return subtensor.sudo_set_subnet_emission_weights(scaled)
@@ -10,2 +12,3 @@ def other():
     owner = query("SubnetOwnerCut")
+    doubled = 65535 * 2
     return owner
"""


def finding(rule_id, relpath, line):
    severity, message, hint = _RULES[rule_id]
    return SdkFinding(rule_id, severity, relpath, line, message, hint)


def test_parse_maps_new_side_line_numbers():
    files = parse_unified_diff(DIFF)
    lines = files["miner/emit.py"]
    assert lines[1] == DiffLine(1, "import bittensor as bt", added=False)
    assert lines[2] == DiffLine(2, "from bittensor import Subtensor", added=True)
    assert lines[6] == DiffLine(
        6, "    return subtensor.sudo_set_subnet_emission_weights(scaled)", added=True
    )
    assert sorted(lines) == [1, 2, 3, 4, 5, 6, 12, 13, 14]
    assert lines[13].added and not lines[12].added and not lines[14].added


def test_parse_handles_new_deleted_and_no_newline_files():
    diff = """\
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py\t2026-01-01 00:00:00
@@ -0,0 +1 @@
+--- not a header
\\ No newline at end of file
"""
    files = parse_unified_diff(diff)
    assert files == {"new.py": {1: DiffLine(1, "--- not a header", added=True)}}


def test_parse_treats_blank_hunk_line_as_context():
    diff = "+++ b/a.py\n@@ -1,3 +1,3 @@\n x\n\n-y\n+z\n"
    assert parse_unified_diff(diff)["a.py"] == {
        1: DiffLine(1, "x", added=False),
        2: DiffLine(2, "", added=False),
        3: DiffLine(3, "z", added=True),
    }


def test_parse_empty_diff():
    assert parse_unified_diff("") == {}


@pytest.mark.parametrize(
    "diff",
    [
        "@@ -1 +1 @@\n+x\n",
        "+++ b/a.py\n@@ bogus @@\n",
        "+++ b/a.py\n@@ -1 +1 @@\n?x\n",
        "+++ b/a.py\n@@ -1,2 +1 @@\n+x\n+y\n",
    ],
)
def test_parse_rejects_malformed_diffs(diff):
    with pytest.raises(ValueError):
        parse_unified_diff(diff)


def test_suggest_replacement_rewrites_legacy_call():
    line = "    subtensor.sudo_set_subnet_emission_weights(w)"
    assert suggest_replacement(["SDK001"], line) == (
        "    subtensor.sudo_set_subnet_emission_weights_v2(w)"
    )


def test_suggest_replacement_leaves_v2_and_unrelated_rules():
    assert suggest_replacement(["SDK001"], "f.sudo_set_subnet_emission_weights_v2()") is None
    assert suggest_replacement(["SDK002"], 'query("SubnetOwnerCut")') is None
    assert suggest_replacement([], "sudo_set_subnet_emission_weights()") is None


def test_suggest_replacement_scales_emission_u16_max():
    assert suggest_replacement(["SDK003"], "x = emission / 65535") == f"x = emission / {U64_MAX}"
    assert suggest_replacement(["SDK003"], "x = 655350 + emission") is None
    assert suggest_replacement(["SDK003"], "x = 65535 * 2  # emission") is None
    assert suggest_replacement(["SDK003"], "x = value / 65535") is None


def test_annotate_places_findings_on_added_lines_with_suggestion():
    findings = [
        finding("SDK001", "miner/emit.py", 6),
        finding("SDK003", "miner/emit.py", 5),
        finding("SDK003", "miner/emit.py", 13),
        finding("SDK002", "miner/emit.py", 12),  # context line
        finding("SDK001", "miner/other.py", 3),  # file not in diff
    ]
    result = annotate_findings(findings, DIFF)

    assert [(c.path, c.line, c.rule_ids) for c in result.comments] == [
        ("miner/emit.py", 5, ("SDK003",)),
        ("miner/emit.py", 6, ("SDK001",)),
        ("miner/emit.py", 13, ("SDK003",)),
    ]
    assert result.comments[1].body == (
        "**SDK001** (breaking): Legacy extrinsic sudo_set_subnet_emission_weights is no "
        "longer available.\nUse sudo_set_subnet_emission_weights_v2 with u64-scaled weights."
        "\n\n```suggestion\n"
        "    return subtensor.sudo_set_subnet_emission_weights_v2(scaled)\n```"
    )
    assert f"w * {U64_MAX} for w" in result.comments[0].body
    assert "```suggestion" not in result.comments[2].body
    assert [(f.relpath, f.line) for f in result.unmapped] == [
        ("miner/emit.py", 12),
        ("miner/other.py", 3),
    ]


def test_annotate_include_context_comments_on_context_lines():
    result = annotate_findings(
        [finding("SDK002", "miner/emit.py", 12)], DIFF, include_context=True
    )
    assert [(c.line, c.rule_ids) for c in result.comments] == [(12, ("SDK002",))]
    assert result.unmapped == ()


def test_annotate_merges_rules_and_dedupes_on_same_line():
    diff = (
        "+++ b/m.py\n@@ -0,0 +1 @@\n"
        "+sudo_set_subnet_emission_weights(emission_total / 65535)\n"
    )
    findings = [
        finding("SDK003", "m.py", 1),
        finding("SDK001", "m.py", 1),
        finding("SDK001", "m.py", 1),
    ]
    (comment,) = annotate_findings(findings, diff).comments
    assert comment.rule_ids == ("SDK001", "SDK003")
    assert comment.body.index("**SDK001**") < comment.body.index("**SDK003**")
    assert comment.body.count("**SDK001**") == 1
    assert comment.body.endswith(
        f"```suggestion\nsudo_set_subnet_emission_weights_v2(emission_total / {U64_MAX})\n```"
    )


def test_annotate_applies_path_prefix():
    finding_ = finding("SDK001", "./emit.py", 6)
    assert annotate_findings([finding_], DIFF).comments == ()
    result = annotate_findings([finding_], DIFF, path_prefix="miner/")
    assert [(c.path, c.line) for c in result.comments] == [("miner/emit.py", 6)]


def test_suggestion_fence_outgrows_backticks_in_line():
    diff = "+++ b/m.py\n@@ -0,0 +1 @@\n+sudo_set_subnet_emission_weights()  # ```x```\n"
    (comment,) = annotate_findings([finding("SDK001", "m.py", 1)], diff).comments
    assert "\n````suggestion\n" in comment.body
    assert comment.body.endswith("\n````")


def test_build_review_payload_shapes_github_request():
    result = annotate_findings(
        [finding("SDK001", "miner/emit.py", 6), finding("SDK002", "miner/emit.py", 12)], DIFF
    )
    payload = build_review_payload(result, commit_id="abc123", event="REQUEST_CHANGES")
    assert payload["commit_id"] == "abc123"
    assert payload["event"] == "REQUEST_CHANGES"
    assert payload["comments"] == [
        {"path": "miner/emit.py", "line": 6, "side": "RIGHT", "body": result.comments[0].body}
    ]
    assert payload["body"] == (
        "subnet-upgrade-radar: 1 inline annotation(s), 1 finding(s) outside the diff.\n"
        "- `miner/emit.py:12` **SDK002** (breaking): Legacy OwnerCutEnabled/SubnetOwnerCut "
        "storage query."
    )


def test_build_review_payload_defaults_and_validation():
    empty = annotate_findings([], DIFF)
    payload = build_review_payload(empty)
    assert payload == {
        "event": "COMMENT",
        "body": "subnet-upgrade-radar: 0 inline annotation(s), 0 finding(s) outside the diff.",
        "comments": [],
    }
    with pytest.raises(ValueError):
        build_review_payload(empty, event="DISMISS")


def test_render_review_json_is_deterministic():
    findings = [finding("SDK003", "miner/emit.py", 5), finding("SDK001", "miner/emit.py", 6)]
    first = render_review_json(annotate_findings(findings, DIFF), commit_id="abc")
    second = render_review_json(annotate_findings(reversed(findings), DIFF), commit_id="abc")
    assert first == second
    assert first.endswith("\n")
    decoded = json.loads(first)
    assert [c["line"] for c in decoded["comments"]] == [5, 6]


def test_review_comment_payload():
    comment = ReviewComment(path="a.py", line=3, rule_ids=("SDK001",), body="b")
    assert comment.to_payload() == {"path": "a.py", "line": 3, "side": "RIGHT", "body": "b"}
