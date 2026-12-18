import ast
import textwrap

from subnet_upgrade_radar.migration_patch_suggester import (
    U64_MAX,
    PatchSuggestion,
    render_patch,
    suggest_patch,
    suggest_patches,
)
from subnet_upgrade_radar.sdk_scan import scan_python_tree

SDK002_TODO = (
    "# TODO(SDK002): Query the current subnet owner-cut storage via the updated runtime metadata."
)
SDK003_TODO = (
    "# TODO(SDK003): Scale emission weights to u64 as required by SubnetEmissionWeights: Vec<u64>."
)


def _src(text):
    return textwrap.dedent(text).lstrip("\n")


def _apply_diff(source, diff):
    """Minimal unified-diff applier for single-file patches produced by the suggester."""
    old = source.splitlines(keepends=True)
    out, pos = [], 0
    body = diff.splitlines(keepends=True)[2:]
    for line in body:
        if line.startswith("@@"):
            start = int(line.split()[1][1:].split(",")[0]) - 1
            out.extend(old[pos:start])
            pos = start
        elif line.startswith("\\"):
            out[-1] = out[-1].rstrip("\n")
        elif line.startswith("-"):
            pos += 1
        elif line.startswith("+"):
            out.append(line[1:])
        else:
            out.append(old[pos])
            pos += 1
    out.extend(old[pos:])
    return "".join(out)


def _patched(source, relpath="m.py"):
    suggestion = suggest_patch(source, relpath)
    assert suggestion is not None
    return _apply_diff(source, suggestion.diff)


def test_sdk001_call_rewritten_to_v2_with_exact_diff():
    source = _src("""
        def emit(subtensor, weights):
            return subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=weights)
    """)
    suggestion = suggest_patch(source, "owner/emit.py")
    assert suggestion == PatchSuggestion(
        relpath="owner/emit.py",
        rule_ids=("SDK001",),
        diff=(
            "--- a/owner/emit.py\n"
            "+++ b/owner/emit.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def emit(subtensor, weights):\n"
            "-    return subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=weights)\n"
            "+    return subtensor.sudo_set_subnet_emission_weights_v2(netuid=1, weights=weights)\n"
        ),
    )


def test_sdk001_bare_call_and_string_literals_preserve_quotes():
    source = _src("""
        sudo_set_subnet_emission_weights(1)
        a = "sudo_set_subnet_emission_weights"
        b = compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights', {})
    """)
    assert _patched(source) == _src("""
        sudo_set_subnet_emission_weights_v2(1)
        a = "sudo_set_subnet_emission_weights_v2"
        b = compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights_v2', {})
    """)


def test_sdk001_ignores_already_migrated_and_lookalike_names():
    source = _src("""
        subtensor.sudo_set_subnet_emission_weights_v2(1)
        x = "sudo_set_subnet_emission_weights_v2"
        y = "prefix sudo_set_subnet_emission_weights"
        z = sudo_set_subnet_emission_weights  # reference, not a call
    """)
    assert suggest_patch(source, "m.py") is None


def test_sdk001_call_split_across_lines_rewrites_attribute_line():
    source = _src("""
        result = (
            subtensor
            .sudo_set_subnet_emission_weights(
                1,
            )
        )
    """)
    patched = _patched(source)
    assert "    .sudo_set_subnet_emission_weights_v2(\n" in patched
    ast.parse(patched)


def test_sdk002_adds_indented_todo_above_enclosing_statement():
    source = _src("""
        def owner_cut(substrate):
            if True:
                enabled = substrate.query(
                    "SubtensorModule",
                    "OwnerCutEnabled",
                )
            return storage.SubnetOwnerCut
    """)
    suggestion = suggest_patch(source, "cut.py")
    assert suggestion.rule_ids == ("SDK002",)
    assert _apply_diff(source, suggestion.diff) == _src(f"""
        def owner_cut(substrate):
            if True:
                {SDK002_TODO}
                enabled = substrate.query(
                    "SubtensorModule",
                    "OwnerCutEnabled",
                )
            {SDK002_TODO}
            return storage.SubnetOwnerCut
    """)


def test_sdk002_multiple_hits_in_one_statement_get_one_todo():
    source = 'x = (q("OwnerCutEnabled"), q("SubnetOwnerCut"), s.OwnerCutEnabled)\n'
    assert _patched(source) == f"{SDK002_TODO}\n{source}"


def test_sdk003_emission_divisor_rewritten_to_u64_max():
    source = _src("""
        def normalize(emission_weights):
            return [w / 65535 for w in emission_weights], emission_weights[0] / 65535
    """)
    suggestion = suggest_patch(source, "v.py")
    assert suggestion.rule_ids == ("SDK003",)
    # Only the BinOp that itself mentions emission is rewritten, mirroring sdk_scan.
    assert _apply_diff(source, suggestion.diff) == _src(f"""
        def normalize(emission_weights):
            return [w / 65535 for w in emission_weights], emission_weights[0] / {U64_MAX}
    """)
    assert U64_MAX == 18446744073709551615


def test_sdk003_literal_on_either_side_and_non_emission_untouched():
    source = _src("""
        a = 65535 * emission
        b = get_emission() // 65535
        c = 65535 * other
        d = 65535
    """)
    assert _patched(source) == _src(f"""
        a = {U64_MAX} * emission
        b = get_emission() // {U64_MAX}
        c = 65535 * other
        d = 65535
    """)


def test_sdk003_u16_times_two_gets_todo_not_rewrite():
    source = _src("""
        def scale():
            denom = 2 * 65535
            return denom
    """)
    assert _patched(source) == _src(f"""
        def scale():
            {SDK003_TODO}
            denom = 2 * 65535
            return denom
    """)


def test_mixed_rules_combined_and_sorted():
    source = _src("""
        subtensor.sudo_set_subnet_emission_weights(w * emission / 65535)
        cut = s.SubnetOwnerCut
    """)
    suggestion = suggest_patch(source, "mix.py")
    assert suggestion.rule_ids == ("SDK001", "SDK002", "SDK003")
    assert _apply_diff(source, suggestion.diff) == _src(f"""
        subtensor.sudo_set_subnet_emission_weights_v2(w * emission / {U64_MAX})
        {SDK002_TODO}
        cut = s.SubnetOwnerCut
    """)


def test_same_line_todos_for_two_rules_sorted_by_rule_id():
    source = "x = s.OwnerCutEnabled + 65535 * 2\n"
    assert _patched(source) == f"{SDK002_TODO}\n{SDK003_TODO}\n{source}"


def test_idempotent_on_patched_output():
    source = _src("""
        def f(subtensor, emission):
            subtensor.sudo_set_subnet_emission_weights(emission / 65535)
            return subtensor.OwnerCutEnabled, 65535 * 2
    """)
    patched = _patched(source)
    assert suggest_patch(patched, "m.py") is None


def test_partial_existing_todo_only_adds_missing_rule():
    source = f"{SDK002_TODO}\nx = s.OwnerCutEnabled + 65535 * 2\n"
    suggestion = suggest_patch(source, "m.py")
    assert suggestion.rule_ids == ("SDK003",)
    assert _apply_diff(source, suggestion.diff) == (
        f"{SDK002_TODO}\n{SDK003_TODO}\nx = s.OwnerCutEnabled + 65535 * 2\n"
    )


def test_clean_empty_and_unparseable_sources_return_none():
    assert suggest_patch("print('hello')\n", "ok.py") is None
    assert suggest_patch("", "empty.py") is None
    assert suggest_patch("def broken(:\n    sudo_set_subnet_emission_weights()\n", "bad.py") is None
    assert suggest_patch("x = 1\x00\n", "nul.py") is None


def test_missing_trailing_newline_marked_in_diff():
    source = "sudo_set_subnet_emission_weights()"
    suggestion = suggest_patch(source, "m.py")
    assert suggestion.diff == (
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1 +1 @@\n"
        "-sudo_set_subnet_emission_weights()\n"
        "\\ No newline at end of file\n"
        "+sudo_set_subnet_emission_weights_v2()\n"
        "\\ No newline at end of file\n"
    )


def test_crlf_line_endings_preserved():
    source = "x = s.OwnerCutEnabled\r\ny = sudo_set_subnet_emission_weights()\r\n"
    assert _patched(source) == (
        f"{SDK002_TODO}\r\nx = s.OwnerCutEnabled\r\ny = sudo_set_subnet_emission_weights_v2()\r\n"
    )


def test_non_ascii_columns_handled():
    source = 'label = "émission ✓"; sudo_set_subnet_emission_weights(emission / 65535)\n'
    assert _patched(source) == (
        f'label = "émission ✓"; sudo_set_subnet_emission_weights_v2(emission / {U64_MAX})\n'
    )


def test_output_is_deterministic():
    source = _src("""
        a = s.SubnetOwnerCut
        b = 65535 * emission
        c = subtensor.sudo_set_subnet_emission_weights(1)
        d = 2 * 65535
    """)
    first = suggest_patch(source, "m.py")
    assert all(suggest_patch(source, "m.py") == first for _ in range(5))


def test_suggest_patches_sorted_skips_clean_and_renders():
    sources = {
        "z/last.py": "s.OwnerCutEnabled\n",
        "clean.py": "x = 1\n",
        "a/first.py": "sudo_set_subnet_emission_weights()\n",
    }
    suggestions = suggest_patches(sources)
    assert [s.relpath for s in suggestions] == ["a/first.py", "z/last.py"]
    rendered = render_patch(suggestions)
    assert rendered == suggestions[0].diff + suggestions[1].diff
    assert rendered.index("--- a/a/first.py") < rendered.index("--- a/z/last.py")
    assert render_patch([]) == ""


def test_patched_tree_clears_rewritable_scanner_findings(tmp_path):
    source = _src("""
        def run(subtensor, emission):
            subtensor.sudo_set_subnet_emission_weights(1, "sudo_set_subnet_emission_weights")
            return emission / 65535
    """)
    (tmp_path / "before.py").write_text(source, encoding="utf-8")
    assert {f.rule_id for f in scan_python_tree(tmp_path)} == {"SDK001", "SDK003"}
    (tmp_path / "before.py").write_text(_patched(source), encoding="utf-8")
    assert scan_python_tree(tmp_path) == []
