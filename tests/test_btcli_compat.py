import os
from pathlib import Path

import pytest

from subnet_upgrade_radar.btcli_compat import BtcliFinding, scan_scripts_for_btcli


def _write(root: Path, relpath: str, source: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _keys(findings):
    return [(f.relpath, f.line, f.rule_id) for f in findings]


def test_btcli_finding_is_frozen():
    finding = BtcliFinding("BTCLI001", "breaking", "a.sh", 1, "msg", "hint")
    with pytest.raises(AttributeError):
        finding.line = 2  # type: ignore[misc]


def test_announce_only_flag(tmp_path):
    _write(tmp_path, "deploy.sh", (
        "btcli subnet commit --netuid 1 --announce-only\n"
        "btcli subnet commit --netuid 1 --announce_only --no-prompt\n"
        "btcli subnet commit --netuid 1 --announce-only-later\n"
        "echo --announce-only\n"
    ))
    findings = scan_scripts_for_btcli(tmp_path)
    assert _keys(findings) == [("deploy.sh", 1, "BTCLI001"), ("deploy.sh", 2, "BTCLI001")]
    assert findings[0].severity == "breaking"
    assert "#898" in findings[0].message


def test_legacy_max_uids_references(tmp_path):
    _write(tmp_path, "hparams.bash", (
        "btcli sudo set --netuid 1 --param max_uids --value 256\n"
        "btcli sudo set --max-uids 256\n"
        "btcli sudo set --param max_allowed_uids --value 256\n"
        "MAX_UIDS_LIMIT=4\n"
    ))
    findings = scan_scripts_for_btcli(tmp_path)
    assert _keys(findings) == [("hparams.bash", 1, "BTCLI002"), ("hparams.bash", 2, "BTCLI002")]
    assert "max_allowed_uids" in findings[0].migration_hint


def test_stake_remove_all(tmp_path):
    _write(tmp_path, "unstake.sh", (
        "btcli stake remove --all --wallet.name w\n"
        "btcli st remove --netuid 1 --all\n"
        "btcli stake remove --all-hotkeys --amount 1\n"
        "btcli stake add --all\n"
        "btcli stake remove --amount 1\n"
    ))
    findings = scan_scripts_for_btcli(tmp_path)
    assert _keys(findings) == [("unstake.sh", 1, "BTCLI003"), ("unstake.sh", 2, "BTCLI003")]
    assert "#1021" in findings[0].message


def test_deprecated_subtensor_network_flags(tmp_path):
    _write(tmp_path, ".github/workflows/ci.yml", (
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: btcli wallet overview --subtensor.network finney\n"
        "      - run: btcli wallet overview --subtensor.chain_endpoint ws://x:9944\n"
        "      - run: btcli wallet overview --network finney\n"
    ))
    findings = scan_scripts_for_btcli(tmp_path)
    assert _keys(findings) == [
        (".github/workflows/ci.yml", 4, "BTCLI004"),
        (".github/workflows/ci.yml", 5, "BTCLI004"),
    ]
    assert "--network" in findings[0].migration_hint


def test_only_supported_file_types_are_scanned(tmp_path):
    legacy = "btcli stake remove --all --subtensor.network finney\n"
    for name in ("a.sh", "b.bash", "c.yml", "d.yaml", "Makefile", "sub/Makefile"):
        _write(tmp_path, name, legacy)
    for name in ("e.py", "f.txt", "g.md", "Makefile.bak", "sh"):
        _write(tmp_path, name, legacy)
    relpaths = sorted({f.relpath for f in scan_scripts_for_btcli(tmp_path)})
    assert relpaths == ["Makefile", "a.sh", "b.bash", "c.yml", "d.yaml", "sub/Makefile"]


def test_multiple_rules_on_one_line_and_continuations(tmp_path):
    _write(tmp_path, "Makefile", (
        "unstake:\n"
        "\tbtcli stake remove \\\n"
        "\t  --subtensor.network finney \\\n"
        "\t  --all\n"
        "\tbtcli sudo set --param max_uids --announce-only\n"
    ))
    assert _keys(scan_scripts_for_btcli(tmp_path)) == [
        ("Makefile", 2, "BTCLI003"),
        ("Makefile", 2, "BTCLI004"),
        ("Makefile", 5, "BTCLI001"),
        ("Makefile", 5, "BTCLI002"),
    ]


def test_comments_and_clean_scripts_have_no_findings(tmp_path):
    _write(tmp_path, "clean.sh", (
        "#!/usr/bin/env bash\n"
        "# btcli stake remove --all used to crash (#1021)\n"
        "  # btcli wallet overview --subtensor.network finney\n"
        "btcli wallet overview --network finney\n"
        "btcli stake remove --netuid 1 --amount 0.5\n"
    ))
    assert scan_scripts_for_btcli(tmp_path) == []


def test_empty_root_and_empty_files(tmp_path):
    assert scan_scripts_for_btcli(tmp_path) == []
    _write(tmp_path, "empty.sh", "")
    _write(tmp_path, "blank.yml", "\n\n   \n")
    _write(tmp_path, "dangling.sh", "btcli stake remove --all \\")
    assert _keys(scan_scripts_for_btcli(tmp_path)) == [("dangling.sh", 1, "BTCLI003")]


def test_missing_or_file_root_returns_empty(tmp_path):
    assert scan_scripts_for_btcli(tmp_path / "missing") == []
    file_root = _write(tmp_path, "x.sh", "btcli stake remove --all\n")
    assert scan_scripts_for_btcli(file_root) == []


def test_accepts_string_root(tmp_path):
    _write(tmp_path, "a.sh", "btcli stake remove --all\n")
    assert _keys(scan_scripts_for_btcli(str(tmp_path))) == [("a.sh", 1, "BTCLI003")]


def test_binary_and_non_utf8_files(tmp_path):
    (tmp_path / "binary.sh").write_bytes(b"btcli stake remove --all\x00\n")
    (tmp_path / "latin1.sh").write_bytes(b"echo '\xff'\nbtcli stake remove --all\n")
    assert _keys(scan_scripts_for_btcli(tmp_path)) == [("latin1.sh", 2, "BTCLI003")]


def test_findings_do_not_leak_script_contents(tmp_path):
    secret = "s3cr3t-mnemonic-words"
    _write(tmp_path, "a.sh", f"PASSWORD={secret} btcli stake remove --all --password {secret}\n")
    findings = scan_scripts_for_btcli(tmp_path)
    assert len(findings) == 1
    assert all(secret not in str(value) for f in findings for value in vars(f).values())
    assert secret not in repr(findings)


def test_skipped_directories(tmp_path):
    for skipped in (".git", ".venv", "__pycache__", "node_modules"):
        _write(tmp_path, f"{skipped}/legacy.sh", "btcli stake remove --all\n")
    _write(tmp_path, "scripts/legacy.sh", "btcli stake remove --all\n")
    assert _keys(scan_scripts_for_btcli(tmp_path)) == [("scripts/legacy.sh", 1, "BTCLI003")]


def test_symlinks_outside_root_are_not_followed(tmp_path):
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    _write(outside, "evil.sh", "btcli stake remove --all\n")
    _write(root, "inside.sh", "echo ok\n")
    try:
        os.symlink(outside / "evil.sh", root / "link.sh")
        os.symlink(outside, root / "linkdir", target_is_directory=True)
        os.symlink(root / "nowhere.sh", root / "broken.sh")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    assert scan_scripts_for_btcli(root) == []


def test_findings_are_sorted_deterministically(tmp_path):
    _write(tmp_path, "b.sh", "btcli sudo set --param max_uids\nbtcli stake remove --all\n")
    _write(tmp_path, "a/z.yaml", (
        "run: btcli stake remove --all --subtensor.network finney --announce-only\n"
        "run: btcli sudo set --param max_uids\n"
    ))
    first = scan_scripts_for_btcli(tmp_path)
    assert _keys(first) == [
        ("a/z.yaml", 1, "BTCLI001"),
        ("a/z.yaml", 1, "BTCLI003"),
        ("a/z.yaml", 1, "BTCLI004"),
        ("a/z.yaml", 2, "BTCLI002"),
        ("b.sh", 1, "BTCLI002"),
        ("b.sh", 2, "BTCLI003"),
    ]
    assert first == scan_scripts_for_btcli(tmp_path)
    assert all(isinstance(f, BtcliFinding) for f in first)
