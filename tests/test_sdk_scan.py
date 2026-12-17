import os
from pathlib import Path

import pytest

from subnet_upgrade_radar.sdk_scan import SdkFinding, scan_python_tree


def _write(root: Path, relpath: str, source: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _keys(findings):
    return [(f.relpath, f.line, f.rule_id) for f in findings]


def test_sdk_finding_is_frozen():
    finding = SdkFinding("SDK001", "breaking", "a.py", 1, "msg", "hint")
    with pytest.raises(AttributeError):
        finding.line = 2  # type: ignore[misc]


def test_legacy_emission_weights_call_and_string(tmp_path):
    _write(tmp_path, "emission.py", (
        "subtensor.sudo_set_subnet_emission_weights(netuid=1, weights=[1])\n"
        "call = substrate.compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights', {})\n"
        "ok = substrate.compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights_v2', {})\n"
    ))
    findings = scan_python_tree(tmp_path)
    assert _keys(findings) == [("emission.py", 1, "SDK001"), ("emission.py", 2, "SDK001")]
    assert findings[0].severity == "breaking"
    assert "v2" in findings[0].migration_hint


def test_legacy_owner_cut_queries(tmp_path):
    _write(tmp_path, "owner.py", (
        "a = substrate.query('SubtensorModule', 'OwnerCutEnabled')\n"
        "b = substrate.query('SubtensorModule', 'SubnetOwnerCut', [1])\n"
        "c = api.query.subtensorModule.SubnetOwnerCut(1)\n"
    ))
    assert _keys(scan_python_tree(tmp_path)) == [
        ("owner.py", 1, "SDK002"),
        ("owner.py", 2, "SDK002"),
        ("owner.py", 3, "SDK002"),
    ]


def test_legacy_u16_emission_scaling(tmp_path):
    _write(tmp_path, "scale.py", (
        "DENOM = 65535 * 2\n"
        "DENOM2 = 2 * 65535\n"
        "scaled = [w * 65535 for w in emission_weights]\n"
        "normalized = emission_weight / 65535\n"
        "unrelated = uid_weight / 65535\n"
    ))
    assert _keys(scan_python_tree(tmp_path)) == [
        ("scale.py", 1, "SDK003"),
        ("scale.py", 2, "SDK003"),
        ("scale.py", 4, "SDK003"),
    ]


def test_deprecated_positional_set_weights(tmp_path):
    _write(tmp_path, "weights.py", (
        "subtensor.set_weights(wallet, 1, uids, weights)\n"
        "self.subtensor.set_weights(wallet, netuid=1, uids=uids, weights=weights)\n"
        "subtensor.set_weights(wallet=wallet, netuid=1, uids=uids, weights=weights)\n"
        "other.set_weights(wallet, 1, uids, weights)\n"
    ))
    findings = scan_python_tree(tmp_path)
    assert _keys(findings) == [("weights.py", 1, "SDK004"), ("weights.py", 2, "SDK004")]
    assert "keyword" in findings[0].migration_hint


def test_clean_modern_file_has_no_findings(tmp_path):
    _write(tmp_path, "modern.py", (
        "import bittensor as bt\n"
        "subtensor = bt.Subtensor(network='finney')\n"
        "subtensor.set_weights(wallet=wallet, netuid=1, uids=[0], weights=[1.0])\n"
        "call = substrate.compose_call('SubtensorModule', 'sudo_set_subnet_emission_weights_v2', {})\n"
        "U64_MAX = 2**64 - 1\n"
    ))
    assert scan_python_tree(tmp_path) == []


def test_syntax_error_and_non_utf8_files_are_skipped(tmp_path):
    _write(tmp_path, "broken.py", "def oops(:\n    sudo_set_subnet_emission_weights()\n")
    (tmp_path / "latin1.py").write_bytes(b"x = '\xff'\nsudo_set_subnet_emission_weights()\n")
    (tmp_path / "nul.py").write_bytes(b"x = 1\x00\n")
    _write(tmp_path, "good.py", "sudo_set_subnet_emission_weights()\n")
    assert _keys(scan_python_tree(tmp_path)) == [("good.py", 1, "SDK001")]


def test_skipped_directories(tmp_path):
    for skipped in (".git", ".venv", "__pycache__"):
        _write(tmp_path, f"{skipped}/legacy.py", "sudo_set_subnet_emission_weights()\n")
    _write(tmp_path, "pkg/legacy.py", "sudo_set_subnet_emission_weights()\n")
    assert _keys(scan_python_tree(tmp_path)) == [("pkg/legacy.py", 1, "SDK001")]


def test_symlinks_outside_root_are_not_followed(tmp_path):
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    _write(outside, "evil.py", "sudo_set_subnet_emission_weights()\n")
    _write(root, "inside.py", "x = 1\n")
    try:
        os.symlink(outside / "evil.py", root / "link.py")
        os.symlink(outside, root / "linkdir", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    assert scan_python_tree(root) == []


def test_findings_are_sorted_deterministically(tmp_path):
    _write(tmp_path, "b.py", "DENOM = 65535 * 2\nsudo_set_subnet_emission_weights()\n")
    _write(tmp_path, "a/z.py", (
        "subtensor.set_weights(w, 1, u, x); substrate.query('M', 'SubnetOwnerCut')\n"
        "sudo_set_subnet_emission_weights()\n"
    ))
    first = scan_python_tree(tmp_path)
    assert _keys(first) == [
        ("a/z.py", 1, "SDK002"),
        ("a/z.py", 1, "SDK004"),
        ("a/z.py", 2, "SDK001"),
        ("b.py", 1, "SDK003"),
        ("b.py", 2, "SDK001"),
    ]
    assert first == scan_python_tree(tmp_path)
