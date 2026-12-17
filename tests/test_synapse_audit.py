import os
from pathlib import Path

import pytest

from subnet_upgrade_radar.synapse_audit import SynapseFinding, audit_synapse_tree


def _write(root: Path, relpath: str, source: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _keys(findings):
    return [(f.relpath, f.line, f.rule_id, f.symbol) for f in findings]


def test_synapse_finding_is_frozen():
    finding = SynapseFinding("SYN001", "breaking", "a.py", 1, "X", "msg", "fix")
    with pytest.raises(AttributeError):
        finding.line = 2  # type: ignore[misc]


def test_missing_and_empty_required_hash_fields(tmp_path):
    _write(tmp_path, "protocol.py", (
        "import bittensor as bt\n"
        "from typing import ClassVar\n"
        "class Missing(bt.Synapse):\n"
        "    prompt: str = ''\n"
        "class EmptyList(Synapse):\n"
        "    required_hash_fields = []\n"
        "class EmptyTuple(bt.Synapse):\n"
        "    required_hash_fields: ClassVar[tuple[str, ...]] = ()\n"
        "class NoneValue(bt.Synapse):\n"
        "    required_hash_fields = None\n"
        "class EmptyFactory(bt.Synapse):\n"
        "    required_hash_fields = list()\n"
        "class EmptyField(bt.Synapse):\n"
        "    required_hash_fields: list[str] = pydantic.Field(default_factory=list)\n"
        "class AnnotatedOnly(bt.Synapse):\n"
        "    required_hash_fields: list[str]\n"
        "class Good(bt.Synapse):\n"
        "    required_hash_fields = ('prompt',)\n"
        "class GoodField(bt.Synapse):\n"
        "    required_hash_fields: list[str] = pydantic.Field(['prompt'])\n"
        "class NotASynapse(object):\n"
        "    pass\n"
    ))
    assert _keys(audit_synapse_tree(tmp_path)) == [
        ("protocol.py", 3, "SYN001", "Missing"),
        ("protocol.py", 5, "SYN001", "EmptyList"),
        ("protocol.py", 7, "SYN001", "EmptyTuple"),
        ("protocol.py", 9, "SYN001", "NoneValue"),
        ("protocol.py", 11, "SYN001", "EmptyFactory"),
        ("protocol.py", 13, "SYN001", "EmptyField"),
        ("protocol.py", 15, "SYN001", "AnnotatedOnly"),
    ]


def test_local_synapse_inheritance(tmp_path):
    _write(tmp_path, "proto.py", (
        "class Base(bt.Synapse):\n"
        "    required_hash_fields = ['a']\n"
        "class Child(Base):\n"
        "    b: int = 0\n"
        "class Override(Base):\n"
        "    required_hash_fields = []\n"
        "class Bare(bt.Synapse):\n"
        "    pass\n"
        "class BareChild(Bare):\n"
        "    pass\n"
        "class FixedChild(Bare):\n"
        "    required_hash_fields = ['x']\n"
    ))
    assert _keys(audit_synapse_tree(tmp_path)) == [
        ("proto.py", 5, "SYN001", "Override"),
        ("proto.py", 7, "SYN001", "Bare"),
        ("proto.py", 9, "SYN001", "BareChild"),
    ]


def test_plaintext_http_endpoints(tmp_path):
    _write(tmp_path, "net.py", (
        "axon = bt.axon(wallet=w, external_ip='http://1.2.3.4')\n"
        "d = bt.Dendrite(endpoint='HTTP://example.com')\n"
        "config.axon.external_ip = 'http://user:secret@host'\n"
        "dendrite_url: str = f'http://{host}:8091'\n"
        "safe = bt.axon(external_ip='https://1.2.3.4')\n"
        "other = requests.get('http://example.com')\n"
        "config.axon.port = 8091\n"
    ))
    findings = audit_synapse_tree(tmp_path)
    assert _keys(findings) == [
        ("net.py", 1, "SYN002", "axon"),
        ("net.py", 2, "SYN002", "Dendrite"),
        ("net.py", 3, "SYN002", "external_ip"),
        ("net.py", 4, "SYN002", "dendrite_url"),
    ]
    assert all(f.severity == "breaking" for f in findings)
    assert "3406" in findings[0].message


def test_findings_do_not_leak_url_secrets(tmp_path):
    _write(tmp_path, "secret.py", "axon = bt.axon(external_ip='http://admin:hunter2@host')\n")
    (finding,) = audit_synapse_tree(tmp_path)
    assert "hunter2" not in repr(finding)
    assert "admin" not in repr(finding)


def test_axon_attach_without_verify_fn(tmp_path):
    _write(tmp_path, "miner.py", (
        "axon.attach(forward_fn=forward)\n"
        "self.axon.attach(forward, blacklist, priority)\n"
        "self.axon.attach(forward_fn=forward, verify_fn=None)\n"
        "self.axon.attach(forward_fn=forward, verify_fn=verify)\n"
        "self.axon.attach(forward, blacklist, priority, verify)\n"
        "self.axon.attach(forward, **handlers)\n"
        "router.attach(forward)\n"
    ))
    findings = audit_synapse_tree(tmp_path)
    assert _keys(findings) == [
        ("miner.py", 1, "SYN003", "attach"),
        ("miner.py", 2, "SYN003", "attach"),
        ("miner.py", 3, "SYN003", "attach"),
    ]
    assert findings[0].severity == "warning"


def test_unverified_dendrite_response_handlers(tmp_path):
    _write(tmp_path, "validator.py", (
        "async def unchecked(self, axons, synapse):\n"
        "    responses = await self.dendrite(axons=axons, synapse=synapse)\n"
        "    return [r.output for r in responses]\n"
        "async def checked(self, axons, synapse):\n"
        "    responses = await self.dendrite(axons=axons, synapse=synapse)\n"
        "    return [r.output for r in responses if r.is_success]\n"
        "def query_unchecked(dendrite, axons, synapse):\n"
        "    return dendrite.query(axons, synapse)\n"
        "def status_checked(dendrite, axons, synapse):\n"
        "    out = dendrite.query(axons, synapse)\n"
        "    return [r for r in out if r.dendrite.status_code == 200]\n"
        "def build(wallet):\n"
        "    return bt.dendrite(wallet=wallet)\n"
        "def outer(dendrite, axons, s):\n"
        "    def inner():\n"
        "        return dendrite.query(axons, s)\n"
        "    return inner\n"
    ))
    assert _keys(audit_synapse_tree(tmp_path)) == [
        ("validator.py", 2, "SYN004", "unchecked"),
        ("validator.py", 8, "SYN004", "query_unchecked"),
        ("validator.py", 16, "SYN004", "inner"),
    ]


def test_clean_module_has_no_findings(tmp_path):
    _write(tmp_path, "clean.py", (
        "class Ping(bt.Synapse):\n"
        "    required_hash_fields = ('value',)\n"
        "axon = bt.axon(external_ip='https://1.2.3.4')\n"
        "axon.attach(forward_fn=f, verify_fn=v)\n"
    ))
    assert audit_synapse_tree(tmp_path) == []


def test_empty_missing_and_file_roots(tmp_path):
    assert audit_synapse_tree(tmp_path) == []
    assert audit_synapse_tree(tmp_path / "does-not-exist") == []
    file_root = _write(tmp_path, "single.py", "class A(Synapse):\n    pass\n")
    assert audit_synapse_tree(file_root) == []


def test_malformed_files_are_skipped(tmp_path):
    _write(tmp_path, "broken.py", "class Oops(Synapse:\n")
    (tmp_path / "binary.py").write_bytes(b"\xff\xfe\x00 not utf-8")
    (tmp_path / "nul.py").write_bytes(b"x = 1\x00\n")
    _write(tmp_path, "empty.py", "")
    _write(tmp_path, "notes.txt", "class A(Synapse): pass\n")
    _write(tmp_path, "ok.py", "class A(Synapse):\n    pass\n")
    assert _keys(audit_synapse_tree(tmp_path)) == [("ok.py", 1, "SYN001", "A")]


def test_skips_vendor_dirs_and_accepts_str_root(tmp_path):
    _write(tmp_path, ".venv/lib/proto.py", "class A(Synapse):\n    pass\n")
    _write(tmp_path, "__pycache__/proto.py", "class A(Synapse):\n    pass\n")
    _write(tmp_path, "pkg/proto.py", "class A(Synapse):\n    pass\n")
    assert _keys(audit_synapse_tree(str(tmp_path))) == [("pkg/proto.py", 1, "SYN001", "A")]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_symlink_outside_root_is_ignored(tmp_path):
    outside = tmp_path / "outside"
    root = tmp_path / "root"
    _write(outside, "evil.py", "class A(Synapse):\n    pass\n")
    root.mkdir()
    try:
        os.symlink(outside / "evil.py", root / "link.py")
    except OSError:
        pytest.skip("cannot create symlink")
    assert audit_synapse_tree(root) == []


def test_output_is_sorted_and_deterministic(tmp_path):
    _write(tmp_path, "b.py", "axon.attach(forward)\nclass A(Synapse):\n    pass\n")
    _write(tmp_path, "a/z.py", "x = bt.axon(external_ip='http://h')\n")
    _write(tmp_path, "a.py", (
        "class S(Synapse): required_hash_fields = []\n"
        "d = bt.dendrite(url='http://h')\n"
    ))
    first = audit_synapse_tree(tmp_path)
    assert first == audit_synapse_tree(tmp_path)
    assert _keys(first) == [
        ("a.py", 1, "SYN001", "S"),
        ("a.py", 2, "SYN002", "dendrite"),
        ("a/z.py", 1, "SYN002", "axon"),
        ("b.py", 1, "SYN003", "attach"),
        ("b.py", 2, "SYN001", "A"),
    ]
    assert all(isinstance(f, SynapseFinding) for f in first)
    assert all(isinstance(f.line, int) and f.line > 0 for f in first)
