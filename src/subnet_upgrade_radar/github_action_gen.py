"""Generate a GitHub Actions workflow that runs the upgrade radar (stdlib only).

The generated workflow is deterministic, pins every third-party action to a full
commit SHA, and grants the job only ``contents: read``. It runs
``subnet-upgrade-radar scan`` over the repository and, when both runtime
snapshots are committed, ``subnet-upgrade-radar diff`` between them.
"""
from __future__ import annotations

import re

__all__ = [
    "AFTER_SNAPSHOT_PATH",
    "BEFORE_SNAPSHOT_PATH",
    "PINNED_ACTIONS",
    "generate_upgrade_radar_workflow",
]

# Full commit SHAs; the trailing comment in the workflow records the release tag.
PINNED_ACTIONS: dict[str, tuple[str, str]] = {
    "actions/checkout": ("11bd71901bbe5b1630ceea73d27597364c9af683", "v4.2.2"),
    "actions/setup-python": ("0b93645e9fea7318ecaed2b359559ac225c90a2b", "v5.3.0"),
}

BEFORE_SNAPSHOT_PATH = ".upgrade-radar/current.json"
AFTER_SNAPSHOT_PATH = ".upgrade-radar/target.json"

_PYTHON_VERSION_RE = re.compile(r"3\.(?:[0-9]|[1-9][0-9])")
_SCAN_ROOT_RE = re.compile(r"[A-Za-z0-9._/-]+")
_CRON_FIELD_RE = re.compile(r"[A-Za-z0-9*/,-]+")


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _validate_python_version(value: object) -> str:
    version = _require_str("python_version", value)
    if not _PYTHON_VERSION_RE.fullmatch(version):
        raise ValueError(f"python_version must look like '3.12', got {version!r}")
    return version


def _validate_scan_root(value: object) -> str:
    root = _require_str("scan_root", value)
    if not _SCAN_ROOT_RE.fullmatch(root):
        raise ValueError(
            "scan_root must be a non-empty relative path of letters, digits, '.', '_', '-' or '/'"
        )
    if root.startswith("/") or ".." in root.split("/") or root.startswith("-"):
        raise ValueError(f"scan_root must stay inside the repository, got {root!r}")
    return root


def _validate_schedule_cron(value: object) -> str:
    cron = _require_str("schedule_cron", value)
    fields = cron.split()
    if len(fields) != 5 or " ".join(fields) != cron:
        raise ValueError(f"schedule_cron must have five space-separated fields, got {cron!r}")
    if not all(_CRON_FIELD_RE.fullmatch(field) for field in fields):
        raise ValueError(f"schedule_cron contains unsupported characters: {cron!r}")
    return cron


def _uses(action: str) -> str:
    sha, tag = PINNED_ACTIONS[action]
    return f"{action}@{sha} # {tag}"


def _radar_command(arguments: str, fail_on_breaking: bool) -> str:
    command = f"python -m subnet_upgrade_radar.cli {arguments}"
    # The CLI exits 2 on breaking findings and 1 on input errors; only tolerate 2.
    return command if fail_on_breaking else f"{command} || test $? -eq 2"


def generate_upgrade_radar_workflow(
    *,
    python_version: str = "3.12",
    scan_root: str = ".",
    schedule_cron: str = "0 6 * * *",
    fail_on_breaking: bool = True,
) -> str:
    """Return the YAML text of a GitHub Actions upgrade-radar workflow.

    Args:
        python_version: CPython ``3.N`` version installed by ``actions/setup-python``.
        scan_root: Repository-relative directory passed to ``scan --root``.
        schedule_cron: Five-field cron expression for the scheduled trigger.
        fail_on_breaking: When ``False``, breaking findings (exit code 2) do not
            fail the job; input errors (exit code 1) still do.

    Returns:
        The workflow as a newline-terminated YAML string. Identical inputs always
        produce identical output.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an argument is malformed or could inject YAML or shell syntax.
    """
    python_version = _validate_python_version(python_version)
    scan_root = _validate_scan_root(scan_root)
    schedule_cron = _validate_schedule_cron(schedule_cron)
    if not isinstance(fail_on_breaking, bool):
        raise TypeError(f"fail_on_breaking must be a bool, got {type(fail_on_breaking).__name__}")

    scan = _radar_command(f"scan --root '{scan_root}' --format markdown", fail_on_breaking)
    diff = _radar_command(
        f"diff --before {BEFORE_SNAPSHOT_PATH} --after {AFTER_SNAPSHOT_PATH} --format markdown",
        fail_on_breaking,
    )
    lines = [
        "name: subnet-upgrade-radar",
        "",
        "on:",
        "  schedule:",
        f"    - cron: '{schedule_cron}'",
        "  workflow_dispatch:",
        "  pull_request:",
        "",
        "permissions:",
        "  contents: read",
        "",
        "concurrency:",
        "  group: subnet-upgrade-radar-${{ github.ref }}",
        "  cancel-in-progress: true",
        "",
        "jobs:",
        "  radar:",
        "    runs-on: ubuntu-latest",
        "    timeout-minutes: 15",
        "    permissions:",
        "      contents: read",
        "    steps:",
        "      - name: Check out repository",
        f"        uses: {_uses('actions/checkout')}",
        "        with:",
        "          persist-credentials: false",
        "      - name: Set up Python",
        f"        uses: {_uses('actions/setup-python')}",
        "        with:",
        f"          python-version: '{python_version}'",
        "      - name: Install subnet-upgrade-radar",
        "        run: python -m pip install --disable-pip-version-check --no-deps .",
        "      - name: Scan for legacy SDK usage",
        f"        run: {scan}",
        "      - name: Diff runtime metadata snapshots",
        f"        if: hashFiles('{BEFORE_SNAPSHOT_PATH}') != '' && hashFiles('{AFTER_SNAPSHOT_PATH}') != ''",
        f"        run: {diff}",
    ]
    return "\n".join(lines) + "\n"
