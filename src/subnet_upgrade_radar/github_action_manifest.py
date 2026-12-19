"""Render and validate the ``heroncovelabs/subnet-upgrade-radar`` GitHub Action (stdlib only).

Two artefacts are produced:

* ``action.yml`` -- a composite action that installs the radar from the action
  checkout and runs ``scan`` (and, when both snapshots are given, ``diff``).
* a workflow snippet that consumes the action from another repository.

Rendering is deterministic. The validators are line-based structural checks
for the subset of YAML emitted here (no third-party YAML parser): they report
problems as a list of messages and never raise on malformed text.
"""
from __future__ import annotations

import re

from subnet_upgrade_radar.github_action_gen import PINNED_ACTIONS

__all__ = [
    "ACTION_INPUTS",
    "ACTION_REPOSITORY",
    "render_action_yml",
    "render_workflow_snippet",
    "validate_action_yml",
    "validate_workflow_snippet",
]

ACTION_REPOSITORY = "heroncovelabs/subnet-upgrade-radar"
ACTION_INPUTS = ("python-version", "scan-root", "before", "after", "fail-on-breaking")

_PYTHON_VERSION_RE = re.compile(r"3\.(?:[0-9]|[1-9][0-9])")
_PATH_RE = re.compile(r"[A-Za-z0-9._/-]+")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_TAG_RE = re.compile(r"v[0-9]+(?:\.[0-9]+){0,2}")
_USES_RE = re.compile(r"uses: (?P<action>[^@\s]+)@(?P<ref>\S+)(?: # \S+)?")
_TOP_LEVEL_KEY_RE = re.compile(r"(?P<key>[A-Za-z_-]+):")
_INPUT_REF_RE = re.compile(r"\$\{\{\s*inputs\.([A-Za-z0-9_-]+)\s*\}\}")

_ACTION_KEYS = ("name", "description", "inputs", "runs")
_WORKFLOW_KEYS = ("name", "on", "permissions", "jobs")

Line = tuple[int, str]


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _validate_python_version(value: object) -> str:
    version = _require_str("python_version", value)
    if not _PYTHON_VERSION_RE.fullmatch(version):
        raise ValueError(f"python_version must look like '3.12', got {version!r}")
    return version


def _validate_path(name: str, value: object) -> str:
    path = _require_str(name, value)
    if not _PATH_RE.fullmatch(path):
        raise ValueError(f"{name} must be a non-empty relative path of letters, digits, '.', '_', '-' or '/'")
    if path.startswith(("/", "-")) or ".." in path.split("/"):
        raise ValueError(f"{name} must stay inside the repository, got {path!r}")
    return path


def _validate_ref(value: object) -> str:
    ref = _require_str("ref", value)
    if not (_SHA_RE.fullmatch(ref) or _TAG_RE.fullmatch(ref)):
        raise ValueError(f"ref must be a 40-char lowercase commit SHA or a tag like 'v1.2.3', got {ref!r}")
    return ref


def _uses(action: str) -> str:
    sha, tag = PINNED_ACTIONS[action]
    return f"{action}@{sha} # {tag}"


def _radar_step(name: str, command: str, env: dict[str, str], condition: str | None = None) -> list[str]:
    # Inputs reach the shell only through env vars, never via ${{ }} in the script.
    lines = [f"    - name: {name}"]
    if condition is not None:
        lines.append(f"      if: {condition}")
    lines += ["      shell: bash", "      env:"]
    lines += [f"        {key}: ${{{{ inputs.{input_name} }}}}" for key, input_name in env.items()]
    lines += [
        "      run: |",
        "        status=0",
        f"        python -m subnet_upgrade_radar.cli {command} --format markdown || status=$?",
        # The CLI exits 2 on breaking findings and 1 on input errors; only 2 may be tolerated.
        '        if [ "$status" -eq 2 ] && [ "$RADAR_FAIL_ON_BREAKING" != "true" ]; then status=0; fi',
        '        exit "$status"',
    ]
    return lines


def render_action_yml(*, python_version: str = "3.12") -> str:
    """Return the ``action.yml`` text of the composite radar action.

    Args:
        python_version: Default CPython ``3.N`` version of the ``python-version`` input.

    Raises:
        TypeError: If ``python_version`` is not a str.
        ValueError: If ``python_version`` is malformed.
    """
    python_version = _validate_python_version(python_version)
    lines = [
        "name: subnet-upgrade-radar",
        "description: Diff Bittensor Finney runtime metadata and scan subnet code for legacy SDK usage.",
        "author: heroncovelabs",
        "branding:",
        "  icon: radio",
        "  color: blue",
        "inputs:",
        "  python-version:",
        "    description: CPython version used to run the radar.",
        "    required: false",
        f"    default: '{python_version}'",
        "  scan-root:",
        "    description: Repository-relative directory scanned for legacy SDK usage.",
        "    required: false",
        "    default: '.'",
        "  before:",
        "    description: Current runtime snapshot (JSON); the diff runs only when before and after are set.",
        "    required: false",
        "    default: ''",
        "  after:",
        "    description: Target runtime snapshot (JSON); the diff runs only when before and after are set.",
        "    required: false",
        "    default: ''",
        "  fail-on-breaking:",
        "    description: Fail the step when breaking findings are reported.",
        "    required: false",
        "    default: 'true'",
        "runs:",
        "  using: composite",
        "  steps:",
        "    - name: Set up Python",
        f"      uses: {_uses('actions/setup-python')}",
        "      with:",
        "        python-version: ${{ inputs.python-version }}",
        "    - name: Install subnet-upgrade-radar",
        "      shell: bash",
        '      run: python -m pip install --disable-pip-version-check --no-deps "$GITHUB_ACTION_PATH"',
        *_radar_step(
            "Scan for legacy SDK usage",
            'scan --root "$RADAR_SCAN_ROOT"',
            {"RADAR_SCAN_ROOT": "scan-root", "RADAR_FAIL_ON_BREAKING": "fail-on-breaking"},
        ),
        *_radar_step(
            "Diff runtime metadata snapshots",
            'diff --before "$RADAR_BEFORE" --after "$RADAR_AFTER"',
            {
                "RADAR_BEFORE": "before",
                "RADAR_AFTER": "after",
                "RADAR_FAIL_ON_BREAKING": "fail-on-breaking",
            },
            condition="inputs.before != '' && inputs.after != ''",
        ),
    ]
    return "\n".join(lines) + "\n"


def render_workflow_snippet(
    *,
    ref: str,
    python_version: str = "3.12",
    scan_root: str = ".",
    before: str | None = None,
    after: str | None = None,
    fail_on_breaking: bool = True,
) -> str:
    """Return a workflow that runs ``heroncovelabs/subnet-upgrade-radar@<ref>``.

    Args:
        ref: Full commit SHA or release tag (``vN``, ``vN.N`` or ``vN.N.N``) of the action.
        python_version: CPython ``3.N`` version passed to the action.
        scan_root: Repository-relative directory to scan.
        before: Optional current runtime snapshot path; requires ``after``.
        after: Optional target runtime snapshot path; requires ``before``.
        fail_on_breaking: Whether breaking findings fail the job.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an argument is malformed, or only one snapshot path is given.
    """
    ref = _validate_ref(ref)
    python_version = _validate_python_version(python_version)
    scan_root = _validate_path("scan_root", scan_root)
    if not isinstance(fail_on_breaking, bool):
        raise TypeError(f"fail_on_breaking must be a bool, got {type(fail_on_breaking).__name__}")
    if (before is None) != (after is None):
        raise ValueError("before and after must be given together")

    with_lines = [
        f"          python-version: '{python_version}'",
        f"          scan-root: '{scan_root}'",
    ]
    if before is not None:
        with_lines += [
            f"          before: '{_validate_path('before', before)}'",
            f"          after: '{_validate_path('after', after)}'",
        ]
    with_lines.append(f"          fail-on-breaking: '{str(fail_on_breaking).lower()}'")
    lines = [
        "name: subnet-upgrade-radar",
        "",
        "on:",
        "  pull_request:",
        "  workflow_dispatch:",
        "",
        "permissions:",
        "  contents: read",
        "",
        "jobs:",
        "  radar:",
        "    runs-on: ubuntu-latest",
        "    timeout-minutes: 15",
        "    steps:",
        "      - name: Check out repository",
        f"        uses: {_uses('actions/checkout')}",
        "        with:",
        "          persist-credentials: false",
        "      - name: Run subnet-upgrade-radar",
        f"        uses: {ACTION_REPOSITORY}@{ref}",
        "        with:",
        *with_lines,
    ]
    return "\n".join(lines) + "\n"


def _parse_lines(text: str) -> list[Line]:
    """Return ``(indent, content)`` for every non-blank line."""
    parsed = []
    for line in text.splitlines():
        content = line.lstrip(" ")
        if content:
            parsed.append((len(line) - len(content), content.rstrip()))
    return parsed


def _children(lines: list[Line], index: int) -> list[Line]:
    """Return the lines nested under the key at ``lines[index]``."""
    depth = lines[index][0]
    block = []
    for line in lines[index + 1 :]:
        if line[0] <= depth:
            break
        block.append(line)
    return block


def _steps(lines: list[Line]) -> list[list[Line]]:
    """Split every ``steps:`` sequence into steps, re-indenting each step's keys to 0."""
    steps: list[list[Line]] = []
    for index, (_, content) in enumerate(lines):
        if content != "steps:":
            continue
        block = _children(lines, index)
        item_depth = block[0][0] if block else 0
        for depth, item in block:
            if depth == item_depth and item.startswith("- "):
                steps.append([(0, item[2:])])
            elif steps:
                steps[-1].append((depth - item_depth - 2, item))
    return steps


def _step_value(step: list[Line], key: str) -> str | None:
    for depth, content in step:
        if depth == 0 and content.startswith(f"{key}:"):
            return content[len(key) + 1 :].strip()
    return None


def _step_block(step: list[Line], key: str) -> list[Line]:
    for index, (depth, content) in enumerate(step):
        if depth == 0 and content.startswith(f"{key}:"):
            return _children(step, index)
    return []


def _common_errors(text: object, required_keys: tuple[str, ...]) -> tuple[list[Line], list[str]]:
    if not isinstance(text, str) or not text.strip():
        return [], ["document must be a non-empty string"]
    errors = []
    if "\t" in text:
        errors.append("document must not contain tab characters")
    if not text.endswith("\n"):
        errors.append("document must end with a newline")
    lines = _parse_lines(text)
    top_level = {
        match.group("key")
        for depth, content in lines
        if depth == 0 and (match := _TOP_LEVEL_KEY_RE.match(content))
    }
    errors += [f"missing top-level key {key!r}" for key in required_keys if key not in top_level]
    return lines, errors


def _step_errors(steps: list[list[Line]], tag_allowed_for: str | None = None) -> list[str]:
    """Check ``uses`` pinning and ``run`` script injection; ``tag_allowed_for`` may use a release tag."""
    errors = []
    for number, step in enumerate(steps, start=1):
        uses = _step_value(step, "uses")
        if uses is not None:
            match = _USES_RE.fullmatch(f"uses: {uses}")
            if match is None:
                errors.append(f"step {number}: uses must be 'owner/repo@ref'")
            elif match.group("action") == tag_allowed_for:
                if not (_SHA_RE.fullmatch(match.group("ref")) or _TAG_RE.fullmatch(match.group("ref"))):
                    errors.append(f"step {number}: {tag_allowed_for} must use a commit SHA or release tag")
            elif not _SHA_RE.fullmatch(match.group("ref")):
                errors.append(f"step {number}: {match.group('action')} must be pinned to a full commit SHA")
        run = _step_value(step, "run")
        if run is not None:
            script = [run] + [content for _, content in _step_block(step, "run")]
            if any("${{" in line for line in script):
                errors.append(f"step {number}: run script must not interpolate ${{{{ }}}} expressions")
    return errors


def validate_action_yml(text: object) -> list[str]:
    """Return structural problems found in an ``action.yml`` document (empty when valid)."""
    lines, errors = _common_errors(text, _ACTION_KEYS)
    if not lines:
        return errors
    if (2, "using: composite") not in lines:
        errors.append("runs.using must be 'composite'")

    declared: set[str] = set()
    for index, line in enumerate(lines):
        if line == (0, "inputs:"):
            declared = {content[:-1] for depth, content in _children(lines, index) if depth == 2}
    missing = sorted(set(ACTION_INPUTS) - declared)
    errors += [f"input {name!r} is not declared" for name in missing]
    referenced = sorted({name for _, content in lines for name in _INPUT_REF_RE.findall(content)})
    errors += [f"referenced input {name!r} is not declared" for name in referenced if name not in declared]

    steps = _steps(lines)
    if not steps:
        errors.append("runs.steps must contain at least one step")
    for number, step in enumerate(steps, start=1):
        if _step_value(step, "run") is not None and _step_value(step, "shell") is None:
            errors.append(f"step {number}: composite run steps must set shell")
    errors += _step_errors(steps)
    return errors


def validate_workflow_snippet(text: object) -> list[str]:
    """Return structural problems found in a workflow using the radar action (empty when valid)."""
    lines, errors = _common_errors(text, _WORKFLOW_KEYS)
    if not lines:
        return errors
    if any(content.endswith(": write") or content == "permissions: write-all" for _, content in lines):
        errors.append("workflow must not grant write permissions")
    if (0, "permissions:") in lines and (2, "contents: read") not in lines:
        errors.append("permissions must include 'contents: read'")

    steps = _steps(lines)
    radar_steps = [
        step for step in steps if (_step_value(step, "uses") or "").startswith(f"{ACTION_REPOSITORY}@")
    ]
    if not radar_steps:
        errors.append(f"no step uses {ACTION_REPOSITORY}")
    for step in radar_steps:
        for depth, content in _step_block(step, "with"):
            name = content.split(":", 1)[0]
            if depth == 2 and name not in ACTION_INPUTS:
                errors.append(f"unknown action input {name!r}")
    errors += _step_errors(steps, tag_allowed_for=ACTION_REPOSITORY)
    return errors
