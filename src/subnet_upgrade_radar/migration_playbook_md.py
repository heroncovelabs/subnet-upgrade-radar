"""Step-by-step Markdown upgrade playbooks for subnet maintainers (stdlib only).

:func:`build_migration_playbook` turns a runtime upgrade (spec versions plus the
``MetadataChange`` list from ``diff_runtime_metadata``) into an ordered list of
numbered steps. Every step carries the exact shell commands to run and the
checks that must hold before moving on; a separate rollback section lists the
triggers, commands and checks that restore the pre-upgrade build.

:func:`render_playbook_markdown` renders that structure as Markdown. Output is
deterministic: it does not depend on input order, the clock or the environment.
Shell arguments derived from inputs are quoted with :func:`shlex.quote`.
"""
from __future__ import annotations

import re
import shlex
from typing import Any, Iterable, Mapping

from .diff import MetadataChange

__all__ = ["build_migration_playbook", "render_playbook_markdown"]

DEFAULT_NETWORK = "finney"
DEFAULT_PACKAGE = "bittensor"
DEFAULT_TEST_PATHS: tuple[str, ...] = ("tests",)
MAX_NETUID = 65535  # netuids are u16 on-chain

FREEZE_FILE = "pre-upgrade-freeze.txt"
COMMIT_FILE = "pre-upgrade-commit.txt"

_NETWORK_RE = re.compile(r"[a-z][a-z0-9_-]*")
_PACKAGE_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_VERSION_RE = re.compile(r"[0-9][0-9A-Za-z.+!-]*")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Metadata change kind -> what the maintainer must change in subnet code.
_CHANGE_ACTIONS: dict[str, str] = {
    "pallet_removed": "Remove every extrinsic and storage query that targets pallet {target}.",
    "call_removed": "Replace submissions of extrinsic {target} with its supported successor.",
    "storage_removed": "Stop querying storage {target} and switch to its replacement.",
    "storage_type_changed": "Update decoders and encoders for storage {target} to its new type.",
}
_UNKNOWN_CHANGE_ACTION = "Review the {kind} change to {target} and adapt the subnet code."


def _text(value: Any) -> str:
    """Collapse whitespace (including newlines) so values cannot break the Markdown layout."""
    return " ".join(str(value).split())


def _spec(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


def _netuid(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_NETUID:
        raise ValueError(f"netuid must be an integer in 0..{MAX_NETUID}")
    return value


def _matching(value: Any, pattern: re.Pattern[str], name: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value.strip()):
        raise ValueError(f"{name} is malformed")
    return value.strip()


def _optional_version(value: Any, name: str) -> str | None:
    return None if value is None else _matching(value, _VERSION_RE, name)


def _test_paths(values: Any) -> list[str]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("test_paths must be a sequence of strings")
    paths = []
    for index, value in enumerate(values):
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError(f"test_paths[{index}] must be a non-empty single-line string")
        if value.strip().startswith("-"):
            # pytest would parse the path as a command-line option.
            raise ValueError(f"test_paths[{index}] must not start with '-'")
        paths.append(value.strip())
    if not paths:
        raise ValueError("test_paths must not be empty")
    return list(dict.fromkeys(paths))


def _coerce_change(raw: Any, index: int) -> dict[str, Any]:
    context = f"changes[{index}]"
    names = ("kind", "pallet", "item", "severity")
    if isinstance(raw, MetadataChange):
        fields = {name: getattr(raw, name) for name in names}
    elif isinstance(raw, Mapping):
        fields = {name: raw.get(name) for name in names}
    else:
        raise ValueError(f"{context} must be a MetadataChange or mapping")
    for name in ("kind", "pallet", "severity"):
        if not isinstance(fields[name], str) or not fields[name].strip():
            raise ValueError(f"{context} must have a non-empty string {name}")
    if fields["item"] is not None and not isinstance(fields["item"], str):
        raise ValueError(f"{context} item must be a string or None")
    return {name: _text(value) if value else None for name, value in fields.items()}


def _changes(values: Any) -> list[dict[str, Any]]:
    if values is None:
        return []
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("changes must be a sequence")
    parsed = [_coerce_change(raw, index) for index, raw in enumerate(values)]
    unique = {tuple(change.values()): change for change in parsed}
    return sorted(unique.values(), key=lambda c: (c["pallet"], c["item"] or "", c["kind"], c["severity"]))


def _pytest(paths: Iterable[str], keyword: str | None = None) -> str:
    command = "python -m pytest -q " + " ".join(shlex.quote(path) for path in paths)
    return command if keyword is None else f"{command} -k {shlex.quote(keyword)}"


def _keyword(change: Mapping[str, Any]) -> str | None:
    """Pick a pytest ``-k`` keyword that selects tests touching the changed item."""
    for candidate in (change["item"], change["pallet"]):
        if candidate and _IDENTIFIER_RE.fullmatch(candidate):
            return candidate
    return None


def _step(title: str, commands: list[str], checks: list[str]) -> dict[str, Any]:
    return {"title": title, "commands": commands, "checks": checks}


def build_migration_playbook(
    netuid: int,
    before_spec: int | None,
    after_spec: int | None,
    changes: Iterable[MetadataChange | Mapping[str, Any]] | None = (),
    *,
    test_paths: Iterable[str] = DEFAULT_TEST_PATHS,
    network: str = DEFAULT_NETWORK,
    package: str = DEFAULT_PACKAGE,
    current_version: str | None = None,
    target_version: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic upgrade playbook for the maintainers of subnet ``netuid``.

    ``changes`` are ``MetadataChange`` objects (or mappings with the same keys).
    ``test_paths`` are passed to pytest; ``package`` with ``current_version`` and
    ``target_version`` describe the SDK pin being upgraded (the pin steps are
    omitted when ``target_version`` is ``None``).

    Returns a dict with ``netuid``, ``network``, ``before_spec``, ``after_spec``,
    ``package``, ``current_version``, ``target_version``, ``breaking`` (bool),
    ``steps`` (numbered ``{"number", "title", "commands", "checks"}`` dicts) and
    ``rollback`` (``{"triggers", "commands", "checks"}``).

    Raises ``ValueError`` for malformed inputs; messages name the offending
    argument but never echo its value.
    """
    netuid = _netuid(netuid)
    before = _spec(before_spec, "before_spec")
    after = _spec(after_spec, "after_spec")
    network = _matching(network, _NETWORK_RE, "network")
    package = _matching(package, _PACKAGE_RE, "package")
    current = _optional_version(current_version, "current_version")
    target = _optional_version(target_version, "target_version")
    paths = _test_paths(test_paths)
    parsed = _changes(changes)
    before_label = "unknown" if before is None else str(before)
    after_label = "unknown" if after is None else str(after)
    full_suite = _pytest(paths)

    steps = [
        _step(
            "Snapshot the current build",
            [f"git rev-parse HEAD > {COMMIT_FILE}", f"python -m pip freeze > {FREEZE_FILE}"],
            [f"{COMMIT_FILE} holds the deployed commit hash.",
             f"{FREEZE_FILE} lists the installed {package} version."],
        ),
        _step(
            f"Run the baseline test suite against spec {before_label}",
            [full_suite],
            ["Every test passes before any upgrade change is made."],
        ),
    ]
    if target is not None:
        steps.append(_step(
            f"Upgrade {package} to {target}",
            [f"python -m pip install {shlex.quote(f'{package}=={target}')}",
             f"python -m pip show {package}"],
            [f"pip reports Version: {target} for {package}."],
        ))
    for change in parsed:
        target_name = f"{change['pallet']}.{change['item']}" if change["item"] else change["pallet"]
        action = _CHANGE_ACTIONS.get(change["kind"], _UNKNOWN_CHANGE_ACTION)
        keyword = _keyword(change)
        steps.append(_step(
            f"[{change['severity']}] {action.format(target=target_name, kind=change['kind'])}",
            [_pytest(paths, keyword)],
            [f"No subnet code still relies on the pre-upgrade form of {target_name}."],
        ))
    steps += [
        _step(
            f"Run the full test suite against spec {after_label}",
            [full_suite],
            ["Every test passes on the upgraded build."],
        ),
        _step(
            f"Deploy on {network} netuid {netuid} once the runtime upgrade lands",
            [],
            [f"The connected {network} node reports spec_version {after_label}.",
             "Validators and miners restart on the upgraded build without errors."],
        ),
        _step(
            "Verify the subnet after cutover",
            [full_suite],
            ["The first post-upgrade set_weights extrinsic is accepted.",
             f"Validators on netuid {netuid} keep querying miners and miners keep receiving incentive."],
        ),
    ]
    for number, step in enumerate(steps, start=1):
        step["number"] = number

    rollback_commands = [
        f'git checkout "$(cat {COMMIT_FILE})"',
        f"python -m pip install -r {FREEZE_FILE}",
    ]
    rollback_checks = [f"git rev-parse HEAD matches {COMMIT_FILE}."]
    if current is not None:
        rollback_commands.append(f"python -m pip show {package}")
        rollback_checks.append(f"pip reports Version: {current} for {package}.")
    rollback_commands.append(full_suite)
    rollback_checks += [
        "Every test passes on the restored build.",
        f"The on-chain runtime cannot be rolled back; the restored build must still work "
        f"against spec {after_label} before validators resume weight setting.",
    ]
    return {
        "netuid": netuid,
        "network": network,
        "before_spec": before,
        "after_spec": after,
        "package": package,
        "current_version": current,
        "target_version": target,
        "breaking": any(change["severity"] == "breaking" for change in parsed),
        "steps": steps,
        "rollback": {
            "triggers": [
                "Any test command in steps fails and cannot be fixed within the upgrade window.",
                "Validators or miners crash or stop exchanging requests after deployment.",
                "set_weights extrinsics are rejected after the runtime upgrade.",
            ],
            "commands": rollback_commands,
            "checks": rollback_checks,
        },
    }


def _code_block(commands: list[str]) -> list[str]:
    return ["```sh", *commands, "```"] if commands else []


def _checklist(checks: list[str]) -> list[str]:
    return [f"- [ ] {_text(check)}" for check in checks]


def render_playbook_markdown(playbook: Mapping[str, Any]) -> str:
    """Render a :func:`build_migration_playbook` result as Markdown."""
    if not isinstance(playbook, Mapping):
        raise ValueError("playbook must be a mapping")
    before = playbook.get("before_spec")
    after = playbook.get("after_spec")
    lines = [
        f"# Subnet {_text(playbook.get('netuid'))} upgrade playbook: spec "
        f"{'unknown' if before is None else _text(before)} -> {'unknown' if after is None else _text(after)}",
        "",
        f"- Network: {_text(playbook.get('network'))}",
        f"- Breaking: {'yes' if playbook.get('breaking') is True else 'no'}",
    ]
    if playbook.get("target_version") is not None:
        current = playbook.get("current_version")
        lines.append(
            f"- {_text(playbook.get('package'))}: "
            f"{'unknown' if current is None else _text(current)} -> {_text(playbook['target_version'])}"
        )
    lines += ["", "## Steps"]
    for step in playbook.get("steps") or []:
        lines += ["", f"### Step {_text(step['number'])}: {_text(step['title'])}", ""]
        lines += _code_block(step["commands"])
        if step["commands"]:
            lines.append("")
        lines += _checklist(step["checks"])
    rollback = playbook.get("rollback") or {}
    lines += ["", "## Rollback", "", "Roll back if any of these occur:", ""]
    lines += [f"- {_text(trigger)}" for trigger in rollback.get("triggers") or []]
    lines += ["", *_code_block(rollback.get("commands") or []), ""]
    lines += _checklist(rollback.get("checks") or [])
    return "\n".join(lines) + "\n"
