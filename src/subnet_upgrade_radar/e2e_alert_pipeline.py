"""End-to-end alert pipeline for Finney runtime upgrades (stdlib only).

:func:`run_alert_pipeline` chains the existing building blocks into one run:

1. **poll** -- :class:`~subnet_upgrade_radar.finney_runtime_poller.FinneyRuntimePoller`
   reads the current runtime and compares it with the previous snapshot. The first
   poll and an unchanged runtime stop the pipeline here (``alerted`` is ``False``);
2. **scan** -- :func:`~subnet_upgrade_radar.sdk_scan.scan_python_tree` looks for
   legacy SDK usage under ``sdk_root``;
3. **patch** -- :func:`~subnet_upgrade_radar.migration_patch_suggester.suggest_patches`
   proposes migrations for every file with a finding;
4. **publish** -- a static status page plus RSS 2.0 and Atom 1.0 advisory feeds;
5. **notify** -- a Discord webhook payload and, when ``github_repo`` is set, a
   deduplicated GitHub issue (dry-run by default).

The upgrade event shared by the status page and both notifications combines the
caller-supplied runtime metadata ``changes`` (e.g. from
:func:`~subnet_upgrade_radar.diff.diff_runtime_metadata`) with the SDK findings, so
local breakages are alerted alongside runtime ones.

The pipeline never reads the clock: ``published`` timestamps the advisory and the
status page, so identical inputs give identical outputs. Network I/O only happens
through the poller's and the GitHub transport; the Discord payload is returned for
the caller to deliver.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .diff import MetadataChange
from .discord_webhook_formatter import format_discord_webhook
from .feed_atom import format_rfc3339
from .finney_runtime_poller import FinneyRuntimePoller, RuntimeSnapshot, SnapshotChange
from .github_issue_sync import SyncResult, Transport, sync_advisory_issue
from .migration_patch_suggester import PatchSuggestion, render_patch, suggest_patches
from .public_status_site import render_public_status_html
from .rss_atom_feed import (
    UpgradeAdvisory,
    advisory_guid,
    render_advisory_atom,
    render_advisory_rss,
)
from .sdk_scan import SdkFinding, scan_python_tree

DEFAULT_NETWORK = "finney"
FEED_TITLE = "Bittensor runtime upgrade advisories"
FEED_DESCRIPTION = "Runtime upgrades and the SDK migrations they require."
SITE_FILE = "index.html"
RSS_FILE = "feed.xml"
ATOM_FILE = "atom.xml"
PATCH_FILE = "migration.patch"


@dataclass(frozen=True)
class PipelineResult:
    """Everything one pipeline run produced.

    ``advisories`` is the full feed history after this run; persist it together with
    ``snapshot`` and pass both back on the next run. Artifact fields are ``None`` and
    the tuples empty when the run did not alert.
    """

    snapshot: RuntimeSnapshot
    change: SnapshotChange | None
    alerted: bool
    findings: tuple[SdkFinding, ...] = ()
    patches: tuple[PatchSuggestion, ...] = ()
    event: Mapping[str, Any] | None = None
    advisories: tuple[UpgradeAdvisory, ...] = ()
    status_html: str | None = None
    rss: str | None = None
    atom: str | None = None
    discord_payload: dict[str, Any] | None = None
    github: SyncResult | None = None
    written: tuple[Path, ...] = ()


def finding_to_change(finding: SdkFinding) -> dict[str, str]:
    """Express an SDK finding in the change shape used by the site and notifiers."""
    return {
        "kind": finding.rule_id,
        "pallet": "SDK",
        "item": f"{finding.relpath}:{finding.line}",
        "severity": finding.severity,
        "detail": f"{finding.message} {finding.migration_hint}",
    }


def _change_dict(change: MetadataChange | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(change, MetadataChange):
        return dataclasses.asdict(change)
    if isinstance(change, Mapping):
        return dict(change)
    raise TypeError("each change must be a MetadataChange or a mapping")


def _suggest(sdk_root: Path, findings: Sequence[SdkFinding]) -> list[PatchSuggestion]:
    relpaths = sorted({finding.relpath for finding in findings})
    sources = {relpath: (sdk_root / relpath).read_text(encoding="utf-8") for relpath in relpaths}
    return suggest_patches(sources)


def _advisory(
    network: str,
    change: SnapshotChange,
    breaking_count: int,
    patch_count: int,
    published: datetime,
    link: str,
) -> UpgradeAdvisory:
    s = "" if breaking_count == 1 else "s"
    summary = f"{breaking_count} breaking change{s} detected"
    if patch_count:
        summary += f"; {patch_count} migration patch{'' if patch_count == 1 else 'es'} suggested"
    return UpgradeAdvisory(
        spec_version=change.to_spec_version,
        title=(
            f"{network} runtime {change.kind.replace('_', ' ')}: "
            f"spec {change.from_spec_version} → {change.to_spec_version}"
        ),
        published=published,
        summary=summary + ".",
        link=link,
        severity="breaking" if breaking_count else "info",
        network=network,
    )


def _merge_history(
    history: Iterable[UpgradeAdvisory], advisory: UpgradeAdvisory
) -> tuple[UpgradeAdvisory, ...]:
    """Add ``advisory`` to the history, replacing an earlier advisory with its GUID."""
    guid = advisory_guid(advisory)
    kept = [old for old in history if advisory_guid(old) != guid]
    return (*kept, advisory)


def _status(
    network: str,
    previous: RuntimeSnapshot,
    current: RuntimeSnapshot,
    changes: Sequence[Mapping[str, Any]],
    subnets: Sequence[Mapping[str, Any]],
    published: datetime,
) -> dict[str, Any]:
    stamp = format_rfc3339(published)
    return {
        "network": network,
        "generated_at": stamp,
        "runtimes": [
            {"label": "previous", "spec_version": previous.spec_version,
             "transaction_version": previous.transaction_version},
            {"label": "current", "spec_version": current.spec_version,
             "transaction_version": current.transaction_version, "enacted_at": stamp},
        ],
        "advisories": list(changes),
        "subnets": list(subnets),
    }


def _write(output_dir: Path, files: Mapping[str, str]) -> tuple[Path, ...]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in files.items():
        path = output_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return tuple(written)


def run_alert_pipeline(
    poller: FinneyRuntimePoller,
    previous: RuntimeSnapshot | None,
    *,
    published: datetime,
    changes: Iterable[MetadataChange | Mapping[str, Any]] = (),
    sdk_root: str | Path | None = None,
    subnets: Sequence[Mapping[str, Any]] = (),
    history: Iterable[UpgradeAdvisory] = (),
    network: str = DEFAULT_NETWORK,
    site_url: str = "",
    output_dir: str | Path | None = None,
    discord_mode: str = "embed",
    github_repo: str | None = None,
    github_token: str | None = None,
    github_dry_run: bool = True,
    github_transport: Transport | None = None,
) -> PipelineResult:
    """Poll the runtime and, on a change, scan, patch, publish and notify.

    ``changes`` are the runtime metadata changes of the upgrade, ``subnets`` the
    status-page compatibility badges and ``history`` the previously published
    advisories. When ``output_dir`` is set the status page, both feeds and (if any)
    the migration patch are written there. Errors from the poller, the renderers and
    the GitHub sync propagate unchanged.
    """
    if not isinstance(network, str) or not network.strip():
        raise ValueError("network must be a non-blank string")
    current, change = poller.poll_for_change(previous)
    if change is None or not change.changed:
        return PipelineResult(snapshot=current, change=change, alerted=False)

    findings = scan_python_tree(Path(sdk_root)) if sdk_root is not None else []
    patches = _suggest(Path(sdk_root), findings) if findings else []
    event_changes = [_change_dict(c) for c in changes] + [finding_to_change(f) for f in findings]
    breaking_count = sum(1 for c in event_changes if str(c.get("severity")).lower() == "breaking")
    event = {
        "network": network,
        "from_spec_version": change.from_spec_version,
        "to_spec_version": change.to_spec_version,
        "changes": event_changes,
    }

    advisory = _advisory(network, change, breaking_count, len(patches), published, site_url)
    advisories = _merge_history(history, advisory)
    feed_id = f"urn:subnet-upgrade-radar:feed:{network.strip().lower()}"
    status_html = render_public_status_html(
        _status(network, previous, current, event_changes, subnets, published)
    )
    rss = render_advisory_rss(
        advisories, title=FEED_TITLE, link=site_url, description=FEED_DESCRIPTION, updated=published
    )
    atom = render_advisory_atom(
        advisories, feed_id=feed_id, title=FEED_TITLE, link=site_url, updated=published
    )
    discord_payload = format_discord_webhook(event, mode=discord_mode)

    github = None
    if github_repo is not None:
        github = sync_advisory_issue(
            event, github_repo, token=github_token, dry_run=github_dry_run,
            transport=github_transport,
        )

    written: tuple[Path, ...] = ()
    if output_dir is not None:
        files = {SITE_FILE: status_html, RSS_FILE: rss, ATOM_FILE: atom}
        if patches:
            files[PATCH_FILE] = render_patch(patches)
        written = _write(Path(output_dir), files)

    return PipelineResult(
        snapshot=current,
        change=change,
        alerted=True,
        findings=tuple(findings),
        patches=tuple(patches),
        event=event,
        advisories=advisories,
        status_html=status_html,
        rss=rss,
        atom=atom,
        discord_payload=discord_payload,
        github=github,
        written=written,
    )
