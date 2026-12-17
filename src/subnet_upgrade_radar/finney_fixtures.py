"""Built-in canonical normalized Finney runtime snapshots for spec versions 504-508.

The snapshots model the SubtensorModule storage/call evolution across these upgrades:

- 504: baseline with ``SubnetEmissionWeights: Vec<u16>`` and owner-cut toggling.
- 505: commit-reveal weights (``commit_weights``/``reveal_weights`` and the
  ``CommitRevealWeights*`` storage items).
- 506: ``SubnetEmissionWeights`` widens from ``Vec<u16>`` to ``Vec<u64>`` and
  ``sudo_set_subnet_emission_weights_v2`` is introduced next to the legacy call.
- 507: the legacy ``sudo_set_subnet_emission_weights`` call is removed and
  ``OwnerCutEnabled`` is deprecated (its setter call is removed, storage kept read-only).
- 508: ``OwnerCutEnabled`` storage is dropped, ``MinerEmissionFloor`` widens to ``u64``
  and ``ValidatorEmissionFloor`` is added.

Snapshots are stored as canonical JSON text, so every call to
:func:`get_builtin_snapshot` returns a fresh, independent copy and the built-in data
cannot be mutated by callers.
"""
from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any, Mapping

from .normalize import snapshot_sha256

_BASE_504: dict[str, dict[str, Any]] = {
    "Balances": {
        "calls": ["transfer_allow_death", "transfer_keep_alive"],
        "storage": {"TotalIssuance": "u128"},
    },
    "SubtensorModule": {
        "calls": [
            "add_stake",
            "burned_register",
            "remove_stake",
            "serve_axon",
            "set_weights",
            "sudo_set_owner_cut_enabled",
            "sudo_set_subnet_emission_weights",
        ],
        "storage": {
            "MinerEmissionFloor": "u16",
            "OwnerCutEnabled": "bool",
            "SubnetEmissionWeights": "Vec<u16>",
            "SubnetOwnerCut": "u16",
            "Tempo": "u16",
            "TotalStake": "u64",
        },
    },
}

# Per-upgrade SubtensorModule deltas applied cumulatively on top of the 504 baseline.
_SUBTENSOR_UPGRADES: tuple[tuple[int, dict[str, Any]], ...] = (
    (505, {
        "add_calls": ["commit_weights", "reveal_weights", "sudo_set_commit_reveal_weights_enabled"],
        "set_storage": {
            "CommitRevealWeightsEnabled": "bool",
            "CommitRevealWeightsInterval": "u64",
            "WeightCommits": "VecDeque<(H256, u64, u64, u64)>",
        },
    }),
    (506, {
        "add_calls": ["sudo_set_subnet_emission_weights_v2"],
        "set_storage": {"SubnetEmissionWeights": "Vec<u64>"},
    }),
    (507, {
        "remove_calls": ["sudo_set_owner_cut_enabled", "sudo_set_subnet_emission_weights"],
    }),
    (508, {
        "set_storage": {"MinerEmissionFloor": "u64", "ValidatorEmissionFloor": "u64"},
        "remove_storage": ["OwnerCutEnabled"],
    }),
)

# Pinned SHA-256 digests (see normalize.snapshot_sha256) of each built-in snapshot.
_EXPECTED_SHA256: Mapping[int, str] = MappingProxyType({
    504: "be44cd9d816ff80e88a5ce2be942bc4003922a107c7bcd9dea5978c4e108ce74",
    505: "e6f81d378333a945491c8e5199efe5221bf89ea1578bded21445334d9acf1ea2",
    506: "f84186a57c7cae5454da1fae6e6b110ab4b15fdb4c145a5341057377d194a3dd",
    507: "fce34704a367a816233a818afb3554172888c610c9def9a3c39b0017e05d8634",
    508: "f005c27bb6c16770f7e49357a06d339bfe3d93b7656afdae3c83e080109f39d1",
})


def _canonical(spec_version: int, pallets: Mapping[str, Mapping[str, Any]]) -> str:
    """Serialize a snapshot in the normalize_substrate_metadata shape as canonical JSON."""
    snapshot = {
        "spec_version": spec_version,
        "pallets": {
            name: {
                "calls": sorted(set(pallets[name]["calls"])),
                "storage": dict(sorted(pallets[name]["storage"].items())),
            }
            for name in sorted(pallets)
        },
    }
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"))


def _build_snapshots() -> Mapping[int, str]:
    """Replay the SubtensorModule upgrades over the 504 baseline, one snapshot per spec."""
    pallets = json.loads(json.dumps(_BASE_504))
    snapshots = {504: _canonical(504, pallets)}
    subtensor = pallets["SubtensorModule"]
    for spec_version, upgrade in _SUBTENSOR_UPGRADES:
        calls = set(subtensor["calls"]) | set(upgrade.get("add_calls", ()))
        subtensor["calls"] = sorted(calls - set(upgrade.get("remove_calls", ())))
        subtensor["storage"].update(upgrade.get("set_storage", {}))
        for item in upgrade.get("remove_storage", ()):
            del subtensor["storage"][item]
        snapshots[spec_version] = _canonical(spec_version, pallets)
    return MappingProxyType(snapshots)


_SNAPSHOTS: Mapping[int, str] = _build_snapshots()


def list_builtin_specs() -> list[int]:
    """Return the spec versions with a built-in Finney snapshot, in ascending order."""
    return sorted(_SNAPSHOTS)


def get_builtin_snapshot(spec_version: int) -> dict[str, Any]:
    """Return a fresh copy of the normalized Finney snapshot for ``spec_version``.

    The result has the same shape as ``normalize_substrate_metadata`` output and can be
    passed straight to ``diff_runtime_metadata``. Mutating it does not affect later calls.

    Raises:
        ValueError: if ``spec_version`` is not an integer or has no built-in snapshot.
    """
    if isinstance(spec_version, bool) or not isinstance(spec_version, int):
        raise ValueError(f"spec_version must be an integer, got {type(spec_version).__name__}")
    if spec_version not in _SNAPSHOTS:
        available = ", ".join(str(spec) for spec in list_builtin_specs())
        raise ValueError(f"no built-in Finney snapshot for spec {spec_version} (available: {available})")
    return json.loads(_SNAPSHOTS[spec_version])


def verify_builtin_integrity() -> dict[int, str]:
    """Check every built-in snapshot against its pinned SHA-256 digest.

    Returns:
        A mapping of spec version to the verified SHA-256 hex digest, in ascending order.

    Raises:
        RuntimeError: if any snapshot's digest does not match its pinned value.
    """
    digests: dict[int, str] = {}
    for spec_version in list_builtin_specs():
        digest = snapshot_sha256(get_builtin_snapshot(spec_version))
        expected = _EXPECTED_SHA256.get(spec_version)
        if digest != expected:
            raise RuntimeError(
                f"built-in Finney snapshot {spec_version} failed integrity check: "
                f"expected {expected}, got {digest}"
            )
        digests[spec_version] = digest
    return digests
