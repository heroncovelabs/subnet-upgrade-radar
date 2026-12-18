"""Deterministic tests for :mod:`subnet_upgrade_radar.watch_matrix`."""

import ast
import json
import sys
import types
from pathlib import Path

import pytest

from subnet_upgrade_radar.watch_matrix import (
    FLAG_BREAKING_CHANGE,
    FLAG_RUNTIME_UPGRADE_PENDING,
    MAX_NETUID,
    MAX_TEMPO,
    RISK_CRITICAL,
    RISK_OK,
    RISK_WARNING,
    build_watch_matrix,
    format_watch_matrix_markdown,
)


def make_subnet(**overrides):
    record = {
        "netuid": 1,
        "spec_version": 10,
        "tempo": 100,
        "current_block": 0,
    }
    record.update(overrides)
    return record


def test_public_constants():
    assert RISK_OK == "ok"
    assert RISK_WARNING == "warning"
    assert RISK_CRITICAL == "critical"
    assert FLAG_BREAKING_CHANGE == "breaking_change"
    assert FLAG_RUNTIME_UPGRADE_PENDING == "runtime_upgrade_pending"
    assert MAX_NETUID == 65535
    assert MAX_TEMPO == 65535


def test_build_watch_matrix_sorts_rows_and_returns_full_records():
    matrix = build_watch_matrix(
        [
            {
                "netuid": 5,
                "name": "Beta",
                "spec_version": 100,
                "tempo": 360,
                "current_block": 1000,
            },
            {
                "netuid": 1,
                "name": "Alpha",
                "spec_version": 99,
                "tempo": 100,
                "current_block": 50,
                "breaking_changes": 2,
            },
            {
                "netuid": 9,
                "name": "Gamma",
                "spec_version": 100,
                "tempo": 360,
                "current_block": 720,
                "risk_flags": ["RPC  Lag", "rpc-lag", "Fee_Market"],
            },
        ]
    )

    assert matrix == {
        "block_time_s": 12.0,
        "subnet_count": 3,
        "subnets": [
            {
                "netuid": 1,
                "name": "Alpha",
                "spec_version": 99,
                "tempo": 100,
                "current_block": 50,
                "last_epoch_block": None,
                "next_epoch_block": 100,
                "blocks_until_next_epoch": 50,
                "eta_seconds": 600.0,
                "eta_human": "10m 0s",
                "breaking_changes": 2,
                "risk_flags": ["breaking_change"],
                "risk_level": "critical",
            },
            {
                "netuid": 5,
                "name": "Beta",
                "spec_version": 100,
                "tempo": 360,
                "current_block": 1000,
                "last_epoch_block": None,
                "next_epoch_block": 1080,
                "blocks_until_next_epoch": 80,
                "eta_seconds": 960.0,
                "eta_human": "16m 0s",
                "breaking_changes": 0,
                "risk_flags": [],
                "risk_level": "ok",
            },
            {
                "netuid": 9,
                "name": "Gamma",
                "spec_version": 100,
                "tempo": 360,
                "current_block": 720,
                "last_epoch_block": None,
                "next_epoch_block": 1080,
                "blocks_until_next_epoch": 360,
                "eta_seconds": 4320.0,
                "eta_human": "1h 12m 0s",
                "breaking_changes": 0,
                "risk_flags": ["fee_market", "rpc_lag"],
                "risk_level": "warning",
            },
        ],
        "summary": {
            "subnet_count": 3,
            "breaking_change_subnets": 1,
            "risk_flag_counts": {
                "breaking_change": 1,
                "fee_market": 1,
                "rpc_lag": 1,
            },
            "spec_versions": [99, 100],
            "next_epoch_netuid": 1,
            "next_epoch_eta_seconds": 600.0,
        },
    }


@pytest.mark.parametrize(
    ("current_block", "tempo", "expected"),
    [
        (1000, 360, (1080, 80, 960.0, "16m 0s")),
        (720, 360, (1080, 360, 4320.0, "1h 12m 0s")),
    ],
)
def test_next_epoch_math_without_last_epoch_block(current_block, tempo, expected):
    row = build_watch_matrix(
        [make_subnet(current_block=current_block, tempo=tempo)]
    )["subnets"][0]

    assert row["last_epoch_block"] is None
    actual = (
        row["next_epoch_block"],
        row["blocks_until_next_epoch"],
        row["eta_seconds"],
        row["eta_human"],
    )
    assert actual == expected


@pytest.mark.parametrize(
    ("last_epoch_block", "expected"),
    [
        (900, (1260, 260, 3120.0, "52m 0s")),
        (100, (1180, 180, 2160.0, "36m 0s")),
    ],
)
def test_next_epoch_math_with_last_epoch_block(last_epoch_block, expected):
    row = build_watch_matrix(
        [
            make_subnet(
                current_block=1000,
                tempo=360,
                last_epoch_block=last_epoch_block,
            )
        ]
    )["subnets"][0]

    assert row["last_epoch_block"] == last_epoch_block
    actual = (
        row["next_epoch_block"],
        row["blocks_until_next_epoch"],
        row["eta_seconds"],
        row["eta_human"],
    )
    assert actual == expected


@pytest.mark.parametrize(
    ("block_time_s", "expected_eta", "expected_human"),
    [
        (2.5, 7.5, "8s"),
        (0.1, 0.3, "0s"),
    ],
)
def test_custom_block_time_scales_eta_exactly(
    block_time_s, expected_eta, expected_human
):
    matrix = build_watch_matrix(
        [make_subnet(current_block=7, tempo=10)], block_time_s=block_time_s
    )
    row = matrix["subnets"][0]

    assert matrix["block_time_s"] == block_time_s
    assert row["blocks_until_next_epoch"] == 3
    assert row["eta_seconds"] == expected_eta
    assert row["eta_seconds"] != 3 * block_time_s or block_time_s == 2.5
    assert row["eta_human"] == expected_human


@pytest.mark.parametrize(
    ("value", "expected_count"),
    [
        (3, 3),
        ({"breaking": 2, "info": 1}, 2),
        (
            [
                {"severity": "breaking"},
                {"severity": "info"},
                {"severity": "BREAKING"},
            ],
            2,
        ),
        (
            [
                types.SimpleNamespace(severity="breaking"),
                types.SimpleNamespace(severity="info"),
            ],
            1,
        ),
        (["breaking", {"severity": "BREAKING"}], 2),
    ],
)
def test_breaking_change_forms(value, expected_count):
    row = build_watch_matrix([make_subnet(breaking_changes=value)])["subnets"][0]

    assert row["breaking_changes"] == expected_count
    assert row["risk_flags"] == [FLAG_BREAKING_CHANGE]
    assert row["risk_level"] == RISK_CRITICAL


def test_explicit_risk_flags_are_normalized_sorted_and_warn():
    row = build_watch_matrix(
        [make_subnet(risk_flags=["RPC  Lag", "rpc-lag", "Fee_Market"])]
    )["subnets"][0]

    assert row["risk_flags"] == ["fee_market", "rpc_lag"]
    assert row["risk_level"] == RISK_WARNING


@pytest.mark.parametrize(
    ("target_spec_version", "expected_flags", "expected_level"),
    [
        (11, [FLAG_RUNTIME_UPGRADE_PENDING], RISK_WARNING),
        (10, [], RISK_OK),
        (9, [], RISK_OK),
    ],
)
def test_target_spec_version_adds_runtime_upgrade_pending(
    target_spec_version, expected_flags, expected_level
):
    row = build_watch_matrix(
        [make_subnet(target_spec_version=target_spec_version)]
    )["subnets"][0]

    assert row["risk_flags"] == expected_flags
    assert row["risk_level"] == expected_level


def test_mapping_input_keyed_by_int_and_decimal_string_netuid():
    matrix = build_watch_matrix(
        {
            7: {"spec_version": 12, "tempo": 100, "current_block": 50},
            "9": {
                "netuid": 9,
                "spec_version": 1,
                "tempo": 5,
                "current_block": 0,
            },
        }
    )

    assert [row["netuid"] for row in matrix["subnets"]] == [7, 9]
    assert matrix["subnets"][0] == {
        "netuid": 7,
        "name": None,
        "spec_version": 12,
        "tempo": 100,
        "current_block": 50,
        "last_epoch_block": None,
        "next_epoch_block": 100,
        "blocks_until_next_epoch": 50,
        "eta_seconds": 600.0,
        "eta_human": "10m 0s",
        "breaking_changes": 0,
        "risk_flags": [],
        "risk_level": "ok",
    }

    with pytest.raises(ValueError):
        build_watch_matrix(
            {
                7: {
                    "netuid": 8,
                    "spec_version": 1,
                    "tempo": 1,
                    "current_block": 0,
                }
            }
        )


def test_aliases_are_accepted():
    matrix = build_watch_matrix(
        [
            {
                "subnet_uid": 7,
                "runtime": {"spec_version": 12},
                "hyperparameters": {"tempo": 100},
                "block_number": 50,
                "changes": [{"severity": "breaking"}],
                "label": "Edge",
            }
        ]
    )

    assert matrix["subnets"] == [
        {
            "netuid": 7,
            "name": "Edge",
            "spec_version": 12,
            "tempo": 100,
            "current_block": 50,
            "last_epoch_block": None,
            "next_epoch_block": 100,
            "blocks_until_next_epoch": 50,
            "eta_seconds": 600.0,
            "eta_human": "10m 0s",
            "breaking_changes": 1,
            "risk_flags": ["breaking_change"],
            "risk_level": "critical",
        }
    ]


def test_empty_input_has_exact_shape():
    assert build_watch_matrix([]) == {
        "block_time_s": 12.0,
        "subnet_count": 0,
        "subnets": [],
        "summary": {
            "subnet_count": 0,
            "breaking_change_subnets": 0,
            "risk_flag_counts": {},
            "spec_versions": [],
            "next_epoch_netuid": None,
            "next_epoch_eta_seconds": None,
        },
    }


def test_summary_aggregation_and_earliest_eta_tie_break():
    matrix = build_watch_matrix(
        [
            {"netuid": 10, "spec_version": 5, "tempo": 10, "current_block": 0},
            {"netuid": 2, "spec_version": 7, "tempo": 10, "current_block": 0},
            {
                "netuid": 7,
                "spec_version": 5,
                "tempo": 50,
                "current_block": 0,
                "breaking_changes": 1,
                "risk_flags": ["rpc_lag"],
            },
            {
                "netuid": 3,
                "spec_version": 9,
                "tempo": 20,
                "current_block": 0,
                "risk_flags": ["rpc_lag", "fee_market"],
            },
        ]
    )

    summary = matrix["summary"]
    assert summary == {
        "subnet_count": 4,
        "breaking_change_subnets": 1,
        "risk_flag_counts": {
            "breaking_change": 1,
            "fee_market": 1,
            "rpc_lag": 2,
        },
        "spec_versions": [5, 7, 9],
        "next_epoch_netuid": 2,
        "next_epoch_eta_seconds": 120.0,
    }
    assert list(summary["risk_flag_counts"]) == sorted(summary["risk_flag_counts"])


def test_output_is_deterministic_and_json_serializable():
    records = [
        {"netuid": 4, "spec_version": 2, "tempo": 10, "current_block": 3},
        {
            "netuid": 2,
            "spec_version": 1,
            "tempo": 20,
            "current_block": 0,
            "risk_flags": ["zeta", "Alpha"],
        },
        {
            "netuid": 9,
            "spec_version": 2,
            "tempo": 5,
            "current_block": 1,
            "breaking_changes": {"breaking": 1},
        },
        {"netuid": 1, "spec_version": 3, "tempo": 7, "current_block": 6},
    ]
    orders = [
        records,
        list(reversed(records)),
        [records[index] for index in (2, 0, 3, 1)],
    ]

    matrices = [build_watch_matrix(order) for order in orders]
    markdowns = [format_watch_matrix_markdown(matrix) for matrix in matrices]

    assert matrices[0] == matrices[1] == matrices[2]
    assert markdowns[0] == markdowns[1] == markdowns[2]
    assert json.dumps(matrices[0], sort_keys=True) == json.dumps(
        matrices[1], sort_keys=True
    )


def test_block_time_is_keyword_only():
    with pytest.raises(TypeError):
        build_watch_matrix([], 12.0)


@pytest.mark.parametrize(
    "block_time_s",
    [0, -1, True, "12", float("nan"), float("inf")],
)
def test_invalid_block_time_raises(block_time_s):
    with pytest.raises(ValueError):
        build_watch_matrix([], block_time_s=block_time_s)


@pytest.mark.parametrize(
    "subnets",
    [
        None,
        "abc",
        42,
        b"abc",
        [42],
        [{}],
        [{"netuid": 1}],
    ],
)
def test_invalid_subnet_containers_raise(subnets):
    with pytest.raises(ValueError):
        build_watch_matrix(subnets)


def test_duplicate_netuids_raise():
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(), make_subnet()])


@pytest.mark.parametrize("netuid", [-1, MAX_NETUID + 1, True, 1.5, "1"])
def test_invalid_netuid_raises(netuid):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(netuid=netuid)])


@pytest.mark.parametrize("field", ["netuid", "spec_version", "tempo", "current_block"])
def test_missing_required_fields_raise(field):
    record = make_subnet()
    del record[field]
    with pytest.raises(ValueError):
        build_watch_matrix([record])


@pytest.mark.parametrize("spec_version", [-1, True])
def test_invalid_spec_version_raises(spec_version):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(spec_version=spec_version)])


@pytest.mark.parametrize("tempo", [0, MAX_TEMPO + 1, True])
def test_invalid_tempo_raises(tempo):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(tempo=tempo)])


@pytest.mark.parametrize("current_block", [-1, True])
def test_invalid_current_block_raises(current_block):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(current_block=current_block)])


@pytest.mark.parametrize("last_epoch_block", [-1, True])
def test_invalid_last_epoch_block_raises(last_epoch_block):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(last_epoch_block=last_epoch_block)])


@pytest.mark.parametrize("name", ["", "   ", 7, "bad\x00name", "line\nbreak"])
def test_invalid_name_raises(name):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(name=name)])


@pytest.mark.parametrize(
    "risk_flags",
    [
        "rpc_lag",
        b"rpc_lag",
        ["rpc_lag", 3],
        ["rpc_lag", ""],
        ["rpc_lag", "   "],
    ],
)
def test_invalid_risk_flags_raise(risk_flags):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(risk_flags=risk_flags)])


@pytest.mark.parametrize(
    "breaking_changes",
    [
        -1,
        True,
        {"info": 1},
        [{"no_severity": 1}],
        [object()],
        "not-a-record",
    ],
)
def test_invalid_breaking_changes_raise(breaking_changes):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(breaking_changes=breaking_changes)])


@pytest.mark.parametrize("target_spec_version", [-1, True])
def test_invalid_target_spec_version_raises(target_spec_version):
    with pytest.raises(ValueError):
        build_watch_matrix([make_subnet(target_spec_version=target_spec_version)])


def test_markdown_exact_output_for_small_matrix():
    matrix = build_watch_matrix(
        [
            {
                "netuid": 2,
                "name": "Beta",
                "spec_version": 8,
                "tempo": 20,
                "current_block": 5,
            },
            {
                "netuid": 1,
                "spec_version": 7,
                "tempo": 10,
                "current_block": 0,
                "breaking_changes": 1,
            },
        ]
    )

    expected = (
        "# Subnet watch matrix\n"
        "\n"
        "Block time: 12 s | Monitored subnets: 2\n"
        "\n"
        "| netuid | name | spec_version | tempo | next epoch block | "
        "blocks until epoch | ETA | risk flags |\n"
        "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |\n"
        "| 1 | - | 7 | 10 | 10 | 10 | 2m 0s (120 s) | breaking_change |\n"
        "| 2 | Beta | 8 | 20 | 20 | 15 | 3m 0s (180 s) | - |\n"
        "\n"
        "## Summary\n"
        "\n"
        "- Subnets monitored: 2\n"
        "- Subnets with breaking changes: 1\n"
        "- Next epoch: netuid 1 in 10 blocks (2m 0s)\n"
    )
    assert format_watch_matrix_markdown(matrix) == expected


def test_markdown_empty_matrix_exact_output():
    matrix = build_watch_matrix([])
    assert (
        format_watch_matrix_markdown(matrix)
        == "# Subnet watch matrix\n\n_No monitored subnets._\n"
    )


def test_markdown_escapes_pipes_and_backslashes_in_name():
    matrix = build_watch_matrix(
        [
            {
                "netuid": 3,
                "name": "A|B\\C",
                "spec_version": 1,
                "tempo": 10,
                "current_block": 0,
            }
        ]
    )

    lines = format_watch_matrix_markdown(matrix).splitlines()
    assert (
        "| 3 | A\\|B\\\\C | 1 | 10 | 10 | 10 | 2m 0s (120 s) | - |"
        in lines
    )


def test_markdown_is_deterministic_and_does_not_mutate_matrix():
    records = [
        {
            "netuid": 2,
            "name": "Beta",
            "spec_version": 8,
            "tempo": 20,
            "current_block": 5,
        },
        {
            "netuid": 1,
            "name": "Alpha",
            "spec_version": 7,
            "tempo": 10,
            "current_block": 0,
            "breaking_changes": 1,
            "risk_flags": ["rpc_lag"],
        },
    ]
    matrix = build_watch_matrix(records)
    reordered = build_watch_matrix(list(reversed(records)))
    before = json.loads(json.dumps(matrix))

    first = format_watch_matrix_markdown(matrix)
    second = format_watch_matrix_markdown(reordered)

    assert first == second
    assert matrix == before


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        None,
        "matrix",
        {},
        {"subnets": None},
        {"subnets": {}},
        {"subnets": "abc"},
        {"subnets": [1]},
    ],
)
def test_markdown_rejects_invalid_matrix(matrix):
    with pytest.raises(ValueError):
        format_watch_matrix_markdown(matrix)


def test_module_imports_only_stdlib():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "subnet_upgrade_radar"
        / "watch_matrix.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            assert node.module is not None
            modules.add(node.module.split(".")[0])

    assert modules
    assert modules <= set(sys.stdlib_module_names)