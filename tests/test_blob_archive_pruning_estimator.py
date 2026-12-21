import json

import pytest

from subnet_upgrade_radar.blob_archive_pruning_estimator import (
    DEFAULT_WINDOWS_DAYS,
    SECONDS_PER_DAY,
    BlobRow,
    PruningEstimate,
    WindowEstimate,
    estimate_blob_pruning,
)

NOW = 1_800_000_000
DAY = SECONDS_PER_DAY


def _ago(days: int) -> int:
    return NOW - days * DAY


def _fixture_rows() -> list[BlobRow]:
    return [
        BlobRow("public-repo-scan-1", "succeeded", 1_000, _ago(40)),
        BlobRow("public-repo-scan-2", "failed", 200, _ago(20)),
        BlobRow("private-repo-scan-1", "cancelled", 30, _ago(10)),
        BlobRow("private-repo-scan-2", "expired", 4, _ago(1)),
        BlobRow("graded-run-1", "running", 50_000),
        BlobRow("graded-run-2", "queued", 7_000),
    ]


def test_default_windows_report_reclaimable_bytes():
    estimate = estimate_blob_pruning(_fixture_rows(), now=NOW)

    assert [w.window_days for w in estimate.windows] == list(DEFAULT_WINDOWS_DAYS)
    assert estimate.for_window(7) == WindowEstimate(7, 3, 1_230, 1, 4)
    assert estimate.for_window(14) == WindowEstimate(14, 2, 1_200, 2, 34)
    assert estimate.for_window(30) == WindowEstimate(30, 1, 1_000, 3, 234)


def test_active_rows_are_preserved_regardless_of_window():
    estimate = estimate_blob_pruning(_fixture_rows(), now=NOW, windows_days=[1])

    assert estimate.active_rows == 2
    assert estimate.active_bytes == 57_000
    window = estimate.for_window(1)
    assert window.reclaimable_bytes == 1_234
    assert window.reclaimable_bytes + window.retained_terminal_bytes == estimate.terminal_bytes
    assert estimate.total_bytes - window.reclaimable_bytes == 57_000


def test_only_active_rows_reclaim_nothing():
    rows = [BlobRow("graded-run", "pending", 10), BlobRow("graded-run-b", "running", 5)]
    estimate = estimate_blob_pruning(rows, now=NOW)

    assert all(w.reclaimable_bytes == 0 and w.prunable_rows == 0 for w in estimate.windows)
    assert estimate.terminal_rows == 0
    assert estimate.total_bytes == 15


def test_empty_rows_yield_zero_estimate():
    estimate = estimate_blob_pruning([], now=NOW)

    assert estimate == PruningEstimate(
        now=NOW,
        active_rows=0,
        active_bytes=0,
        terminal_rows=0,
        terminal_bytes=0,
        windows=tuple(WindowEstimate(d, 0, 0, 0, 0) for d in DEFAULT_WINDOWS_DAYS),
    )


def test_window_boundary_is_inclusive():
    rows = [
        BlobRow("at-boundary", "succeeded", 100, _ago(7)),
        BlobRow("one-second-short", "succeeded", 1, _ago(7) + 1),
    ]
    window = estimate_blob_pruning(rows, now=NOW, windows_days=[7]).for_window(7)

    assert window.prunable_rows == 1
    assert window.reclaimable_bytes == 100


def test_windows_are_sorted_and_custom_windows_supported():
    estimate = estimate_blob_pruning(_fixture_rows(), now=NOW, windows_days=(30, 7, 60))

    assert [w.window_days for w in estimate.windows] == [7, 30, 60]
    assert estimate.for_window(60).reclaimable_bytes == 0
    with pytest.raises(KeyError):
        estimate.for_window(14)


def test_mapping_rows_match_dataclass_rows():
    rows = _fixture_rows()
    mappings = [
        {
            "row_id": r.row_id,
            "status": r.status,
            "payload_bytes": r.payload_bytes,
            "finished_at": r.finished_at,
        }
        for r in rows
    ]

    assert estimate_blob_pruning(mappings, now=NOW) == estimate_blob_pruning(rows, now=NOW)


def test_result_is_deterministic_and_independent_of_row_order():
    rows = _fixture_rows()
    forward = estimate_blob_pruning(rows, now=NOW)
    backward = estimate_blob_pruning(list(reversed(rows)), now=NOW)

    assert forward == backward
    assert json.dumps(forward.to_dict()) == json.dumps(backward.to_dict())
    assert rows == _fixture_rows()


def test_to_dict_layout():
    data = estimate_blob_pruning(_fixture_rows(), now=NOW, windows_days=[30]).to_dict()

    assert data == {
        "now": NOW,
        "active_rows": 2,
        "active_bytes": 57_000,
        "terminal_rows": 4,
        "terminal_bytes": 1_234,
        "total_bytes": 58_234,
        "windows": [
            {
                "window_days": 30,
                "prunable_rows": 1,
                "reclaimable_bytes": 1_000,
                "retained_terminal_rows": 3,
                "retained_terminal_bytes": 234,
            }
        ],
    }


def test_accepts_generator_input():
    estimate = estimate_blob_pruning((row for row in _fixture_rows()), now=NOW)
    assert estimate.terminal_rows == 4


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"row_id": "", "status": "succeeded", "payload_bytes": 1, "finished_at": 0}, ValueError),
        ({"row_id": 7, "status": "succeeded", "payload_bytes": 1, "finished_at": 0}, TypeError),
        ({"row_id": "r", "status": "archived", "payload_bytes": 1, "finished_at": 0}, ValueError),
        ({"row_id": "r", "status": None, "payload_bytes": 1, "finished_at": 0}, TypeError),
        ({"row_id": "r", "status": "succeeded", "payload_bytes": -1, "finished_at": 0}, ValueError),
        ({"row_id": "r", "status": "succeeded", "payload_bytes": 1.5, "finished_at": 0}, TypeError),
        ({"row_id": "r", "status": "succeeded", "payload_bytes": True, "finished_at": 0}, TypeError),
        ({"row_id": "r", "status": "succeeded", "payload_bytes": 1}, ValueError),
        ({"row_id": "r", "status": "failed", "payload_bytes": 1, "finished_at": -5}, ValueError),
        ({"row_id": "r", "status": "failed", "payload_bytes": 1, "finished_at": "0"}, TypeError),
        ({"row_id": "r", "status": "running", "payload_bytes": 1, "finished_at": 0}, ValueError),
    ],
)
def test_invalid_rows_rejected(kwargs, error):
    with pytest.raises(error):
        BlobRow(**kwargs)


def test_mapping_missing_keys_rejected():
    with pytest.raises(ValueError, match="payload_bytes"):
        estimate_blob_pruning([{"row_id": "r", "status": "running"}], now=NOW)


def test_duplicate_row_ids_rejected():
    rows = [BlobRow("dup", "running", 1), BlobRow("dup", "succeeded", 2, _ago(9))]
    with pytest.raises(ValueError, match="duplicate"):
        estimate_blob_pruning(rows, now=NOW)


def test_row_finished_after_now_rejected():
    with pytest.raises(ValueError, match="after now"):
        estimate_blob_pruning([BlobRow("r", "succeeded", 1, NOW + 1)], now=NOW)


@pytest.mark.parametrize("rows", ["rows", {"row_id": "r"}, [42], [("r", "running", 1)]])
def test_bad_row_containers_rejected(rows):
    with pytest.raises(TypeError):
        estimate_blob_pruning(rows, now=NOW)


@pytest.mark.parametrize("now, error", [(-1, ValueError), (1.0, TypeError), (True, TypeError)])
def test_invalid_now_rejected(now, error):
    with pytest.raises(error):
        estimate_blob_pruning([], now=now)


@pytest.mark.parametrize(
    "windows, error",
    [
        ([], ValueError),
        ([0], ValueError),
        ([-7], ValueError),
        ([7, 7], ValueError),
        ([7.0], TypeError),
        ([True], TypeError),
        ("7", TypeError),
    ],
)
def test_invalid_windows_rejected(windows, error):
    with pytest.raises(error):
        estimate_blob_pruning([], now=NOW, windows_days=windows)
