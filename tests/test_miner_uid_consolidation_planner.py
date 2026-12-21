import pytest

from subnet_upgrade_radar.miner_uid_consolidation_planner import (
    plan_consolidation,
    render_markdown,
)

W = [{"worker_id": "w1", "uid": 1}, {"worker_id": "w2", "uid": 1}]


def test_ready_when_all_on_primary_and_no_arrears():
    p = plan_consolidation(1, W)
    assert p["status"] == "ready"
    assert p["blockers"] == []
    assert p["primary_workers"] == ["w1", "w2"]
    assert p["label"] == "Graded"


def test_ready_with_cleared_retiring_uid():
    p = plan_consolidation(1, W, [{"uid": 5, "pending": 0}])
    assert p["status"] == "ready"
    assert p["retiring"] == [{"uid": 5, "workers": [], "pending": 0}]


def test_blocked_by_pending_arrears():
    p = plan_consolidation(1, W, [{"uid": 5, "pending": 7}, {"uid": 3, "pending": 2}])
    assert p["status"] == "blocked"
    assert p["total_pending"] == 9
    assert [r["uid"] for r in p["retiring"]] == [3, 5]
    assert "uid 5 has pending arrears 7 above limit 0" in p["blockers"]


def test_tolerance_allows_small_arrears():
    p = plan_consolidation(1, W, [{"uid": 5, "pending": 2}], max_pending=2)
    assert p["status"] == "ready"


def test_blocked_by_worker_on_retiring_uid():
    ws = W + [{"worker_id": "w0", "uid": 4}]
    p = plan_consolidation(1, ws)
    assert p["status"] == "blocked"
    assert p["blockers"] == ["uid 4 still served by: w0"]


def test_blocked_without_primary_worker():
    p = plan_consolidation(1, [])
    assert p["status"] == "blocked"
    assert p["blockers"] == ["primary uid 1 has no worker"]


def test_primary_arrears_ignored():
    p = plan_consolidation(1, W, [{"uid": 1, "pending": 50}])
    assert p["status"] == "ready"
    assert p["retiring"] == []


def test_deterministic_and_order_independent():
    a = plan_consolidation(1, W + [{"worker_id": "x", "uid": 2}], [{"uid": 3, "pending": 1}])
    b = plan_consolidation(1, [{"worker_id": "x", "uid": 2}] + W[::-1], [{"uid": 3, "pending": 1}])
    assert a == b
    assert render_markdown(a) == render_markdown(b)


def test_render_markdown():
    out = render_markdown(plan_consolidation(1, W, [{"uid": 5, "pending": 3}]))
    assert "Status: blocked" in out
    assert "Retiring UID 5: pending 3, workers none" in out
    assert out.rstrip().endswith("The Ormas team")


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((True, W), {}),
        ((-1, W), {}),
        ((1, "abc"), {}),
        ((1, [5]), {}),
        ((1, [{"worker_id": "", "uid": 1}]), {}),
        ((1, [{"worker_id": "a", "uid": "1"}]), {}),
        ((1, [{"worker_id": "a", "uid": 1}, {"worker_id": "a", "uid": 2}]), {}),
        ((1, W, [{"uid": 2, "pending": -1}]), {}),
        ((1, W, [{"uid": 2, "pending": 1.5}]), {}),
        ((1, W, [{"uid": 2, "pending": 1}, {"uid": 2, "pending": 1}]), {}),
        ((1, W, "x"), {}),
        ((1, W), {"max_pending": -1}),
    ],
)
def test_invalid_inputs(args, kwargs):
    with pytest.raises(ValueError):
        plan_consolidation(*args, **kwargs)
