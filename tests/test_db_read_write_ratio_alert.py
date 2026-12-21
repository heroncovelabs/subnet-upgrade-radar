"""Tests for the SQLite/Turso read-to-write ratio alert."""
import pytest

from subnet_upgrade_radar.db_read_write_ratio_alert import (
    compute_ratio,
    detect,
    render_report,
)


def s(fp, read, written=0, **kw):
    return {"fingerprint": fp, "rows_read": read, "rows_written": written, **kw}


def test_compute_ratio_zero_writes():
    assert compute_ratio(500, 0) == 500.0
    assert compute_ratio(500, 5) == 100.0


def test_aggregation_and_flagging():
    r = detect([s("a", 600, 1), s("a", 600, 1), s("b", 10, 10)])
    assert r.total_fingerprints == 2
    assert r.flagged_count == 1
    top = r.top[0]
    assert (top.fingerprint, top.rows_read, top.rows_written, top.calls) == ("a", 1200, 2, 2)
    assert top.ratio == 600.0 and top.severity == "warning"


def test_ranking_and_top_n():
    data = [s("x", 5000), s("y", 9000), s("z", 9000), s("w", 2000)]
    r = detect(data, top_n=3)
    assert [t.fingerprint for t in r.top] == ["y", "z", "x"]
    assert r.flagged_count == 4


def test_min_rows_read_suppresses():
    r = detect([s("a", 500)], min_rows_read=1000)
    assert r.flagged_count == 0 and r.top == ()


def test_warning_severity():
    r = detect([s("a", 2000, 10)])
    assert r.top[0].severity == "warning"
    assert detect([s("a", 2000, 1)]).top[0].severity == "critical"


def test_deterministic_under_order():
    data = [s("a", 3000), s("b", 4000), s("c", 3000)]
    assert detect(data) == detect(list(reversed(data)))


def test_overall_totals():
    r = detect([s("a", 100, 10), s("b", 100, 10)])
    assert (r.total_rows_read, r.total_rows_written, r.overall_ratio) == (200, 20, 10.0)


def test_empty():
    r = detect([])
    assert r.top == () and r.overall_ratio == 0.0


def test_render():
    out = render_report(detect([s("q1", 5000, 1, calls=3)]))
    assert "1 of 1 fingerprints flagged" in out
    assert "1. [critical] q1 read=5000 written=1 calls=3" in out


@pytest.mark.parametrize(
    "sample",
    [
        {"rows_read": 1},
        {"fingerprint": " ", "rows_read": 1},
        {"fingerprint": "a"},
        {"fingerprint": "a", "rows_read": -1},
        {"fingerprint": "a", "rows_read": True},
        {"fingerprint": "a", "rows_read": 1.5},
        {"fingerprint": "a", "rows_read": 1, "rows_written": -2},
        {"fingerprint": "a", "rows_read": 1, "calls": 0},
        "nope",
    ],
)
def test_invalid_samples(sample):
    with pytest.raises(ValueError):
        detect([sample])


@pytest.mark.parametrize(
    "kw",
    [{"ratio_threshold": 0}, {"ratio_threshold": True}, {"min_rows_read": -1}, {"top_n": 0}],
)
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        detect([], **kw)
