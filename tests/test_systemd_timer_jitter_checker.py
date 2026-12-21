import pytest

from subnet_upgrade_radar.systemd_timer_jitter_checker import (
    check_cadence,
    parse_runs,
    render_markdown,
    summarize,
)


def r(start, end=None, host="h1", unit="a.timer"):
    d = {"host": host, "unit": unit, "start": start}
    if end is not None:
        d["end"] = end
    return d


def test_clean_cadence():
    assert check_cadence([r(0), r(60), r(120)], 60) == []
    assert summarize([])["status"] == "ok"


def test_skipped_ticks():
    f = check_cadence([r(0), r(180)], 60)
    assert [(x.kind, x.missed_ticks) for x in f] == [("skipped", 2)]


def test_overlap():
    f = check_cadence([r(0, 70), r(60)], 60)
    assert [x.kind for x in f] == ["overlap"]


def test_slow_drift_and_tolerance():
    runs = [r(0), r(70)]
    f = check_cadence(runs, 60)
    assert f[0].kind == "slow" and f[0].drift_s == 10
    assert check_cadence(runs, 60, drift_tolerance_s=10) == []


def test_hosts_isolated_and_sorted():
    runs = [r(0, host="b"), r(500, host="a"), r(0, host="a"), r(60, host="b")]
    f = check_cadence(runs, 60)
    assert [(x.host, x.kind) for x in f] == [("a", "skipped")]
    s = summarize(f)
    assert s["status"] == "fail" and s["hosts"] == {"a": 1}


def test_unsorted_input():
    assert check_cadence([r(120), r(0), r(60)], 60) == []


@pytest.mark.parametrize("bad", [
    {"host": "", "unit": "u", "start": 1},
    {"host": "h", "unit": "u", "start": True},
    {"host": "h", "unit": "u", "start": float("nan")},
    {"host": "h", "unit": "u", "start": 5, "end": 1},
    {"host": "h", "unit": None, "start": 1},
])
def test_invalid_runs(bad):
    with pytest.raises(ValueError):
        parse_runs([bad])


def test_non_mapping_run():
    with pytest.raises(ValueError):
        parse_runs([5])


@pytest.mark.parametrize("kw", [
    {"interval_s": 0}, {"interval_s": -1}, {"interval_s": True},
    {"interval_s": 60, "skip_factor": 1},
    {"interval_s": 60, "drift_tolerance_s": -1},
])
def test_invalid_options(kw):
    interval = kw.pop("interval_s")
    with pytest.raises(ValueError):
        check_cadence([], interval, **kw)


def test_markdown_epoch_timestamps_exact():
    base = 1766188800
    text = render_markdown(check_cadence([r(base), r(base + 180)], 60))
    assert f"| {base + 180} |" in text
    assert "e+" not in text


def test_markdown():
    text = render_markdown(check_cadence([r(0), r(180)], 60))
    assert "Graded status: fail" in text and "| h1 | a.timer | skipped |" in text
    assert text.rstrip().endswith("The Ormas team")
    assert "No cadence findings." in render_markdown([])
