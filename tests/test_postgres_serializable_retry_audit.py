import pytest

from subnet_upgrade_radar.postgres_serializable_retry_audit import (
    RetryAuditReport,
    RetryEvent,
    audit_retry_log,
    parse_retry_log_line,
    percentile,
    render_markdown,
)


def _events() -> list[object]:
    return [
        "txn=t1 table=public.orders sqlstate=40001",
        "txn=t1 table=public.orders sqlstate=40001",
        "txn=t1 table=public.orders sqlstate=40P01",
        {"txn": "t2", "table": "public.orders", "sqlstate": "40001"},
        RetryEvent(txn="t3", table="public.orders", sqlstate="40001"),
        "txn=t3 table=public.ledger sqlstate=40p01",
        "txn=t4 table=public.ledger sqlstate=40001",
        "txn=t5 table=public.audit sqlstate=23505",
    ]


def test_percentile_nearest_rank():
    assert percentile([], 50) == 0
    assert percentile([7], 95) == 7
    assert percentile([4, 1, 3, 2], 50) == 2
    assert percentile([4, 1, 3, 2], 95) == 4
    assert percentile(range(1, 21), 95) == 19
    assert percentile(range(1, 101), 100) == 100


@pytest.mark.parametrize("pct", [0, -1, 101, float("nan"), float("inf")])
def test_percentile_rejects_out_of_range(pct):
    with pytest.raises(ValueError):
        percentile([1, 2], pct)


def test_percentile_rejects_non_numeric():
    with pytest.raises(TypeError):
        percentile([1], True)
    with pytest.raises(TypeError):
        percentile([1], "50")


def test_parse_line_any_order_and_extra_keys():
    event = parse_retry_log_line("sqlstate=40p01 pid=42 table=public.orders txn=abc")
    assert event == RetryEvent(txn="abc", table="public.orders", sqlstate="40P01")


@pytest.mark.parametrize(
    "line",
    [
        "txn=t1 table=public.orders",
        "txn=t1 table=public.orders sqlstate=4001",
        "txn=t1 table=public.orders sqlstate=40001 junk",
        "txn=t1 table= sqlstate=40001",
        "=x txn=t1 table=t sqlstate=40001",
        "",
    ],
)
def test_parse_line_rejects_malformed(line):
    with pytest.raises(ValueError):
        parse_retry_log_line(line)


def test_parse_line_rejects_non_str():
    with pytest.raises(TypeError):
        parse_retry_log_line(b"txn=t1 table=t sqlstate=40001")


def test_audit_summarises_tables_and_percentiles():
    report = audit_retry_log(_events())

    assert report.total_events == 8
    assert report.ignored_events == 1
    assert report.transactions == 4
    # Per-transaction retries: t1=3, t2=1, t3=2, t4=1.
    assert report.p50_retries == 1
    assert report.p95_retries == 3

    orders, ledger = report.tables
    assert orders.table == "public.orders"
    assert orders.failures == 5
    assert orders.serialization_failures == 4
    assert orders.deadlocks == 1
    assert orders.transactions == 3
    assert orders.share == pytest.approx(0.7143)
    assert (orders.p50_retries, orders.p95_retries, orders.max_retries) == (1, 3, 3)
    assert orders.high_contention is True

    assert ledger.table == "public.ledger"
    assert ledger.failures == 2
    assert ledger.deadlocks == 1
    assert (ledger.p50_retries, ledger.p95_retries) == (1, 1)
    assert ledger.high_contention is False

    assert report.high_contention_tables == ("public.orders",)


def test_audit_thresholds_control_flagging():
    report = audit_retry_log(_events(), min_failures=2, min_share=0.2)
    assert report.high_contention_tables == ("public.orders", "public.ledger")

    report = audit_retry_log(_events(), min_failures=6, min_share=0.0)
    assert report.high_contention_tables == ()


def test_audit_orders_ties_by_table_name():
    events = [
        "txn=a table=zeta sqlstate=40001",
        "txn=b table=alpha sqlstate=40001",
    ]
    report = audit_retry_log(events)
    assert [entry.table for entry in report.tables] == ["alpha", "zeta"]


def test_audit_is_deterministic_under_reordering():
    events = _events()
    assert audit_retry_log(events) == audit_retry_log(list(reversed(events)))


def test_audit_empty_and_only_ignored_events():
    empty = audit_retry_log([])
    assert empty == RetryAuditReport(
        total_events=0, ignored_events=0, transactions=0, p50_retries=0, p95_retries=0, tables=()
    )

    ignored = audit_retry_log(["txn=t1 table=t sqlstate=23505"])
    assert ignored.total_events == 1
    assert ignored.ignored_events == 1
    assert ignored.tables == ()


def test_audit_accepts_generator():
    report = audit_retry_log(line for line in _events())
    assert report.total_events == 8


@pytest.mark.parametrize("events", ["txn=t1 table=t sqlstate=40001", {"txn": "t1"}, b"x"])
def test_audit_rejects_non_iterable_of_events(events):
    with pytest.raises(TypeError):
        audit_retry_log(events)


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (42, TypeError),
        ({"txn": "t1", "table": "t"}, ValueError),
        ({"txn": 1, "table": "t", "sqlstate": "40001"}, TypeError),
        ({"txn": "  ", "table": "t", "sqlstate": "40001"}, ValueError),
        ({"txn": "t1", "table": "t", "sqlstate": "4000!"}, ValueError),
    ],
)
def test_audit_rejects_invalid_records(record, error):
    with pytest.raises(error):
        audit_retry_log([record])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"min_failures": 0}, ValueError),
        ({"min_failures": True}, TypeError),
        ({"min_failures": 2.5}, TypeError),
        ({"min_share": -0.1}, ValueError),
        ({"min_share": 1.5}, ValueError),
        ({"min_share": float("nan")}, ValueError),
        ({"min_share": "0.5"}, TypeError),
    ],
)
def test_audit_rejects_invalid_thresholds(kwargs, error):
    with pytest.raises(error):
        audit_retry_log([], **kwargs)


def test_render_markdown():
    text = render_markdown(audit_retry_log(_events()))
    assert text.startswith("# PostgreSQL serialization retry audit\n")
    assert "- Events: 8 (1 ignored)" in text
    assert "- Retries per transaction: p50=1 p95=3" in text
    assert "| public.orders | 5 | 4 | 1 | 3 | 71.4% | 1 | 3 | yes |" in text
    assert "| public.ledger | 2 | 1 | 1 | 2 | 28.6% | 1 | 1 | no |" in text
    assert text.endswith("— The Ormas team\n")


def test_render_markdown_empty_and_invalid():
    assert "No serialization retries recorded." in render_markdown(audit_retry_log([]))
    with pytest.raises(TypeError):
        render_markdown({"tables": []})
