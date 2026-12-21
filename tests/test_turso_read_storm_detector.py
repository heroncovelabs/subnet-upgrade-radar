import pytest

from subnet_upgrade_radar.turso_read_storm_detector import (
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    QueryPattern,
    QueryStat,
    ReadStormReport,
    coerce_query_stats,
    detect_read_storms,
    normalize_sql,
    parse_query_inspect,
    rank_read_patterns,
    render_report,
)

INSPECT_TEXT = """\
QUERY                                          ROWS READ    ROWS WRITTEN    EXECUTIONS
---------------------------------------------  -----------  --------------  ----------
SELECT * FROM events                           1,200,000    0               40
SELECT * FROM users WHERE id = 7               12           0               12
SELECT * FROM users WHERE id = 9               8            0               8
INSERT INTO events (kind) VALUES ('graded')    0            500             500
SELECT  count(*)  FROM  sessions               90,000       0               3
"""


def _stat(query, read, written=0, executions=1):
    return QueryStat(query=query, rows_read=read, rows_written=written, executions=executions)


# normalize_sql


def test_normalize_replaces_literals_and_collapses_whitespace():
    assert (
        normalize_sql("SELECT *\n  FROM Users WHERE id = 42 AND name = 'O''Neil';")
        == "select * from users where id = ? and name = ?"
    )


def test_normalize_collapses_in_lists_and_keeps_identifier_digits():
    assert (
        normalize_sql("SELECT c1 FROM t2 WHERE id IN (1, 2, 3.5)")
        == "select c1 from t2 where id in (?)"
    )


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        normalize_sql(42)


# parse_query_inspect


def test_parse_reads_rows_with_separators_and_executions():
    stats = parse_query_inspect(INSPECT_TEXT)
    assert len(stats) == 5
    assert stats[0] == QueryStat("SELECT * FROM events", 1_200_000, 0, 40)
    assert stats[3] == QueryStat("INSERT INTO events (kind) VALUES ('graded')", 0, 500, 500)


def test_parse_folds_double_spaces_back_into_query_column():
    stats = parse_query_inspect(INSPECT_TEXT)
    assert normalize_sql(stats[4].query) == "select count(*) from sessions"
    assert stats[4].rows_read == 90_000


def test_parse_handles_query_last_and_tab_separated():
    text = "ROWS WRITTEN\tROWS READ\tQUERY\n3\t10\tUPDATE t SET a = 1\n"
    assert parse_query_inspect(text) == [QueryStat("UPDATE t SET a = 1", 10, 3, 1)]


def test_parse_empty_text_returns_empty_list():
    assert parse_query_inspect("") == []
    assert parse_query_inspect("\n  \n") == []


def test_parse_header_only_returns_empty_list():
    assert parse_query_inspect("QUERY  ROWS READ  ROWS WRITTEN\n") == []


def test_parse_rejects_missing_header_column():
    with pytest.raises(ValueError, match="rows_written"):
        parse_query_inspect("QUERY  ROWS READ\nSELECT 1  4\n")


def test_parse_rejects_duplicate_column():
    with pytest.raises(ValueError, match="duplicate"):
        parse_query_inspect("QUERY  SQL  ROWS READ  ROWS WRITTEN\n")


@pytest.mark.parametrize("cell", ["-5", "abc", "1.5", ""])
def test_parse_rejects_malformed_counts(cell):
    text = f"ROWS READ\tROWS WRITTEN\tQUERY\n{cell}\t0\tSELECT 1\n"
    with pytest.raises(ValueError):
        parse_query_inspect(text)


def test_parse_rejects_short_row():
    with pytest.raises(ValueError, match="line 2"):
        parse_query_inspect("QUERY  ROWS READ  ROWS WRITTEN\nSELECT 1  4\n")


def test_parse_rejects_zero_executions():
    text = "QUERY  ROWS READ  ROWS WRITTEN  COUNT\nSELECT 1  4  0  0\n"
    with pytest.raises(ValueError, match="executions"):
        parse_query_inspect(text)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_query_inspect(b"QUERY")


# QueryStat / coerce_query_stats


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"query": "", "rows_read": 1, "rows_written": 0}, ValueError),
        ({"query": None, "rows_read": 1, "rows_written": 0}, ValueError),
        ({"query": "q", "rows_read": -1, "rows_written": 0}, ValueError),
        ({"query": "q", "rows_read": 1, "rows_written": -1}, ValueError),
        ({"query": "q", "rows_read": True, "rows_written": 0}, TypeError),
        ({"query": "q", "rows_read": 1.0, "rows_written": 0}, TypeError),
        ({"query": "q", "rows_read": 1, "rows_written": 0, "executions": 0}, ValueError),
    ],
)
def test_query_stat_validation(kwargs, error):
    with pytest.raises(error):
        QueryStat(**kwargs)


def test_coerce_accepts_mappings_and_records():
    record = _stat("SELECT 1", 1)
    stats = coerce_query_stats([record, {"query": "SELECT 2", "rows_read": 2, "rows_written": 0}])
    assert stats == [record, QueryStat("SELECT 2", 2, 0, 1)]


def test_coerce_rejects_missing_keys_and_bad_items():
    with pytest.raises(ValueError, match="rows_written"):
        coerce_query_stats([{"query": "q", "rows_read": 1}])
    with pytest.raises(TypeError):
        coerce_query_stats([("q", 1, 0)])
    with pytest.raises(TypeError):
        coerce_query_stats({"query": "q"})
    with pytest.raises(TypeError):
        coerce_query_stats("SELECT 1")


# rank_read_patterns


def test_rank_groups_literal_variants_and_orders_by_rows_read():
    patterns = rank_read_patterns(parse_query_inspect(INSPECT_TEXT), top_n=3)
    assert [p.pattern for p in patterns] == [
        "select * from events",
        "select count(*) from sessions",
        "select * from users where id = ?",
    ]
    users = patterns[2]
    assert (users.rows_read, users.executions, users.read_write_ratio) == (20, 20, None)
    assert users.rows_per_execution == 1.0


def test_rank_breaks_ties_by_pattern_and_computes_ratios():
    patterns = rank_read_patterns(
        [_stat("SELECT b FROM t", 10, 4), _stat("SELECT a FROM t", 10, 3), _stat("SELECT 1", 0)]
    )
    assert patterns == [
        QueryPattern("select a from t", 10, 3, 1, 0.5, 3.3333),
        QueryPattern("select b from t", 10, 4, 1, 0.5, 2.5),
        QueryPattern("select ?", 0, 0, 1, 0.0, None),
    ]


def test_rank_with_no_reads_has_zero_share():
    assert rank_read_patterns([_stat("DELETE FROM t", 0, 5)])[0].read_share == 0.0


def test_rank_rejects_bad_top_n():
    with pytest.raises(ValueError):
        rank_read_patterns([], top_n=0)
    with pytest.raises(TypeError):
        rank_read_patterns([], top_n="3")


# detect_read_storms


def test_detect_from_text_reports_totals_and_scan_alerts():
    report = detect_read_storms(INSPECT_TEXT)
    assert report.total_rows_read == 1_290_020
    assert report.total_rows_written == 500
    assert report.read_write_ratio == 2580.04
    assert [a.pattern for a in report.scan_alerts] == [
        "select * from events",
        "select count(*) from sessions",
    ]
    events, sessions = report.scan_alerts
    assert events.table == "events"
    assert events.rows_per_execution == 30_000.0
    assert events.severity == SEVERITY_CRITICAL
    assert events.reasons == ("SELECT without WHERE or LIMIT",)
    assert sessions.severity == SEVERITY_WARNING
    assert report.has_critical


def test_detect_filtered_queries_are_not_alerted_without_table_rows():
    report = detect_read_storms([_stat("SELECT * FROM logs WHERE level = 'x'", 50_000, 0, 1)])
    assert report.scan_alerts == ()
    assert report.read_write_ratio is None


def test_detect_coverage_rule_uses_table_rows_case_insensitively():
    stats = [_stat("SELECT * FROM Logs WHERE level = 'x'", 9_500, 0, 1), _stat("SELECT 1", 1, 1)]
    report = detect_read_storms(stats, table_rows={"LOGS": 10_000})
    (alert,) = report.scan_alerts
    assert alert.table == "logs"
    assert alert.reasons == ("reads 95% of table logs per execution",)
    assert alert.severity == SEVERITY_CRITICAL


def test_detect_respects_min_rows_per_execution():
    stats = [_stat("SELECT * FROM t", 5_000, 0, 10)]
    assert detect_read_storms(stats).scan_alerts == ()
    assert len(detect_read_storms(stats, min_rows_per_execution=500).scan_alerts) == 1


def test_detect_limit_clause_is_not_a_full_scan():
    stats = [_stat("SELECT * FROM t LIMIT 5000", 5_000)]
    assert detect_read_storms(stats).scan_alerts == ()


def test_detect_alerts_consider_patterns_beyond_top_n():
    stats = [_stat("SELECT * FROM big WHERE a = 1", 10**7), _stat("SELECT * FROM t", 2_000)]
    report = detect_read_storms(stats, top_n=1)
    assert [p.pattern for p in report.top_patterns] == ["select * from big where a = ?"]
    assert [a.pattern for a in report.scan_alerts] == ["select * from t"]
    assert not report.has_critical


def test_detect_empty_input():
    report = detect_read_storms([])
    assert report == ReadStormReport(0, 0, None, (), ())


def test_detect_is_deterministic_and_order_independent():
    stats = parse_query_inspect(INSPECT_TEXT)
    assert detect_read_storms(stats) == detect_read_storms(list(reversed(stats)))


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"top_n": 0}, ValueError),
        ({"min_rows_per_execution": -1}, ValueError),
        ({"coverage": 0}, ValueError),
        ({"coverage": 1.5}, ValueError),
        ({"coverage": "0.9"}, TypeError),
        ({"critical_share": True}, TypeError),
        ({"table_rows": [("t", 1)]}, TypeError),
        ({"table_rows": {"t": -1}}, ValueError),
        ({"table_rows": {"": 1}}, ValueError),
    ],
)
def test_detect_rejects_invalid_options(kwargs, error):
    with pytest.raises(error):
        detect_read_storms([], **kwargs)


# render_report


def test_render_report_lists_patterns_alerts_and_signature():
    text = render_report(detect_read_storms(INSPECT_TEXT, top_n=2))
    lines = text.splitlines()
    assert lines[0] == "Turso read-storm report"
    assert "Read/write ratio: 2580.04" in lines
    assert "  1. 1200000 rows read (93.0%), r/w n/a (no writes): select * from events" in lines
    assert (
        "  [CRITICAL] select * from events -- 30000 rows/execution; "
        "SELECT without WHERE or LIMIT"
    ) in lines
    assert lines[-1] == "-- The Ormas team"


def test_render_empty_report():
    text = render_report(detect_read_storms([]))
    assert text.count("  (none)") == 2
    assert "Read/write ratio: n/a (no writes)" in text


def test_render_rejects_wrong_type():
    with pytest.raises(TypeError):
        render_report({})
