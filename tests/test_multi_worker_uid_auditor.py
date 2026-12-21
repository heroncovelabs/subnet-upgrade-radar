import unittest

from subnet_upgrade_radar.multi_worker_uid_auditor import (
    AuditReport,
    auditMultiWorkerUids,
    renderReport,
)


def rec(netuid, uid, operator, stake=0, workers=1):
    return {"netuid": netuid, "uid": uid, "operator": operator,
            "stake": stake, "workers": workers}


class AuditorTests(unittest.TestCase):
    def test_empty_is_compliant(self):
        r = auditMultiWorkerUids([])
        self.assertEqual(r, AuditReport(True, 0, 0, ()))
        self.assertIn("compliant", renderReport(r))

    def test_unique_operators_compliant(self):
        r = auditMultiWorkerUids([rec(1, 1, "a"), rec(1, 2, "b")])
        self.assertTrue(r.compliant)
        self.assertEqual(r.operator_count, 2)

    def test_same_operator_other_subnet_ok(self):
        self.assertTrue(auditMultiWorkerUids([rec(1, 1, "a"), rec(2, 1, "a")]).compliant)

    def test_duplicate_detected_primary_by_stake(self):
        r = auditMultiWorkerUids([rec(1, 5, "a", 1), rec(1, 9, "a", 7), rec(1, 3, "a", 2)])
        self.assertFalse(r.compliant)
        f = r.findings[0]
        self.assertEqual(f.primary_uid, 9)
        self.assertEqual(f.duplicate_uids, (3, 5))
        self.assertEqual(f.total_stake, 10.0)
        self.assertEqual(f.total_workers, 3)
        self.assertIn("primary UID 9", f.action)

    def test_tie_breaks_workers_then_uid(self):
        r = auditMultiWorkerUids([rec(1, 4, "a", 1, 1), rec(1, 8, "a", 1, 3)])
        self.assertEqual(r.findings[0].primary_uid, 8)
        r = auditMultiWorkerUids([rec(1, 4, "a", 1), rec(1, 2, "a", 1)])
        self.assertEqual(r.findings[0].primary_uid, 2)

    def test_order_independent_and_sorted(self):
        data = [rec(2, 1, "b"), rec(2, 2, "b"), rec(1, 1, "a"), rec(1, 2, "a")]
        r1 = auditMultiWorkerUids(data)
        r2 = auditMultiWorkerUids(reversed(data))
        self.assertEqual(r1, r2)
        self.assertEqual([f.netuid for f in r1.findings], [1, 2])

    def test_operator_whitespace_normalized(self):
        r = auditMultiWorkerUids([rec(1, 1, " a"), rec(1, 2, "a ")])
        self.assertEqual(len(r.findings), 1)

    def test_defaults(self):
        r = auditMultiWorkerUids([
            {"netuid": 1, "uid": 1, "operator": "a"},
            {"netuid": 1, "uid": 2, "operator": "a"},
        ])
        self.assertEqual(r.findings[0].total_workers, 2)
        self.assertEqual(r.findings[0].primary_uid, 1)

    def test_invalid_inputs(self):
        bad = [
            rec(True, 1, "a"), rec(-1, 1, "a"), rec(1, "x", "a"),
            rec(1, 1, ""), rec(1, 1, 5), rec(1, 1, "a", -1),
            rec(1, 1, "a", float("nan")), rec(1, 1, "a", float("inf")),
            rec(1, 1, "a", True), rec(1, 1, "a", 0, 0),
        ]
        for b in bad:
            with self.assertRaises(ValueError, msg=repr(b)):
                auditMultiWorkerUids([b])
        with self.assertRaises(ValueError):
            auditMultiWorkerUids(["nope"])

    def test_duplicate_record_rejected(self):
        with self.assertRaises(ValueError):
            auditMultiWorkerUids([rec(1, 1, "a"), rec(1, 1, "b")])

    def test_render_findings(self):
        text = renderReport(auditMultiWorkerUids([rec(1, 1, "a", 5), rec(1, 2, "a")]))
        self.assertIn("1 operator(s)", text)
        self.assertIn("Consolidate UIDs 2 onto primary UID 1", text)


if __name__ == "__main__":
    unittest.main()
