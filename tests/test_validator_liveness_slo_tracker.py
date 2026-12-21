"""Tests for the validator weight-submission liveness SLO tracker."""
import unittest
from fractions import Fraction

from subnet_upgrade_radar.validator_liveness_slo_tracker import (
    age_distribution, evaluate, percentile,
)


def subs(*pairs):
    return [{"validator": v, "block": b} for v, b in pairs]


class PercentileTests(unittest.TestCase):
    def test_nearest_rank(self):
        vals = list(range(1, 11))
        self.assertEqual(percentile(vals, 50), 5)
        self.assertEqual(percentile(vals, 90), 9)
        self.assertEqual(percentile(vals, 100), 10)
        self.assertEqual(percentile(vals, 0), 1)

    def test_empty_and_invalid(self):
        self.assertIsNone(percentile([], 50))
        with self.assertRaises(ValueError):
            percentile([1], 101)

    def test_distribution(self):
        d = age_distribution([4, 0, 2])
        self.assertEqual((d.count, d.minimum, d.maximum, d.mean), (3, 0, 4, 2.0))
        self.assertEqual(d.as_dict()["percentiles"]["p50"], 2)
        self.assertIsNone(age_distribution([]).mean)
        with self.assertRaises(ValueError):
            age_distribution([-1])


class EvaluateTests(unittest.TestCase):
    def test_basic_epoch(self):
        r = evaluate(
            subs(("a", 95), ("b", 50), ("a", 10)),
            ["a", "b", "c"], 100, first=0, last=0, max_age=10,
        )
        e = r.epochs[0]
        self.assertEqual(e.reference_block, 99)
        self.assertEqual((e.live, e.stale, e.missing), (1, 1, 1))
        self.assertEqual(e.stale_validators, ("b",))
        self.assertEqual(e.missing_validators, ("c",))
        self.assertAlmostEqual(e.coverage, 1 / 3)
        self.assertFalse(e.quorum_met)
        self.assertEqual(e.ages.minimum, 4)
        self.assertEqual(e.ages.maximum, 49)

    def test_carry_across_epochs_and_future_ignored(self):
        r = evaluate(subs(("a", 5), ("a", 150)), ["a"], 100, first=0, last=1,
                     max_age=100)
        self.assertEqual(r.epochs[0].ages.minimum, 94)
        self.assertEqual(r.epochs[1].ages.minimum, 49)
        self.assertTrue(all(e.quorum_met for e in r.epochs))

    def test_stake_weighted_quorum(self):
        v = {"big": 70, "s1": 15, "s2": 15}
        r = evaluate(subs(("big", 99)), v, 100, first=0, last=0, max_age=5)
        self.assertEqual(r.epochs[0].coverage, 0.7)
        self.assertTrue(r.epochs[0].quorum_met)
        r2 = evaluate(subs(("s1", 99), ("s2", 99)), v, 100, first=0, last=0,
                      max_age=5)
        self.assertFalse(r2.epochs[0].quorum_met)

    def test_exact_quorum_boundary_and_age_boundary(self):
        r = evaluate(subs(("a", 89), ("b", 89), ("c", 80)), ["a", "b", "c"],
                     100, first=0, last=0, max_age=10)
        e = r.epochs[0]
        self.assertEqual(e.live, 2)  # age 10 is live, age 19 is stale
        self.assertTrue(e.quorum_met)  # 2/3 >= 2/3

    def test_slo_over_epochs(self):
        s = subs(("a", 99), ("a", 299))
        r = evaluate(s, ["a"], 100, first=0, last=3, max_age=10,
                     slo_target=Fraction(1, 2))
        self.assertEqual([e.quorum_met for e in r.epochs],
                         [True, False, True, False])
        self.assertEqual(r.epochs_met, 2)
        self.assertEqual(r.compliance, 0.5)
        self.assertTrue(r.slo_met)
        self.assertEqual(r.worst_coverage, 0.0)
        r2 = evaluate(s, ["a"], 100, first=0, last=3, max_age=10)
        self.assertFalse(r2.slo_met)

    def test_epoch_mapping(self):
        r = evaluate(subs(("a", 7)), ["a"], {5: 10, 2: 4}, max_age=3)
        self.assertEqual([e.epoch for e in r.epochs], [2, 5])
        self.assertEqual(r.epochs[0].missing, 1)
        self.assertTrue(r.epochs[1].quorum_met)

    def test_unknown_validator_ignored_and_deterministic(self):
        s = subs(("zzz", 99), ("a", 99))
        a = evaluate(s, ["a"], 100, first=0, last=0).as_dict()
        b = evaluate(list(reversed(s)), ["a"], 100, first=0, last=0).as_dict()
        self.assertEqual(a, b)
        self.assertEqual(a["epochs"][0]["live"], 1)

    def test_empty_inputs(self):
        r = evaluate([], [], 100, first=0, last=1)
        self.assertFalse(r.epochs[0].quorum_met)
        self.assertFalse(r.slo_met)
        r = evaluate([], ["a"], {})
        self.assertEqual(r.epochs, ())
        self.assertFalse(r.slo_met)
        self.assertIsNone(r.worst_coverage)

    def test_zero_stake_total(self):
        r = evaluate(subs(("a", 9)), {"a": 0}, 10, first=0, last=0)
        self.assertEqual(r.epochs[0].coverage, 0.0)
        self.assertFalse(r.epochs[0].quorum_met)

    def test_validation_errors(self):
        bad = [
            dict(submissions=[{"validator": "a", "block": -1}], validators=["a"], epochs=10),
            dict(submissions=[{"validator": "", "block": 1}], validators=["a"], epochs=10),
            dict(submissions=[{"validator": "a", "block": True}], validators=["a"], epochs=10),
            dict(submissions=[1], validators=["a"], epochs=10),
            dict(submissions=[], validators="abc", epochs=10),
            dict(submissions=[], validators={"a": -1}, epochs=10),
            dict(submissions=[], validators={"a": float("nan")}, epochs=10),
            dict(submissions=[], validators=["a", "a"], epochs=10),
            dict(submissions=[], validators=["a"], epochs=0),
            dict(submissions=[], validators=["a"], epochs=10, last=None),
            dict(submissions=[], validators=["a"], epochs={1: 5, 2: 5}),
            dict(submissions=[], validators=["a"], epochs=10, max_age=-1),
            dict(submissions=[], validators=["a"], epochs=10, quorum=2),
        ]
        for kw in bad:
            kw = dict(kw)
            kw.setdefault("last", 0)
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    evaluate(**kw)


if __name__ == "__main__":
    unittest.main()
