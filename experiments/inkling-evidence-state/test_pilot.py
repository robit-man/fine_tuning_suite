"""Regression checks for the pilot's verification boundaries."""

import multiprocessing
import unittest

from cases import PARTITIONS, fingerprint, make
from feedback_bench import observe, visible_examples
from repair_bench import read_component, verify
from visible_selection import prefer_revision


class PilotTest(unittest.TestCase):
    def test_pairs_same_issue_opposite_evidence(self):
        scores = set()
        for split in PARTITIONS:
            episodes = make(split, 48)
            self.assertEqual(fingerprint(episodes), fingerprint(make(split, 48)))
            families = {case.family for case in episodes}
            self.assertTrue(scores.isdisjoint(families))
            scores.update(families)
            pairs = {}
            for case in episodes:
                self.assertEqual(case.trace()[-1][0], 2 if case.control else case.faulty)
                if not case.control:
                    pair = case.key.rsplit("-", 1)[0]
                    pairs.setdefault(pair, []).append(case)
            for first, second in pairs.values():
                self.assertEqual(first.goal, second.goal)
                self.assertNotEqual(first.trace()[-1][0], second.trace()[-1][0])

    def test_mutation_and_repair_checks(self):
        for split in PARTITIONS:
            for case in make(split, 1)[:2]:
                target = case.faulty
                mutation = read_component(case, target)
                self.assertFalse(verify(case, target, mutation))
                self.assertTrue(verify(case, target, case.source(repaired=True)))

    def test_examples_come_from_task(self):
        text = ">>> foo([2])\n3\n\nassert set(foo([1])) == set([2])\nassert foo(secret()) == 1"
        self.assertEqual(visible_examples(text, "foo"), ["foo([2]) == 3", "set(foo([1])) == set([2])"])
        actual = observe("def f(a): return a + 1", ["f(2) == 3", "f(2) == 5"])
        self.assertEqual([row["passes"] for row in actual], [True, False])

    def test_revision_requires_an_observed_fix_without_regression(self):
        self.assertTrue(prefer_revision([False, True], [True, True]))
        self.assertFalse(prefer_revision([False, True], [True, False]))
        self.assertFalse(prefer_revision([True], [True]))
        self.assertFalse(prefer_revision([], []))


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    unittest.main()
