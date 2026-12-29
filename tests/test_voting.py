import unittest
from types import SimpleNamespace

import numpy as np

from scripts.voting import calibration, compare, exact_mcnemar, paired_indices, vote


class VotingTests(unittest.TestCase):
    def test_calibration(self):
        items = [SimpleNamespace(answer="B"), SimpleNamespace(answer="A")]
        calls = {m: [{"vote": x} for x in votes] for m, votes in
                 zip(("qwen4", "gemma", "llama"), (("B", None), ("B", "A"), ("C", "B")))}
        scores = calibration(items, calls)
        self.assertEqual(scores, dict(qwen4=1, gemma=2, llama=0))
        self.assertEqual(vote({"qwen4": "A", "gemma": "B"}, scores, False), "B")
        with self.assertRaises(ValueError):
            calibration(items[:1], calls)

    def test_abstentions_and_rank(self):
        scores = dict(a=1, b=2, c=4)
        for weighted in (False, True):
            self.assertIsNone(vote(dict(a=None, c=None), scores, weighted))
            self.assertEqual(vote(dict(c=None, a="X", b="Y"), scores, weighted), "Y")
            self.assertEqual(vote(dict(b="B", a="A"), dict(a=1, b=1), weighted), "A")
        votes = dict(a="X", b="X", c="Y")
        self.assertEqual(vote(votes, scores, False), "X")
        self.assertEqual(vote(votes, scores, True), "Y")
        self.assertEqual(vote(votes, dict(a=1, b=2, c=3), True), "Y")

    def test_paired(self):
        indices = paired_indices(["a", "b", "b"], 200)
        self.assertTrue(np.all((indices == 0).sum(axis=1) == 1))
        self.assertTrue(np.array_equal(indices, paired_indices(["a", "b", "b"], 200)))
        gold = np.array(["A"]*3, dtype=object)
        ref = np.array([False, True, False])
        result = compare(["A", None, "B"], gold, ref, indices)
        self.assertEqual((result["gains"], result["losses"], result["delta_pp"]), (1, 1, 0))
        self.assertIsNone(compare(["B", "A", "C"], gold, ref, indices)["ci_low_pp"])
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(5, 0), 0.0625)
