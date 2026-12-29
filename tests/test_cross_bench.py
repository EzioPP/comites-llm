import unittest
from types import SimpleNamespace
import numpy as np
from scripts.cross_bench import sign_test, holm, score, inference
from scripts.voting import exact_mcnemar


class PairedTests(unittest.TestCase):
    def test_cluster_permutation(self):
        self.assertEqual(sign_test([1]*3+[-1]*7+[0]),exact_mcnemar(3,7))
        self.assertEqual(sign_test([2,0]),1)
        self.assertEqual(sign_test([0]),1)
        qs=[SimpleNamespace(id=i,area='a',group='x' if i<2 else 'y') for i in range(3)]
        stats=inference(qs,[1,1,-1],np.random.default_rng(42))
        self.assertEqual(stats["units"],2)
        self.assertEqual(stats["p"],1)
        self.assertAlmostEqual(stats["delta_pp"],100/3)

    def test_holm(self):
        self.assertEqual(holm([.2,.01,.02,.9]),[.4,.04,.06,.9])

    def test_coverage(self):
        rows=[("A",None,"A","B"),("A","B","A","A"),("A","A","B","B"),
              ("A","B",None,None),("A",None,None,None)]
        stats,changes=score(rows)
        self.assertEqual(changes,[1,1,-1,0,0])
        self.assertEqual(stats["gains_on_invalid"],1)
        self.assertEqual(stats["gains_on_valid"],1)
        self.assertEqual(stats["fallback"],2)
        self.assertEqual(stats["override"],2)
        self.assertEqual(stats["oracle"],3)
