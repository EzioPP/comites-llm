import unittest

from scripts.diversity import REPLICATES, pair_stats, phi_interval


class DiversityTests(unittest.TestCase):
    def test_invalid_votes_are_not_matching_answers(self):
        rows = [('A', 'A', 'A'), ('B', 'A', 'A'), ('C', None, None),
                ('D', 'D', None), ('E', 'C', 'E')]
        r = pair_stats(rows)
        self.assertEqual(r['both_valid'], 3)
        self.assertEqual(r['choice_agreement_valid'], 2/3)
        self.assertEqual(r['same_wrong_choice'], 1)
        self.assertEqual(r['correctness_agreement'], 3/5)
        self.assertAlmostEqual(r['error_phi'], 1/6)
        self.assertAlmostEqual(r['kappa_correct'], 1/6)

    def test_asymmetric_margins(self):
        r = pair_stats([('A','A','A'), ('B','B','A'), ('C','C','A'), ('D','A','A')])
        self.assertEqual(r['oracle_accuracy'], .75)
        self.assertEqual(r['only_a'], 2)
        self.assertAlmostEqual(r['error_phi'], 1/3)
        self.assertAlmostEqual(r['kappa_correct'], .2)

    def test_undefined(self):
        for rows in ([], [('A', None, None)]):
            r = pair_stats(rows)
            for field in ('error_phi', 'kappa_correct', 'choice_agreement_valid'):
                self.assertIsNone(r[field])
            self.assertEqual(phi_interval(rows, ['x']*len(rows))['defined_replicates'], 0)

    def test_paired_strata(self):
        result = phi_interval([('A','A','B'), ('B','A','B')], ['x', 'y'])
        self.assertEqual(result['defined_replicates'], REPLICATES)
        self.assertEqual(result['phi_low95'], -1)
        self.assertEqual(result['phi_high95'], -1)
