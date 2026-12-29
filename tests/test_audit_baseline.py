import unittest
from scripts.audit_baseline import candidate, outcomes


class AuditTests(unittest.TestCase):
    def test_review_flags(self):
        opts = ["Yes", "No"]
        for text in ["B", "B. No", "The correct answer is B. No.", "The final answer is B."]:
            self.assertEqual(candidate(text, opts), "B")
        for text in ["", "C", "B. Yes", "A or B", "B. No, but A"]:
            self.assertIsNone(candidate(text, opts))

    def test_vote(self):
        self.assertTrue(outcomes("B", "A", "B", "B")["gain"])
        self.assertTrue(outcomes("A", "A", "B", "B")["loss"])
        self.assertFalse(outcomes("A", "A", None, None)["loss"])
        self.assertTrue(outcomes("A", None, None, "A")["llama_only"])
        self.assertFalse(outcomes("A", None, None, "A")["gain"])
