import unittest
from scripts.format_audit import diagnose


class FormatTests(unittest.TestCase):
    def test_candidate(self):
        for text in ("A", "A. Yes", "The correct answer is A. Yes.", "## FINAL: **A**"):
            self.assertEqual(diagnose(text, "stop", ["Yes", "No"])[1], "A")

    def test_ambiguous_or_unavailable(self):
        for text in ("B. Yes", "A and B", "FINAL: A\nB", "C", "The closest option is A.",
                     "FINAL: I cannot answer", "The correct answer is B.\nA", "A. Yes or No"):
            self.assertIsNone(diagnose(text, "stop", ["Yes", "No"])[1])

    def test_truncated(self):
        self.assertEqual(diagnose("A", "length", ["Yes", "No"]), ("truncated", None))

    def test_preserve_valid(self):
        self.assertEqual(diagnose("FINAL:\nB", "stop", ["Yes", "No"]), ("valid", None))
