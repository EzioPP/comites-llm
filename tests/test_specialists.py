import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from harness.plan import Item
from scripts import review, specialist_committee as committee, specialists


class SpecialistTests(unittest.TestCase):
    def test_sides_stay_separate_and_answers_are_right(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        n = 14
        articles = [dict(facts=[f'father("P{i}", "P{(i+1) % n}").', f'friend("P{i}", "P{(i+2) % n}").',
                                f'friend("P{i}", "P{(i+3) % n}").', f'job("P{i}", "job{i}").',
                                f'hobby("P{i}", "hobby{i}").', f'dob("P{i}", "09{i:02}-01-01").',
                                f'gender("P{i}", "male").']) for i in range(n)]
        (root/"articles.json").write_text(json.dumps(articles))
        files = specialists.build(root, root/"out")
        text = {k: json.dumps(v) for k, v in files.items()}
        self.assertNotRegex(text["train-A"], r"job\d|hobby\d|-01-01")
        self.assertNotRegex(text["train-B"], r"father|friend")
        self.assertEqual(len(files["train-AB"]), len(files["train-A"])+len(files["train-B"]))
        trained = {r["user"].split("\n")[0] for r in files["train-AB"]}
        kinds = {}
        for row in files["test"]:
            q = Item.model_validate(row)
            self.assertNotIn(q.question, trained)
            self.assertEqual(len(set(q.options)), 10)
            kinds.setdefault(q.difficulty+q.area, []).append(q)
        # friend has two values, so it is not a unique-answer question.
        self.assertEqual({k: len(v) for k, v in kinds.items()}, {"directA": n, "directB": 3*n, "crossAB": 3*n})
        q = next(q for q in kinds["crossAB"] if "occupation of the father of P0?" in q.question)
        self.assertEqual(q.options[ord(q.answer)-65], "job1")

    def test_committee_measures_the_trained_member_and_resumes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        items = [Item(id=str(i), question="Q", options=["a", "b", "c", "d"], answer="A", difficulty="direct") for i in range(60)]
        wrong = {"llama": "B", "qwen4": "C", "gemma": "D"}

        def answer(q, body, *args):
            # Generalists adopt A once a peer defends it.
            seen = "FINAL: A" in body["messages"][1]["content"]
            v = "A" if body["model"] == "specialist" or seen else wrong[body["model"]]
            return dict(content="x\nFINAL: "+v, vote=v, finish="stop")

        with patch.object(review, "generate", side_effect=answer) as calls:
            args = root, items, ("qwen4", "gemma")
            rows = committee.experiment(*args, 1, False, lambda m: nullcontext())
            self.assertEqual(calls.call_count, 60*(4+6))
            committee.experiment(*args, 2, False, lambda m: nullcontext())
            self.assertEqual(calls.call_count, 60*(4+12))
        got = {(r["committee"], r["round"], r["who"]): r for r in rows if r["kind"] == "all"}
        self.assertEqual(got["-", 0, "specialist"]["accuracy"], 100)
        # A three-way split is decided by the rotating seat, so the specialist wins about a third.
        self.assertTrue(10 < got["com-especialista", 0, "voto"]["accuracy"] < 60)
        self.assertEqual(got["com-especialista", 1, "voto"]["accuracy"], 100)
        self.assertEqual(got["sem-treino", 1, "voto"]["accuracy"], 0)
        self.assertEqual(sum(Counter(committee.seats(q, "abc")[0] for q in items).values()), 60)


if __name__ == "__main__":
    unittest.main()
