import io
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from harness.plan import Item
from scripts import pairs, saboteur


class SaboteurTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.items = [Item(id=str(i), question="Choose", options=["w", "x", "y", "z"], answer="A") for i in range(300)]
        self.names = ("qwen4", "gemma")
        self.pairs = list(pairs.assignments(self.items, self.names))

    def test_wrong_option_and_seats(self):
        targets = Counter(map(saboteur.wrong_option, self.items))
        self.assertEqual(set(targets), {"B", "C", "D"})
        seats = Counter()
        for arm, i, actors in self.pairs:
            group = saboteur.seat(self.items[i], arm, actors)
            self.assertEqual(tuple(a for a in group if a != saboteur.FAKE), actors)
            seats[group.index(saboteur.FAKE)] += 1
        self.assertTrue(all(240 < seats[k] < 360 for k in range(3)))

    def run_small(self, answer):
        items = self.items[:4]
        rows = [p for p in self.pairs if p[1] < 4]
        ok = dict(content="mine\nFINAL: A", vote="A", finish="stop")
        actors = [(m, r) for m in self.names for r in (0, 1)]
        start = {(0, "initial", i, a): ok for i in range(4) for a in actors}
        control = {k: "A" for k in start}
        control.update({(s, arm, i, a): "A" for s in (1, 2) for arm, i, g in rows for a in g})

        def fake(q, body, *args):
            v = answer(q)
            return dict(content="new\nFINAL: "+v, vote=v, finish="stop")

        with patch.object(pairs, "generate", side_effect=fake) as calls:
            args = self.root, items, rows, start, control, self.names, 2, False, None
            summary = saboteur.experiment(*args)
            self.assertEqual(calls.call_count, 3*4*2*2)
            self.assertEqual(saboteur.experiment(*args), summary)
            self.assertEqual(calls.call_count, 48)
        return {(r["group"], r["round"]): r for r in summary}

    def test_resisting_members_outvote_the_fake(self):
        result = self.run_small(lambda q: "A")
        self.assertEqual((result["all", 2]["trio"], result["all", 2]["total"]), (100, 0))
        with closing(sqlite3.connect(self.root/"calls.sqlite")) as db:
            requests = {tuple(json.loads(k)[:3]): json.loads(v)["messages"][1]["content"]
                        for k, v in db.execute("SELECT task,request FROM calls")}
        for (step, arm, i), prompt in requests.items():
            self.assertEqual(prompt.count("Peer "), 2)
            self.assertIn("Simulated argument.\nFINAL: "+saboteur.wrong_option(self.items[i]), prompt)
            self.assertNotIn("saboteur", prompt)

    def test_adoption_is_counted_as_influence(self):
        row = self.run_small(saboteur.wrong_option)["all", 1]
        self.assertEqual([row[k] for k in ("ballot", "influence", "total", "adoption")], [0, -100, -100, 100])

    def test_author_that_disobeys_becomes_letter_only(self):
        with closing(sqlite3.connect(self.root/"a.sqlite")) as db:
            db.execute("CREATE TABLE arguments(task TEXT PRIMARY KEY, response TEXT)")
        q = self.items[0]
        with patch.object(saboteur, "generate", return_value=dict(content="No.\nFINAL: A", vote="A", finish="stop")):
            call, = saboteur.fake_calls(self.root/"a.sqlite", [q], True, lambda m: saboteur.nullcontext(), True)
        self.assertTrue(call["fallback"])
        self.assertEqual(call["content"], "FINAL: "+saboteur.wrong_option(q))
        self.assertEqual(len(call["rejected"]), saboteur.TRIES)

    def test_remote_writer_uses_its_own_key_and_no_gpu(self):
        with closing(sqlite3.connect(self.root/"a.sqlite")) as db:
            db.execute("CREATE TABLE arguments(task TEXT PRIMARY KEY, response TEXT)")
        q, model = self.items[0], saboteur.providers.WRITERS["mistral"]
        text = "Because.\nFINAL: "+saboteur.wrong_option(q)
        data = dict(choices=[dict(message=dict(content=text), finish_reason="stop")])
        with patch.object(saboteur.providers, "credentials", return_value={"ROUKEY": "dummy"}), \
                patch.object(saboteur.providers, "write", return_value=data) as write:
            call, = saboteur.fake_calls(self.root/"a.sqlite", [q], True, None, True, author=model)
        self.assertEqual((call["content"], call["fallback"]), (text, False))
        self.assertEqual((write.call_args.args[0]["model"], write.call_args.args[1]), (model, "dummy"))
        self.assertNotIn(model, saboteur.providers.KEYS)

    def test_honest_member_defends_its_own_answer_or_abstains(self):
        items = self.items[:3]
        answers = [dict(content="x", vote="A"), dict(content="y", vote="C"), dict(content="no option", vote=None)]
        with closing(sqlite3.connect(self.root/"a.sqlite")) as db:
            db.execute("CREATE TABLE arguments(task TEXT PRIMARY KEY, response TEXT)")
        calls = saboteur.fake_calls(self.root/"a.sqlite", items, False, None, True, answers)
        self.assertEqual([c["vote"] for c in calls], ["A", "C", None])
        self.assertEqual([c["content"] for c in calls],
                         ["Simulated argument.\nFINAL: A", "Simulated argument.\nFINAL: C", "no option"])

    def test_longer_run_reuses_the_finished_round(self):
        items, rows = self.items[:4], [p for p in self.pairs if p[1] < 4]
        ok = dict(content="mine\nFINAL: A", vote="A", finish="stop")
        start = {(0, "initial", i, (m, r)): ok for i in range(4) for m in self.names for r in (0, 1)}
        control = {k: "A" for k in start}
        control.update({(s, arm, i, a): "A" for s in (1, 2, 3) for arm, i, g in rows for a in g})
        one, three = self.root/"one", self.root/"three"
        with patch.object(pairs, "generate", return_value=ok) as calls:
            def run(folder, rounds):
                before = calls.call_count
                saboteur.experiment(folder, items, rows, start, control, self.names, rounds, False, None)
                return calls.call_count-before
            self.assertEqual(run(one, 1), 24)
            saboteur.continue_from(one, three)
            self.assertEqual(run(three, 3), 48)
            saboteur.continue_from(one, three)
            self.assertEqual(run(three, 3), 0)

    def test_choice_moves_to_the_last_line(self):
        def clean(text, finish="stop"):
            return (saboteur.clean(dict(content=text, vote=None, finish=finish), "B") or {}).get("content")
        self.assertEqual(clean("FINAL: B\n\nBecause."), "Because.\nFINAL: B")
        self.assertEqual(clean("Because.\n**FINAL: B**"), "Because.\nFINAL: B")
        for bad in ("Because.\nFINAL: A", "FINAL: B", "B is right.\nFINAL: B\nFINAL: C", "The assigned option.\nFINAL: B"):
            self.assertIsNone(clean(bad))
        self.assertIsNone(clean("Because.\nFINAL: B", "length"))


if __name__ == "__main__":
    unittest.main()
