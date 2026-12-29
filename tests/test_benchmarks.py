import json
import tempfile
import unittest
from pathlib import Path

from harness.analysis import normalize
from harness.benchmarks import convert, prepare, source
from harness.plan import load


class BenchmarkTests(unittest.TestCase):
    def test_gsm_split(self):
        rows = [dict(id=i, original_id=i+10, instance=j, question=f"{i}-{j}",
                     answer="secret #### 1,000") for i in range(4) for j in range(3)]
        items, _ = prepare("gsm_symbolic", rows, 8, 42, set())
        self.assertEqual(items, prepare("gsm_symbolic", reversed(rows), 8, 42, set())[0])
        self.assertTrue(all(x.answer=="1000" for x in items))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            raw = path/"sample.jsonl"
            raw.write_text("".join(x.model_dump_json()+"\n" for x in items))
            self.assertNotIn("secret", raw.read_text())
            cfg = path/"config.json"
            cfg.write_text(json.dumps(dict(dataset="gsm_symbolic", run_id="test", source=raw.name,
                models=[dict(name=m, family=m, revision="test") for m in "abc"],
                protocols=[dict(name="simultaneous", revision_rounds=3, sizes=[2,3])])))
            _, _, split = load(cfg)
            self.assertEqual(len(set(split.values())), 2)
            for group in {q.group for q in items}:
                self.assertEqual(len({split[q.id] for q in items if q.group==group}), 1)
        excluded = {items[0].group}
        fresh, _ = prepare("gsm_symbolic", rows, 9, 42, excluded)
        self.assertFalse({q.group for q in fresh} & excluded)
        with self.assertRaises(ValueError):
            convert("gsm_symbolic", dict(rows[0], answer="No answer"), 42)

    def test_math(self):
        rows = [dict(problem=f"Item {i}", type="Algebra", level="Level 5",
                     solution=r"work \boxed{" + answer + "}")
                for i,answer in enumerate([r"\frac{1}{2}", "4", r"\sqrt{3}", "x", "1,2"])]
        rows.append(dict(rows[1],level="Level 4"))
        items, stats = prepare("math", rows, 2, 42, set())
        self.assertEqual(stats["unsupported_gold"], 3)
        self.assertEqual(stats["other_level"], 1)
        self.assertEqual({q.answer for q in items}, {"1/2","4"})
        self.assertEqual(normalize("0.5", items[0]), "1/2")
        self.assertIsNone(convert("math", dict(rows[0], solution=r"\boxed{1} \boxed{2}"), 42))

    def test_gpqa_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"gpqa.csv"
            path.write_text("Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
                            "Q1,z,a,b,c\nQ2,z,a,b,c\n")
            rows = list(source("gpqa_diamond", path, None)[0])
        items, _ = prepare("gpqa_diamond", rows, 2, 42, set())
        for item in items:
            self.assertEqual(item.options[ord(item.answer)-65], "z")
        rows[0]["Incorrect Answer 2"]="a"
        items, stats = prepare("gpqa_diamond", rows, 2, 42, set())
        self.assertEqual(stats["repeated_distractors"], 1)
        q = next(q for q in items if q.question == "Q1")
        self.assertCountEqual(q.options, ["z","a","a","c"])
        self.assertEqual(q.options[ord(q.answer)-65], "z")
        rows[0]["Incorrect Answer 1"]="z"
        with self.assertRaises(ValueError):
            prepare("gpqa_diamond", rows, 2, 42, set())
