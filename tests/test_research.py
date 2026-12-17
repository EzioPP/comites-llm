import asyncio
import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from harness.analysis import report
from harness.mmlu import convert, sample
from harness.plan import encode, load
from harness.predict import evaluate, features, folds, metrics, ridge
from harness.runner import model_batches, run


def synthetic(i):
    return dict(question_id=i, question=f"Item {i}", options=["x","y","z"],
                answer_index=1, answer="B", category=str(i%3), cot_content="SECRET")


class DataTests(unittest.TestCase):
    def test_import(self):
        row = synthetic(1)
        q = convert(row,"test")
        self.assertNotIn("SECRET",q.model_dump_json())
        self.assertEqual(q.answer,"B")
        for bad in [dict(answer="C"),dict(answer_index=-1),dict(answer_index=True),
                    dict(options=["x"," "]),dict(options=["x"])]:
            with self.assertRaises(ValueError):
                convert(row | bad,"test")

    def test_sampling(self):
        rows = [synthetic(i) for i in range(24)]
        rows.append(synthetic(2) | dict(question_id=55))
        chosen = sample(rows, "validation", 12, 42, set())
        self.assertEqual(chosen, sample(reversed(rows), "validation", 12, 42, set()))
        self.assertEqual({q.area for q in chosen},{"0","1","2"})
        exclude = {q.group for q in chosen}
        other = sample(rows,"test",12,42,exclude)
        self.assertEqual(len(exclude | {q.group for q in other}),24)
        with self.assertRaises(ValueError):
            sample(rows,"test",13,42,exclude)
        with self.assertRaises(ValueError):
            sample(rows+rows,"test",10,42,set())


class ResearchTests(unittest.TestCase):
    def test_single_gpu_schedule(self):
        cfg, items, split = load("examples/demo.yaml")
        for groups in model_batches(cfg,split,3):
            seen = set()
            for group in groups:
                self.assertEqual(len({t.actor for t,_ in group}),1)
                self.assertTrue(all(set(deps) <= seen for _,deps in group))
                seen.update(t for t,_ in group)
        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(cfg,items,split,root,batch_items=3))
            self.assertEqual(asyncio.run(run(cfg,items,split,root)),dict(calls=0,cached=324))

    def test_splits(self):
        trios = list(combinations("abcdef",3))
        x = np.arange(60,dtype=float).reshape(20,3)
        x[0,1] = np.nan
        y = np.arange(20,dtype=float)
        for mode in ("trio","family"):
            for train,test,held in folds(trios,mode):
                self.assertTrue(set(train).isdisjoint(test))
                if held:
                    self.assertTrue(all(held not in trios[i] for i in train))
                    self.assertTrue(all(held in trios[i] for i in test))
                changed = y.copy()
                changed[test] = 999
                np.testing.assert_allclose(ridge(x,y,train,test),ridge(x,changed,train,test))

    def test_ties(self):
        y = np.arange(10,dtype=float)
        self.assertAlmostEqual(metrics(y,y)["spearman"],1)
        self.assertEqual(metrics(y,y)["top5"],1)
        self.assertAlmostEqual(metrics(y,np.ones(10))["top5"],.5)
        self.assertIsNone(metrics(np.ones(10),y)["r2"])
        with self.assertRaises(ValueError):
            evaluate([dict(members=("a","b","c"))])

    def test_end_to_end(self):
        cfg, items, split = load("examples/six.yaml")
        with tempfile.TemporaryDirectory() as root:
            stats = asyncio.run(run(cfg,items,split,root))
            self.assertEqual(stats["calls"],1488)
            data = report(Path(root)/cfg.run_id)
            self.assertFalse(data["live"])
            self.assertEqual(len(data["diversity"]),15)
            rows = features(data,"simultaneous")
            self.assertEqual(len(rows),20)
            result = evaluate(rows)
            self.assertEqual(len(result["scores"]),12)
            self.assertEqual(len(result["predictions"]),480)
            json.loads(encode(result))
            for s in data["individual"]:
                if s["split"] == "evaluation":
                    s["accuracy"] = 999
            for s in data["committees"]:
                if len(s["members"]) == 3:
                    s["gain_pp"] = 999
                    s["accuracy"] = 999
            after = features(data,"simultaneous")
            self.assertEqual([r["x"] for r in rows], [r["x"] for r in after])
