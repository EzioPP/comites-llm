import asyncio
import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.analysis import extract, report, vote
from harness.plan import Item, load, plan
from harness.runner import run, simulate


class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg, self.items, self.split = load("examples/demo.yaml")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / self.cfg.run_id

    def execute(self, live=False):
        return asyncio.run(run(self.cfg, self.items, self.split, self.root, live))

    def test_budget(self):
        self.cfg.protocols = self.cfg.protocols[:1]
        split = {str(i): i < 50 for i in range(100)}
        self.assertEqual(len(list(plan(self.cfg, split))), 3450)

    def test_dependencies(self):
        seen = set()
        sequential = False
        for task, deps in plan(self.cfg, self.split):
            self.assertNotIn(task, seen)
            self.assertTrue(set(deps) <= seen)
            seen.add(task)
            if task.phase in ("simultaneous","short"):
                self.assertTrue(all(d.step == task.step-1 for d in deps))
            if task.phase == "sequential":
                sequential |= any(d.step == task.step for d in deps)
            if task.step:
                self.assertEqual(len(task.members), 2 if self.split[task.item] else 3)
                self.assertTrue(all(d.phase in ("initial",task.phase) for d in deps))
        self.assertTrue(sequential)

    def test_groups(self):
        (self.root/"demo.yaml").write_text(Path("examples/demo.yaml").read_text())
        for i in ("1","2","3"):
            self.items[i].group = "same"
        (self.root/"demo.jsonl").write_text("\n".join(q.model_dump_json() for q in self.items.values()))
        _, _, split = load(self.root/"demo.yaml")
        self.assertEqual(len({split[i] for i in ("1","2","3")}),1)
        self.assertEqual(set(split.values()),{True,False})

    def test_scoring(self):
        q = Item(id="x",question="?",answer="0.5")
        for value in ("0,5", "1/2", r"\boxed{\frac{1}{2}}"):
            self.assertEqual(extract("FINAL: "+value, q),"1/2")
        self.assertIsNone(extract("FINAL: 1/0", q))
        self.assertIsNone(extract("FINAL: Z", self.items["1"]))
        self.assertEqual(vote(["B","A","C"]),("B",True))
        self.assertEqual(vote([None,None]),(None,False))
        self.assertEqual(vote(["A","B","B"]),("B",False))

    def test_resume(self):
        def interrupted(q, payload):
            if q.id == "4":
                raise RuntimeError("interrompido")
            return simulate(q,payload)
        with patch("harness.runner.simulate", interrupted), self.assertRaises(ExceptionGroup):
            self.execute()
        with self.assertRaisesRegex(ValueError,"incompleta"):
            report(self.directory)
        stats = self.execute()
        self.assertGreater(stats["cached"],0)
        self.assertEqual(stats["calls"]+stats["cached"],324)
        first = report(self.directory)
        self.assertEqual(self.execute(),{"cached":324,"calls":0})
        self.assertEqual(report(self.directory),first)
        self.cfg.run_id = "fresh"
        self.execute()
        fresh = report(self.root/"fresh")
        for key in ("committees","individual","influence"):
            self.assertEqual(first[key],fresh[key])
        self.cfg.run_id = "demo"
        self.cfg.temperature = 0
        with self.assertRaisesRegex(ValueError, "Manifesto"):
            self.execute()

    def test_http(self):
        received = []
        def transport(req, timeout):
            received.append(json.loads(req.data))
            return io.BytesIO(b'{"choices":[{"message":{"content":"FINAL: A"}}],"usage":{"total_tokens":3}}')

        for m in self.cfg.models:
            m.endpoint = "http://127.0.0.1:8000/v1/chat/completions"
        self.cfg.self_consistency_samples = 1
        self.cfg.protocols = self.cfg.protocols[:1]
        self.cfg.protocols[0].revision_rounds = 1
        self.cfg.neutral_control = True
        self.items = {i:self.items[i] for i in ("1","2")}
        self.split = {"1":True,"2":False}
        self.items["1"].answer = "D"
        async def inline(fn, *args):
            return fn(*args)

        with patch("harness.runner.urllib.request.urlopen", transport), patch("asyncio.to_thread", inline):
            self.assertEqual(self.execute(True)["calls"],30)
        self.assertEqual(len(received),30)
        self.assertTrue(all("answer: D" not in str(p) for p in received))
        result = report(self.directory)
        self.assertTrue(all(s["resistance"] is None for s in result["influence"]))
        self.assertEqual(sum(s["total_tokens"] for s in result["quality"].values()),90)
