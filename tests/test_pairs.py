import io
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from contextlib import closing, contextmanager, redirect_stdout
from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from harness.plan import Item
from scripts import pairs


class AllPairsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.items = [Item(id=str(i), question="Choose", options=["x", "y"], answer="A")
                      for i in range(2)]
        self.names = (*pairs.NAMES, *pairs.providers.KEYS)
        self.base = {m: [dict(content="initial " + m, vote="A", finish="stop")
                         for _ in self.items] for m in self.names}

    def test_balancing_and_budget(self):
        for reuse, expected in [(False, 27000), (True, 26250)]:
            counts = pairs.planned(range(250), self.names, reuse)
            self.assertEqual(sum(counts.values()), expected)
            self.assertEqual(sum(counts[m] for m in pairs.providers.KEYS), 10500)
        rows = list(pairs.assignments(self.items, self.names))
        self.assertEqual(len({arm for arm, _, _ in rows}), 15)
        for i in range(2):
            actors = Counter(a for arm,j,group in rows if j == i for a in group)
            self.assertEqual(actors, {(m,r):3 for m in self.names for r in (0,1)})
        for arm, i, group in rows:
            self.assertNotEqual(*group)
            self.assertNotEqual(group[0][1],group[1][1])
            if group[0][0] != group[1][0]:
                other = next(g for label,j,g in rows if j != i and label == arm)
                self.assertEqual(group[0][0],other[1][0])
                self.assertNotEqual(group[0][1], other[1][1])

    def test_parallel_resume_and_histories(self):
        barrier = Barrier(3, timeout=5)
        active, seen = [], set()
        lock = Lock()

        @contextmanager
        def activate(name):
            self.assertFalse(active)
            active.append(name)
            yield
            active.pop()

        def fake(q, body, *args):
            model = body["model"]
            lane = pairs.providers.KEYS.get(model, "gpu")
            if lane == "gpu":
                self.assertEqual(active, [model])
            else:
                self.assertNotIn("seed", body)
            with lock:
                first = lane not in seen
                seen.add(lane)
            if first:
                barrier.wait()
            return dict(content="response "+str(body.get("seed", model)), vote="B", finish="stop")

        with patch.object(pairs.providers, "require_keys", return_value={m:"dummy" for m in pairs.providers.KEYS}), \
                patch.object(pairs, "generate", side_effect=fake) as generate:
            scores = pairs.experiment(self.root, self.items, self.base, True, activate)
            self.assertEqual(len(scores), 75)
            self.assertEqual(generate.call_count, 216)
            self.assertEqual(len(seen), 3)
            self.assertEqual(pairs.experiment(self.root, self.items, self.base, True, activate), scores)
            self.assertEqual(generate.call_count, 216)
        with closing(sqlite3.connect(self.root/"calls.sqlite")) as db:
            rows = {k:json.loads(v) for k,v in db.execute("SELECT task,request FROM calls")}
        def body(step, arm, r):
            return rows[pairs.encode((step,arm,0,("qwen4",r)))]
        a,b = (body(0,"initial",r)["seed"] for r in (0,1))
        self.assertNotEqual(a,b)
        for r,own,peer in [(0,a,b),(1,b,a)]:
            solo = body(1,"solo",r)
            pair = body(1,"qwen4+qwen4",r)
            self.assertEqual(solo["seed"],pair["seed"])
            self.assertNotIn("Peer",solo["messages"][1]["content"])
            prompt = pair["messages"][1]["content"]
            self.assertIn(f"Your previous response:\nresponse {own}",prompt)
            self.assertIn(f"Peer 1:\nresponse {peer}",prompt)
            prev = pair["seed"]
            self.assertIn(f"response {prev}",body(2,"qwen4+qwen4",r)["messages"][1]["content"])

    def test_failure_then_resume(self):
        baseline = {"qwen4": self.base["qwen4"], "gemma": self.base["gemma"]}
        args = self.root, self.items, baseline, False, None
        done = dict(content="FINAL: A", vote="A", finish="stop")
        with patch.object(pairs, "generate", side_effect=[done, RuntimeError("offline")]):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                pairs.experiment(*args, reuse_local=True)
        with patch.object(pairs, "generate", return_value=done) as generate:
            pairs.experiment(*args, reuse_local=True)
            self.assertEqual(generate.call_count, 47)
        with self.assertRaisesRegex(ValueError, "Manifesto"):
            pairs.experiment(*args)

    def test_transient_api_failures(self):
        def error(code, headers=None):
            return HTTPError("", code, "", headers or {}, io.BytesIO())

        def run(model, *effects):
            stop = Mock(spec=Event())
            stop.wait.return_value = False
            with patch.object(pairs, "generate", side_effect=effects) as generate:
                try:
                    result = pairs.infer(None, dict(model=model), {}, True, stop)
                except Exception as exc:
                    result = exc
            return result, generate.call_count, [c.args[0] for c in stop.wait.call_args_list]

        for model in pairs.providers.KEYS:
            self.assertEqual(run(model, error(504), URLError("reset"), TimeoutError(), "ok"),
                             ("ok", 4, [30, 60, 90]))
            self.assertEqual(run(model, error(529, {"Retry-After": "7"}), "ok"), ("ok", 2, [7]))
            result, calls, _ = run(model, *(error(504) for _ in range(pairs.ATTEMPTS)))
            self.assertEqual((result.code, calls), (504, pairs.ATTEMPTS))
            result, calls, _ = run(model, error(401))
            self.assertEqual((result.code, calls), (401, 1))
        result, calls, _ = run("qwen4", error(500))
        self.assertEqual((result.code, calls), (500, 1))
