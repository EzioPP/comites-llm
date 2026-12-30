import asyncio
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from harness import providers
from harness.analysis import committee_extract, report
from harness.plan import Item, load
from harness.runner import run
from scripts.debate import model_config
from scripts.review import experiment


LUNA, HAIKU = providers.MODELS.values()


class ApiCommittees(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(providers, "credentials", return_value={
            "OPENKEY": "secret-open", "ANTKEY": "secret-ant"}))
        self.item = Item(id="a", question="Choose", options=["x", "y"], answer="A")
        self.requests = []
        self.enterContext(patch("urllib.request.OpenerDirector.open", self.transport))

    def transport(self, req, timeout):
        body = json.loads(req.data)
        self.requests.append(body)
        self.assertNotIn("seed", body)
        self.assertNotIn("temperature", body)
        if body["model"] == LUNA:
            self.assertEqual(req.get_header("Authorization"), "Bearer secret-open")
            self.assertEqual(body["max_output_tokens"], 2048)
            data = dict(model=LUNA, status="completed", usage={"output_tokens": 5},
                        output=[dict(type="message", content=[
                            dict(type="output_text", text="Reason. FINAL: A")])])
        else:
            self.assertEqual(req.get_header("X-api-key"), "secret-ant")
            self.assertEqual(body["max_tokens"], 2048)
            data = dict(model=HAIKU, stop_reason="max_tokens",
                        content=[dict(type="text", text="FINAL: A")])
        return io.BytesIO(json.dumps(data).encode())

    def test_pair_and_cache(self):
        items = [self.item, self.item.model_copy(update={"id": "b"})]
        (self.root/"items").write_text("\n".join(q.model_dump_json() for q in items))
        cfg_path = self.root/"config.json"
        cfg_path.write_text(json.dumps(dict(run_id="pair", dataset="mmlu_pro", source="items",
            models=[model_config(n, n) for n in (LUNA, HAIKU)], max_tokens=2048,
            self_consistency_samples=1, protocols=[dict(name="simultaneous", sizes=[2],
                                                         revision_rounds=1)])))
        args = load(cfg_path)
        with patch("asyncio.to_thread", self.inline):
            first = asyncio.run(run(*args, self.root, True))
            second = asyncio.run(run(*args, self.root, True))
        self.assertEqual(first["calls"], 16)
        self.assertEqual(second, {"calls": 0, "cached": 16})
        self.assertEqual(len(self.requests), 16)
        self.assertTrue(any("Peer 1:" in str(x) for x in self.requests))
        result = report(self.root/"pair")
        self.assertEqual(result["committees"][0]["correct"], 2)
        self.assertEqual(result["quality"][HAIKU]["truncated"], 8)
        self.assertEqual(result["quality"][LUNA]["invalid"], 0)
        for path in (self.root/"pair").iterdir():
            self.assertNotIn(b"secret-", path.read_bytes())

    @staticmethod
    async def inline(fn, *args):
        return fn(*args)

    def test_mixed_review(self):
        baseline = {n: [dict(content="previous", vote="A", finish="stop")]
                    for n in ("qwen4", LUNA, HAIKU)}
        started = []

        def activate(name):
            started.append(name)
            return nullcontext()

        local = dict(choices=[dict(message=dict(content="Local. FINAL: A"), finish_reason="stop")])
        with patch("scripts.review.qwen4.api", return_value=local) as api, redirect_stdout(io.StringIO()):
            results = experiment(self.root, [self.item], baseline, True, True, activate)
            self.assertEqual(experiment(self.root, [self.item], baseline, True, True, activate), results)
        self.assertEqual(started, ["qwen4"]*3)
        self.assertEqual(api.call_count, 10)
        self.assertEqual(len(self.requests), 20)
        with closing(sqlite3.connect(self.root/"calls.sqlite")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM calls").fetchone()[0], 30)
        score = results["scores"][f"r3-qwen4-{LUNA}-{HAIKU}"]
        self.assertEqual((score["correct"], score["truncated"]), (1, 1))

    def test_pairs_only_shared_solo(self):
        names = ("qwen4", "gemma", "llama", LUNA, HAIKU)
        baseline = {n: [dict(content="previous", vote="A", finish="stop")] for n in names}
        with redirect_stdout(io.StringIO()):
            results = experiment(self.root, [self.item], baseline, True, False,
                                 lambda _: nullcontext(), pairs_only=True)
        self.assertEqual(sum(k.startswith("r3-") for k in results["scores"]), 10)
        with closing(sqlite3.connect(self.root/"calls.sqlite")) as db:
            tasks = [json.loads(t) for t, in db.execute("SELECT task FROM calls")]
        self.assertEqual(len(tasks), 65)
        self.assertEqual(sum(t[0] == "solo" for t in tasks), 5)
        self.assertTrue(all(t[0] == "solo" or len(t[0]) == 2 for t in tasks))

    def test_trios_only_shared_solo(self):
        names = ("qwen4", LUNA, HAIKU)
        baseline = {n: [dict(content="previous", vote="A", finish="stop")] for n in names}
        with redirect_stdout(io.StringIO()):
            results = experiment(self.root, [self.item], baseline, True, False,
                                 lambda _: nullcontext(), trios_only=True)
        self.assertEqual([k for k in results["scores"] if k.startswith("r3-")], [f"r3-qwen4-{LUNA}-{HAIKU}"])
        with closing(sqlite3.connect(self.root/"calls.sqlite")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM calls").fetchone()[0], 3+9)

    def test_inline_and_invalid(self):
        self.assertEqual(committee_extract("Reason. **FINAL: A**", self.item), "A")
        for text in ("Reason. FINAL: Z", "FINAL: A or B", "Reason. FINAL: A FINAL: B"):
            self.assertIsNone(committee_extract(text, self.item))
        self.assertEqual(providers.finish_reason(dict(status="incomplete",
            incomplete_details={"reason": "max_output_tokens"})), "length")

    def test_missing_key(self):
        with patch.object(providers, "credentials", return_value={"OPENKEY": None}):
            with self.assertRaisesRegex(ValueError, "OPENKEY"):
                providers.require_keys([LUNA])
        self.assertFalse(self.requests)
