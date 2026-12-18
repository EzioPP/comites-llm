import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts import qwen4, tune_mmlu as tuning


def fixture(url):
    assert "split=validation" in url
    return dict(num_rows_total=70,rows=[
        dict(row=dict(question_id=i, question=f"Item {i}",options=["x","y"],
                      category=str(i%14),answer="B",answer_index=1,cot_content="SECRET"))
        for i in range(70)])


class TuningTests(unittest.TestCase):
    def test_answer_formats(self):
        q = tuning.Item(id="1", question="?", options=["x","2.00 mole"],answer="A")
        for text in ("FINAL: B", "FINAL: \nB", "FINAL:\nB.", "FINAL: **B**", "**FINAL: B**", "**FINAL: B. 2.00 mole**"):
            self.assertEqual(tuning.extract(text,q),"B")
        for text in ("FINAL: B. x", "FINAL:\nA or B", "FINAL: None", "FINAL: B or A", "FINAL: C", "FINAL: B\nMaybe A"):
            self.assertIsNone(tuning.extract(text,q))

    def test_rescore(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            items, sha = tuning.questions(folder,fixture)
            calls = [dict(item=q.id,answer=None,content="FINAL: **B**",finish="stop",
                          generated=10,seconds=2) for q in items]
            tuning.save(folder/"tuning.json",dict(sample_sha256=sha,rows=[dict(profile="base")]))
            (folder/"base").mkdir()
            path = folder/"base"/"benchmark.json"
            tuning.save(path,dict(peak_total_vram_mib=5000,results=[
                dict(concurrency=2,seconds=60,calls=calls)]))
            original = path.read_bytes()
            result = tuning.rescore(folder,folder/"data"/"mmlu-tune-validation.json")
            self.assertEqual(result["rows"][0]["correct"],28)
            self.assertEqual(result["rows"][0]["valid_per_minute"],28)
            self.assertEqual(original,path.read_bytes())

    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            seen = []
            def run(folder, profile, items):
                flags = qwen4.profile_flags(profile)
                mib,n = qwen4.TUNING[profile]
                self.assertEqual(int(flags[flags.index("-np")+1]),n)
                self.assertEqual(int(flags[flags.index("-c")+1]),4096*n)
                self.assertEqual(int(flags[flags.index("--moe-cache-mib")+1]),mib)
                seen.append([q.id for q in items])
                def api(url,payload):
                    self.assertNotIn("SECRET",str(payload))
                    self.assertNotIn("answer_index",str(payload))
                    return dict(usage=dict(prompt_tokens=30,completion_tokens=15),choices=[
                        dict(message=dict(content="FINAL: B"),finish_reason="stop")])
                return dict(peak_total_vram_mib=12000,results=[tuning.measure(n,items,api,"local")])
            tuning.tune(root,(),qwen4.TUNING,run,lambda *args:"14756",fixture,root)
            self.assertEqual(len(seen),5)
            self.assertTrue(all(row==seen[0] for row in seen))
            data = json.loads((root/"tuning.json").read_text())
            self.assertTrue(all(r["valid"]==r["correct"]==28 for r in data["rows"]))
            cached, fingerprint = tuning.questions(root,None)
            self.assertEqual(fingerprint,data["sample_sha256"])
            self.assertEqual(len({q.area for q in cached}),14)

    def test_invalid_and_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            items,_ = tuning.questions(Path(tmp),fixture)
            def api(url,payload):
                return dict(usage=dict(prompt_tokens=30,completion_tokens=15),choices=[
                    dict(message=dict(content="FINAL: B"),finish_reason="length")])
            r = tuning.measure(2,items,api,"local")
            self.assertEqual(r["truncated"],28)
            self.assertEqual(r["valid"],0)
            self.assertEqual(r["correct"],0)

    def test_ranking(self):
        def report(valid, correct, speed):
            return dict(peak_total_vram_mib=12000,results=[
                dict(valid=valid,correct=correct,valid_per_minute=speed)])
        reports = dict(base=report(28,20,12), fast=report(27,20,30),
                       worse=report(28,17,29), best=report(28,20,15))
        rows, winner = tuning.summary(reports)
        self.assertEqual(winner,"best")
        self.assertAlmostEqual(rows[-1]["gain_pct"],25)
