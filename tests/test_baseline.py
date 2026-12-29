import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import baseline as b


class BaselineTests(unittest.TestCase):
    @patch.object(b.time, "sleep")
    def test_paired_run_and_resume(self, sleep):
        rows = [dict(question_id=i, question=f"Question {i}", category=str(i%14),
                     options=["x", "y"], answer_index=1, answer="B", cot_content="SECRET")
                for i in range(280)]

        def page(url):
            offset = int(url.split("offset=")[1].split("&")[0])
            return dict(num_rows_total=len(rows), rows=[
                dict(row_idx=i, row=r, truncated_cells=[])
                for i, r in enumerate(rows[offset:offset+100], offset)])

        seeds = {name: [] for name in b.PROFILES}

        def api(url, payload):
            self.assertEqual(payload["max_tokens"], 2048)
            self.assertNotIn("SECRET", str(payload))
            self.assertNotIn("answer_index", str(payload))
            seeds[payload["model"]].append(payload["seed"])
            return dict(usage=dict(prompt_tokens=12, completion_tokens=4), choices=[
                dict(message=dict(content="FINAL:\nB"), finish_reason="stop")])

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(b, "fetch_page", page), patch.object(b.qwen4, "api", api):
            folder = Path(tmp)
            with patch.object(b, "fetch_page", side_effect=[page(b.TEST), KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    b.dataset(folder, set())
            cached = folder/"pages"/"000000.json"
            self.assertNotIn("SECRET", cached.read_text())
            with patch.object(b, "fetch_page", side_effect=page) as fetch:
                items, sha = b.dataset(folder, set())
                self.assertEqual(fetch.call_count, 2)
                self.assertIn("offset=100&", fetch.call_args_list[0].args[0])
            self.assertEqual(b.dataset(folder, set()), (items, sha))
            self.assertEqual(len({q.area for q in items}), 14)
            def activate():
                return contextlib.nullcontext((None, [], 0))
            for name in b.PROFILES:
                b.collect(folder, name, items[:4], sha, "r", "v", activate)
                result = b.collect(folder, name, items, sha, "r", "v", activate)
                self.assertEqual(result["correct"], 250)
                self.assertEqual(sorted(seeds[name]), list(range(42, 292)))
                self.assertEqual(b.collect(folder, name, items, sha, "r", "v", None), result)
                with self.assertRaises(ValueError):
                    b.collect(folder, name, items, "changed", "r", "v", None)

    @patch.object(b.time, "sleep")
    def test_rate_limit(self, sleep):
        responses = [b"limited\n429\n", b"limited\n429\n135", b'{"ok":true}\n200\n']
        with patch.object(b.subprocess, "check_output", side_effect=responses) as curl:
            self.assertEqual(b.fetch_page(b.TEST), {"ok": True})
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [60, 135])
            self.assertEqual(len({c.args[0][-1] for c in curl.call_args_list}), 1)
        with patch.object(b.time, "time", return_value=0):
            self.assertEqual(b.retry_delay("Thu, 01 Jan 1970 00:03:00 GMT", 0), 180)
