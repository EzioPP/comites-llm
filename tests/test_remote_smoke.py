import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from harness.plan import Item
from scripts import remote_smoke as remote


class RemoteSmokeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(remote, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        (self.root / ".env").write_text("OPENKEY='open-test'\nexport ANTKEY=ant-test\n")
        self.open = self.enterContext(patch("urllib.request.OpenerDirector.open"))

    def test_credentials(self):
        self.assertEqual(remote.credentials(), {"OPENKEY": "open-test", "ANTKEY": "ant-test"})
        os.environ["OPENKEY"] = "new"
        self.assertEqual(remote.credentials()["OPENKEY"], "new")

    def test_luna(self):
        response = {"output": [{"type": "reasoning"}, {"type": "message", "content": [
            {"type": "output_text", "text": "FINAL: 4"}]}]}
        self.open.return_value = io.BytesIO(json.dumps(response).encode())
        self.assertEqual(remote.ask(remote.MODELS["OPENKEY"], "open-test", "2+2"), ("FINAL: 4", response))
        req = self.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(req.get_header("Authorization"), "Bearer open-test")
        self.assertFalse(req.has_header("X-api-key"))
        body = json.loads(req.data)
        self.assertEqual(body["input"], "2+2")
        self.assertFalse(body["store"])
        self.assertEqual(body["model"], "gpt-6-luna")

    def test_haiku(self):
        response = {"content": [{"type": "thinking"}, {"type": "text", "text": "FINAL: 4"}]}
        self.open.return_value = io.BytesIO(json.dumps(response).encode())
        self.assertEqual(remote.ask(remote.MODELS["ANTKEY"], "ant-test", "2+2"), ("FINAL: 4", response))
        req = self.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(req.get_header("X-api-key"), "ant-test")
        self.assertFalse(req.has_header("Authorization"))
        body = json.loads(req.data)
        self.assertEqual(body["messages"], [{"role": "user", "content": "2+2"}])
        self.assertEqual(body["model"], "claude-haiku-5-5")

    def test_resume_after_unauthorized(self):
        items = [Item(id=str(i), group=str(i), question="2+2", answer="4", options=[],
                      area="math", difficulty="easy") for i in range(10)]
        self.enterContext(patch.object(remote, "sample", return_value=(items, {"sha256": "test"})))
        log = self.enterContext(redirect_stdout(io.StringIO()))
        error = HTTPError("", 401, "Unauthorized", {}, io.BytesIO(
            b'{"error":{"code":"invalid_api_key","message":"open-test"}}'))
        ok = ("FINAL: 4", {})
        with patch.object(remote, "ask", side_effect=[error] + [ok] * 20) as ask:
            self.assertEqual(remote.main(), 1)
            self.assertEqual(ask.call_count, 11)
            self.assertIn("invalid_api_key", log.getvalue())
            self.assertNotIn("open-test", log.getvalue())
            self.assertEqual(remote.main(), 0)
            self.assertEqual(ask.call_count, 21)
            self.assertEqual(remote.main(), 0)
            self.assertEqual(ask.call_count, 21)
        files = list(self.root.rglob("*.json"))
        self.assertEqual(len(files), 20)
        self.assertTrue(all(json.loads(p.read_text())["correct"] for p in files))
