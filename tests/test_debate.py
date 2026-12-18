import asyncio
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from harness.analysis import report
from harness.plan import load
from harness.runner import run


class SingleGPU(unittest.TestCase):
    def test_active_server(self):
        cfg,items,split = load("examples/demo.yaml")
        cfg.prompt_version = "brief-v2"
        cfg.protocols = cfg.protocols[:1]
        for model in cfg.models:
            model.endpoint = "http://localhost:18084/v1/chat/completions"
        active = []
        starts = []

        @contextmanager
        def activate(name):
            self.assertFalse(active)
            starts.append(name)
            active.append(name)
            try:
                yield
            finally:
                active.pop()

        async def inline(fn, model, payload):
            self.assertEqual(active,[model.name])
            self.assertIn("60 words",payload["messages"][0]["content"])
            return {"choices":[{"message":{"content":"FINAL: B"},"finish_reason":"length"}]}

        with tempfile.TemporaryDirectory() as root, patch("asyncio.to_thread",inline):
            stats = asyncio.run(run(cfg,items,split,root,True,8,activate))
            self.assertEqual(len(starts),12)
            self.assertFalse(active)
            quality = report(Path(root)/cfg.run_id)["quality"]
            self.assertEqual(sum(q["truncated"] for q in quality.values()),stats["calls"])
            self.assertTrue(all(q["invalid"]==q["calls"] for q in quality.values()))
