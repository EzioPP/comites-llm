import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import pilot_models as pilot
from scripts.tune_mmlu import measure
from harness.plan import Item


class PilotTests(unittest.TestCase):
    def test_model_selection(self):
        q = Item(id="q",question="?",options=["one","two"],answer="A")
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.server,"ROOT",Path(tmp)):
            for alias,(repo,name) in pilot.MODELS.items():
                data = alias.encode()
                info = dict(size=len(data),sha256=hashlib.sha256(data).hexdigest())
                meta = dict(sha="a"*40,siblings=[dict(rfilename=name,lfs=info)])
                def download(cmd,check):
                    self.assertIn(repo,cmd[-1])
                    Path(cmd[cmd.index("-o")+1]).write_bytes(data)
                with patch.object(pilot.server,"api",return_value=meta), patch.object(
                        pilot.server.sp,"run",side_effect=download) as curl:
                    path,sha = pilot.prepare(alias)
                    self.assertEqual(path.read_bytes(),data)
                    self.assertEqual(pilot.prepare(alias),(path,sha))
                    curl.assert_called_once()
                def respond(url,payload):
                    self.assertEqual(payload["model"],alias)
                    return dict(usage=dict(prompt_tokens=10,completion_tokens=3),
                                choices=[dict(message=dict(content="FINAL: A"),finish_reason="stop")])
                self.assertEqual(measure(2,[q],respond,"local",alias)["correct"],1)
