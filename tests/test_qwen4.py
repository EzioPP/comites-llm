import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import qwen4


class QwenTests(unittest.TestCase):
    def test_shards(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(qwen4,"MODELS",Path(folder)):
            files = {}
            for i in (1,2):
                name = f"{qwen4.BASE}-{i:05d}-of-00002.gguf"
                data = bytes([i])
                (Path(folder)/name).write_bytes(data)
                files["UD-Q4_K_M/"+name] = dict(size=1,sha256=hashlib.sha256(data).hexdigest())
            with patch.object(qwen4,"api",return_value=dict(sha="a"*40,siblings=[
                    dict(rfilename=k,lfs=v) for k,v in files.items()])):
                path, sha = qwen4.weights()
            self.assertEqual(sha,"a"*40)
            self.assertEqual(path.read_bytes(),bytes([1]))
            (Path(folder)/name).write_bytes(b"broken")
            with self.assertRaisesRegex(SystemExit,"SHA-256"):
                qwen4.weights()

    def test_throughput(self):
        with patch.object(qwen4,"ask",return_value=dict(generated=100)), patch.object(
                qwen4.time,"monotonic",side_effect=[1,11]):
            result = qwen4.bench(2)
        self.assertEqual(result["output_tokens_per_second"],60)
        self.assertEqual(result["calls_per_second"],.6)
