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

    def test_sparse_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.partial"
            prefix, chunk, suffix = b"a"*65536, b"c"*245760, b"b"*65536
            with path.open("wb") as f:
                f.write(prefix)
                f.seek(len(chunk),1)
                f.write(suffix)
            original = path.read_bytes()
            valid = prefix+chunk+suffix
            info = dict(size=len(valid),sha256=hashlib.sha256(valid).hexdigest())
            with patch.object(qwen4,"holes",return_value=[(65536,311296)]):
                with patch.object(qwen4,"fetch_range",return_value=b"x"*len(chunk)):
                    with self.assertRaisesRegex(SystemExit,"preservado"):
                        qwen4.verify_shard(path,info,"url")
                self.assertEqual(path.read_bytes(),original)
                with patch.object(qwen4,"fetch_range",return_value=chunk) as fetch:
                    qwen4.verify_shard(path,info,"url")
                    fetch.assert_called_once_with("url",65536,311296,len(valid))
                self.assertEqual(path.read_bytes(),valid)

    def test_http_range(self):
        def respond(*args):
            Path(args[args.index("-o")+1]).write_bytes(b"abc")
            return "206 bytes 2-4/10"
        with patch.object(qwen4,"output",side_effect=respond):
            self.assertEqual(qwen4.fetch_range("url",2,5,10),b"abc")
        with patch.object(qwen4,"output",return_value="200"):
            with self.assertRaisesRegex(SystemExit,"preservado"):
                qwen4.fetch_range("url",2,5,10)

    def test_throughput(self):
        with patch.object(qwen4,"ask",return_value=dict(generated=100)), patch.object(
                qwen4.time,"monotonic",side_effect=[1,11]):
            result = qwen4.bench(2)
        self.assertEqual(result["output_tokens_per_second"],60)
        self.assertEqual(result["calls_per_second"],.6)
