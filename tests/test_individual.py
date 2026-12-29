import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness import benchmarks
from scripts import individual as run


class IndividualTests(unittest.TestCase):
    def test_all_datasets_and_resume(self):
        models = {m:(None,"revision") for m in run.PROFILES}
        seen = []
        def api(url, body):
            seen.append((body["model"],body["seed"]))
            self.assertNotIn("SECRET",str(body))
            self.assertEqual(body["max_tokens"],2048)
            task = body["messages"][0]["content"]
            if task == run.CHOICE:
                letter = next(line[0] for line in body["messages"][1]["content"].splitlines()
                              if line.endswith(". correct"))
                answer = letter
            else:
                self.assertEqual(task,run.NUMBER)
                answer = "0.5"
            return dict(usage=dict(prompt_tokens=8,completion_tokens=5),
                        choices=[dict(message=dict(content="FINAL: "+answer),finish_reason="stop")])

        def serve(*args,**kwargs):
            return contextlib.nullcontext((None,[],0))

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(run.qwen4,"api",api), patch.object(run.qwen4,"serving",serve):
            root = Path(tmp)
            for key,stem in run.FILES.items():
                n = benchmarks.SOURCES[key][3]
                rows = [dict(question=f"q{i}",original_id=i%100,id=i%100,instance=i//100,
                             answer="SECRET #### 0.5",problem=f"p{i}",level="Level 5",
                             type="Algebra",solution=r"SECRET \boxed{\frac{1}{2}}",
                             Question=f"Q{i}",**{"Correct Answer":"correct"},
                             **{f"Incorrect Answer {j}":str(j) for j in (1,2,3)}) for i in range(n)]
                raw = root/"raw.jsonl"
                raw.write_text("".join(json.dumps(r)+"\n" for r in rows))
                path = root/"data"/(stem+".jsonl")
                with patch("sys.argv",["benchmarks",key,str(path),"--input",str(raw)]):
                    benchmarks.main()
                items,info = run.sample(root,key)
                for _ in range(2):
                    scores = run.evaluate(root,key,items,info,models,"server")
                    self.assertTrue(all(s["correct"]==n for s in scores.values()))
                path.write_bytes(path.read_bytes()+b"\n")
                with self.assertRaises(ValueError):
                    run.sample(root,key)
        self.assertEqual(len(seen),2094)

    def test_subset(self):
        with patch("sys.argv",["individual","--dataset","gsm_symbolic","math","--prepare-only"]), \
             patch.object(run,"sample",return_value=([],{})) as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            run.main()
            self.assertEqual([c.args[1] for c in fetch.call_args_list],["gsm_symbolic","math"])

    def test_gated_errors(self):
        for detail, expected in [("You must be authenticated","Login necessário"),
                                 ("Visit the dataset page","Acesso negado")]:
            err = FileNotFoundError("is a gated dataset. "+detail)
            with tempfile.TemporaryDirectory() as tmp, patch.object(benchmarks,"source",side_effect=err), \
                 patch("sys.argv",["benchmarks","gpqa_diamond",tmp+"/out.jsonl"]), \
                 contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                benchmarks.main()
            self.assertIn(expected,stderr.getvalue())
