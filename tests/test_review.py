import json
import sqlite3
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path

from harness.plan import Item
from scripts.disagreements import classify, flags
from scripts.review import NAMES, experiment, payload


class ReviewTests(unittest.TestCase):
    def test_patterns(self):
        self.assertEqual(classify('B',['B','A','A']), ('gemma+llama','single'))
        self.assertEqual(classify('A',['B','A','A']), ('gemma+llama','pair'))
        self.assertEqual(classify('C',['B','A','A']), ('gemma+llama','neither'))
        self.assertEqual(classify('A',['B',None,None]), ('incomplete','invalid'))

    def test_controls_and_resume(self):
        q = Item(id='q', question='See previous problem', options=['x','y'],answer='A')
        self.assertEqual(flags(q),'previous_problem')
        baseline = {m:[dict(vote=v,content=f'initial{i}',finish='stop')]
                    for i,(m,v) in enumerate(zip(NAMES,['A','B','B']))}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            result = experiment(folder,[q],baseline,True,False,lambda m:nullcontext())
            self.assertEqual(result['scores']['initial-qwen4-gemma-llama']['correct'],0)
            def fail(name):
                self.fail('unexpected model activation')
            self.assertEqual(experiment(folder,[q],baseline,True,False,fail),result)
            db = sqlite3.connect(folder/'calls.sqlite')
            rows = db.execute("SELECT task,request FROM calls").fetchall()
            db.close()
            self.assertEqual(len(rows),30)
            for key,body in rows:
                group,step,name,i = json.loads(key)
                prompt = json.loads(body)['messages'][1]['content']
                if group=='solo':
                    self.assertNotIn('Peer',prompt)
                    self.assertEqual(prompt.count('initial'),1)
                else:
                    self.assertEqual(prompt.count('Peer'),len(group)-1)
                    self.assertEqual(prompt.count('initial'),len(group) if step==1 else 0)
        raw = dict(vote='A',content='🐢'*800,finish='stop')
        prompt = payload(q,0,'llama',NAMES,dict.fromkeys(NAMES,raw))['messages'][1]['content']
        self.assertEqual(prompt.count('🐢'),1122)
        self.assertEqual(prompt.count('Recorded choice: A'),3)

    def test_validation_comparison(self):
        from unittest.mock import patch
        from scripts.review import SYSTEM
        from scripts.compare_prompts import compare, read_validation
        q = Item(id="q", question="?", options=["x","y"],answer="A")
        baseline = {m:[dict(vote="B",content="FINAL: B",finish="stop",generated=8)] for m in NAMES}
        def api(url,body):
            hit = "200 words" in body["messages"][0]["content"]
            return dict(choices=[dict(message=dict(content="FINAL: "+("A" if hit else "B")),
                                      finish_reason="stop")],usage=dict(completion_tokens=10))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch("scripts.review.qwen4.api",api):
            root = Path(tmp)
            for words,prefix in [(60,""),(200,"200w-")]:
                folder = root/f"review-v2-{prefix}validation-28-live"
                experiment(folder,[q],baseline,False,True,lambda m:nullcontext(),
                           SYSTEM.replace("60 words",f"{words} words"))
            rows = compare(root,[q],baseline,(60,200))
            self.assertEqual([r["correct"] for r in rows if r["model"]=="total"],[0,0,3])
            self.assertEqual(rows[-1]["tokens"],30)
            with self.assertRaises(ValueError):
                read_validation(folder,[q],baseline,60)
